"""Tests for 8-category GPU bottleneck diagnosis, hybrid/load/multi analysis, reports, CLI & API."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from backend.cli import build_parser
from backend.gpu_export import render_gpu_html, render_gpu_markdown
from backend.gpu_profiler import GpuRunner, analyze, pcie_theoretical_gbs
from backend.leaderboard import extract_from_gpu_run
from backend.profiler import _atomic_write_json

WEB_TESTS = bool(
    find_spec("fastapi") and find_spec("uvicorn") and (find_spec("httpx") or find_spec("httpx2"))
)
if WEB_TESTS:
    from fastapi.testclient import TestClient
    from backend.server import create_app


UUID = "GPU-c045204d-1a90-7101-091c-aee469253064"


def _mock_profile(read_gbs: float = 510.0, fp32: float = 28.0, fp16: float = 95.0, h2d: float = 22.0) -> dict:
    return {
        "id": "GP-20261219120000000001",
        "started": "2026-12-19T12:00:00+08:00",
        "engine": "CUDA / cuBLAS",
        "mode": "full",
        "duration_s": 4.2,
        "device": {
            "index": 0,
            "name": "NVIDIA A10",
            "uuid": UUID,
            "pci_bus_id": "0000:00:08.0",
            "architecture": "Ampere",
            "compute_capability": "8.6",
            "sm_count": 72,
            "cuda_cores": 9216,
            "tensor_cores": 288,
            "tensor_core_gen": "3rd Gen",
            "warp_size": 32,
            "l2_bytes": 6 * 2**20,
            "shared_mem_per_sm_bytes": 102400,
            "total_bytes": 24 * 2**30,
            "memory_bus_bits": 384,
            "memory_clock_mhz": 6251.0,
            "max_clock_mhz": 1695.0,
            "driver_version": "12.8",
            "runtime_version": "12.8",
        },
        "summary": {
            "measured_read_gbs": read_gbs,
            "measured_write_gbs": 495.0,
            "measured_copy_gbs": 480.0,
            "measured_triad_gbs": 502.0,
            "theoretical_bw_gbs": 600.1,
            "peak_fp32_tflops": fp32,
            "peak_tf32_tflops": 48.0,
            "peak_fp16_tflops": fp16,
            "peak_bf16_tflops": 93.0,
            "peak_int8_tops": 195.0,
            "shared_latency_ns": 22.0,
        },
        "bandwidth": [{"size_mib": 128, "read_gbs": read_gbs, "write_gbs": 495.0, "copy_gbs": 480.0, "triad_gbs": 502.0}],
        "compute": [
            {"precision": "FP32", "n": 4096, "rate": fp32, "unit": "TFLOP/s"},
            {"precision": "FP16", "n": 4096, "rate": fp16, "unit": "TFLOP/s"},
            {"precision": "INT8", "n": 4096, "rate": 195.0, "unit": "TOPS"},
        ],
        "cache": [
            {"size_kib": 32, "latency_ns": 40.0, "read_bw_gbs": 1800.0},
            {"size_kib": 1024, "latency_ns": 170.0, "read_bw_gbs": 1500.0},
            {"size_kib": 32768, "latency_ns": 360.0, "read_bw_gbs": read_gbs},
        ],
        "pcie": {"size_mib": 64, "h2d_gbs": h2d, "d2h_gbs": h2d + 1.0, "bidirectional_gbs": h2d * 1.6, "h2d_us": 12.0, "d2h_us": 13.0},
        "p2p": [],
        "warnings": [],
    }


def _mock_single_run(
    *,
    decode: float = 92.8,
    prefill: float = 3850.0,
    peak_mib: float = 5200.0,
    total_mib: float = 24576.0,
    util_pct: float = 88.0,
    mem_util_pct: float = 78.0,
    power_w: float = 120.0,
    power_limit_w: float = 150.0,
    temp_c: float = 68.0,
    throttle_reasons: list[str] | None = None,
    active_bytes: int = int(4.46 * 2**30),
    threads: int = 4,
) -> dict:
    dec_cost = {
        "phase": "decode",
        "active_weight_bytes": active_bytes,
        "bytes_per_token": active_bytes,
        "flops_per_token": int(7.6e9 * 2),
        "arithmetic_intensity": round((7.6e9 * 2) / active_bytes, 3),
        "source": "gguf_tensors",
    }
    pre_cost = {
        "phase": "prefill",
        "active_weight_bytes": active_bytes,
        "bytes_per_token": active_bytes // 512,
        "flops_per_token": int(7.6e9 * 2),
        "arithmetic_intensity": round((7.6e9 * 2) / (active_bytes / 512), 2),
        "source": "gguf_tensors",
    }
    row = {
        "layers": 999,
        "batch": 512,
        "offloaded": 29,
        "total_layers": 29,
        "devices": [UUID],
        "error": None,
        "decode": decode,
        "prefill": prefill,
        "peak_mib": peak_mib,
        "avg_power_w": power_w,
        "peak_power_w": power_w + 5.0,
        "tokens_per_j": round(640 / (power_w * 4.0), 4),
        "duration_s": 4.0,
        "backend": {"backends": "CUDA", "devices": "CUDA0", "build_number": 12977, "n_ubatch": 512},
        "costs": {"decode": dec_cost, "prefill": pre_cost},
        "per_gpu": [{
            "uuid": UUID,
            "peak_mib": peak_mib,
            "avg_power_w": power_w,
            "peak_power_w": power_w + 5.0,
            "power_limit_w": power_limit_w,
            "util_pct": util_pct,
            "peak_util_pct": min(100.0, util_pct + 6.0),
            "mem_util_pct": mem_util_pct,
            "peak_temp_c": temp_c,
            "avg_core_mhz": 1650.0,
            "throttle_reasons": throttle_reasons or [],
        }],
    }
    return {
        "id": "GR-20261219120500000001",
        "started": "2026-12-19T12:05:00+08:00",
        "kind": "single",
        "uuid": UUID,
        "device_name": "NVIDIA A10",
        "model": r"C:\Users\secret_user\models\Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "model_bytes": active_bytes,
        "model_info": {"name": "Qwen2.5 7B Instruct", "quant_type": "Q4_K_M", "n_layers": 28, "total_params": 7_615_000_000, "weight_bytes": active_bytes},
        "threads": threads,
        "backend": "CUDA0",
        "devices": [{"uuid": UUID, "name": "NVIDIA A10", "memory_total_mib": total_mib, "power_limit_w": power_limit_w, "pcie_max_gen": 4, "pcie_max_width": 16, "theoretical_bw_gbs": 600.1}],
        "costs": [dec_cost, pre_cost],
        "rows": [row],
    }


class GpuProfilerAnalysisTests(unittest.TestCase):
    def test_eight_dimension_bottleneck_matrix_and_primary_selection(self):
        profile = _mock_profile()
        # 1. Classic memory-bandwidth-bound 7B Q4_K_M on A10 (~87% attainment)
        run = _mock_single_run(decode=92.8, prefill=3850.0)
        res = analyze(run, profile)
        bn = res["bottleneck"]
        self.assertEqual(len(bn["dimensions"]), 8)
        self.assertEqual(bn["primary_type"], "vram_bandwidth")
        self.assertEqual(bn["primary_confidence"], "high")
        self.assertGreater(res["attainment_pct"], 80.0)
        self.assertEqual(pcie_theoretical_gbs(4, 16), 31.5)
        self.assertEqual(len(res["points"]), 2)

        # 2. Thermal & power throttling + near-full VRAM
        hot_run = _mock_single_run(
            decode=55.0,
            peak_mib=22500.0,
            total_mib=24576.0,
            power_w=148.0,
            power_limit_w=150.0,
            temp_c=88.0,
            throttle_reasons=["功耗限制", "硬件温度限制"],
        )
        hot_res = analyze(hot_run, profile)
        by_type = {d["type"]: d for d in hot_res["bottleneck"]["dimensions"]}
        self.assertIn(by_type["thermal_limit"]["status"], ("primary", "secondary"))
        self.assertIn(by_type["power_limit"]["status"], ("primary", "secondary"))
        self.assertIn(by_type["vram_capacity"]["status"], ("primary", "secondary"))

        # 3. Small model under-parallelism + low-thread CPU feeding
        small_run = _mock_single_run(
            decode=240.0,
            active_bytes=463 * 2**20,
            util_pct=35.0,
            mem_util_pct=20.0,
            threads=1,
        )
        small_res = analyze(small_run, profile)
        s_by_type = {d["type"]: d for d in small_res["bottleneck"]["dimensions"]}
        self.assertIn(s_by_type["under_parallelism"]["status"], ("primary", "secondary"))
        self.assertIn(s_by_type["cpu_feeding"]["status"], ("primary", "secondary"))

    def test_hybrid_load_and_multi_analysis(self):
        profile = _mock_profile(read_gbs=510.0, h2d=20.0)
        hybrid_run = {
            "id": "GR-20261219121000000001",
            "started": "2026-12-19T12:10:00+08:00",
            "kind": "hybrid",
            "uuid": UUID,
            "device_name": "NVIDIA A10",
            "model": "/home/secret_user/qwen32b.gguf",
            "threads": 4,
            "backend": "CUDA0",
            "devices": [{"uuid": UUID, "name": "NVIDIA A10", "memory_total_mib": 24576}],
            "rows": [
                {"layers": 0, "offloaded": 0, "total_layers": 65, "decode": 4.5, "prefill": 18.0, "peak_mib": 320.0, "buffers_mib": {"CPU": 18900.0}, "error": None},
                {"layers": 32, "offloaded": 32, "total_layers": 65, "decode": 8.2, "prefill": 120.0, "peak_mib": 10200.0, "buffers_mib": {"CUDA0": 9400.0, "CPU": 9500.0}, "error": None},
                {"layers": 60, "offloaded": 60, "total_layers": 65, "decode": 19.5, "prefill": 540.0, "peak_mib": 18600.0, "buffers_mib": {"CUDA0": 17500.0, "CPU": 1400.0}, "error": None},
                {"layers": 65, "offloaded": None, "total_layers": 65, "decode": None, "prefill": None, "peak_mib": None, "error": "CUDA out of memory"},
            ],
        }
        hyb = analyze(hybrid_run, profile)
        self.assertEqual(hyb["kind"], "hybrid")
        self.assertEqual(hyb["optimal"]["offloaded"], 60)
        self.assertEqual(hyb["max_safe_layers"], 60)
        self.assertEqual(hyb["failed_count"], 1)
        self.assertAlmostEqual(hyb["vram_to_pcie_ratio"], 25.5)

        load_run = {
            "id": "GR-20261219121200000001",
            "started": "2026-12-19T12:12:00+08:00",
            "kind": "load",
            "uuid": UUID,
            "device_name": "NVIDIA A10",
            "model": "/home/secret_user/qwen7b.gguf",
            "threads": 4,
            "backend": "CUDA0",
            "devices": [{"uuid": UUID, "name": "NVIDIA A10", "memory_total_mib": 24576}],
            "rows": [
                {"concurrency": 1, "decode": 90.0, "ttft_ms": 42.0, "itl_ms": 11.1, "p95_ms": 380.0, "p99_ms": 395.0, "peak_mib": 5100.0, "error": None},
                {"concurrency": 8, "decode": 440.0, "ttft_ms": 180.0, "itl_ms": 18.2, "p95_ms": 740.0, "p99_ms": 810.0, "peak_mib": 7800.0, "error": None},
            ],
        }
        ld = analyze(load_run, profile)
        self.assertEqual(ld["personal_best"]["concurrency"], 1)
        self.assertEqual(ld["server_best"]["concurrency"], 8)
        self.assertAlmostEqual(ld["scaling_gain"], 4.89)

    def test_sanitized_gpu_reports_and_leaderboard_extract_and_cli_parse(self):
        profile = _mock_profile()
        run = _mock_single_run()
        res = analyze(run, profile)

        html = render_gpu_html(run, res, profile)
        md = render_gpu_markdown(run, res, profile)
        self.assertIn("Content-Security-Policy", html)
        self.assertIn("8 维度 GPU 瓶颈检查矩阵", html)
        self.assertIn("NVIDIA A10", md)
        self.assertNotIn("secret_user", html)
        self.assertNotIn("secret_user", md)

        entries = extract_from_gpu_run(run, gpu_profile=profile)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["model"]["name"], "Qwen2.5-7B-Instruct")
        self.assertEqual(entries[0]["hardware"]["device_name"], "NVIDIA A10")
        self.assertEqual(entries[0]["price_cny"], 16500)
        self.assertNotIn("secret_user", json.dumps(entries[0]))

        parser = build_parser()
        for argv in (
            ["gpu", "doctor"],
            ["gpu", "probe", "--mode", "quick"],
            ["gpu", "run", "--kind", "standard", "--model", "a.gguf", "--prompt", "2048", "--generation", "64",
             "--depth", "512", "--batch", "1024", "--ubatch", "256", "--repeats", "3", "--kv-cache", "q8_0"],
            ["gpu", "run", "--kind", "load", "--model", "a.gguf", "--levels", "1", "2", "--context", "2048"],
            ["gpu", "run", "--kind", "hybrid", "--model", "a.gguf", "--levels", "0", "16", "999"],
            ["gpu", "analyze", "GR-123", "--format", "md", "--out", "r.md"],
        ):
            ns = parser.parse_args(argv)
            self.assertEqual(ns.command, "gpu")


@unittest.skipUnless(WEB_TESTS, "API tests require FastAPI and httpx")
class GpuProfilerApiTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.bench = self.root / "llama-bench.exe"
        self.bench.touch()
        self.output = self.root / "results"
        stack.enter_context(patch("backend.gpu_monitor.devices", return_value=[]))
        stack.enter_context(patch("backend.gpu_monitor.sample", return_value=[]))
        stack.enter_context(patch("backend.gpu_monitor.error", return_value=None))
        app = create_app(self.root, self.bench, output=self.output)
        self.client = stack.enter_context(TestClient(app, base_url="http://127.0.0.1"))

    def test_gpu_analyze_report_and_leaderboard_publish_endpoints(self):
        profile = _mock_profile()
        run = _mock_single_run()
        _atomic_write_json(self.output / "gpu" / profile["id"] / "record.json", profile)
        _atomic_write_json(self.output / "gpu" / run["id"] / "record.json", run)

        an = self.client.get(f"/api/gpu/analyze/{run['id']}?profile_id={profile['id']}")
        self.assertEqual(an.status_code, 200)
        self.assertEqual(an.json()["bottleneck"]["primary_type"], "vram_bandwidth")

        rep_html = self.client.get(f"/api/gpu/report/{run['id']}?format=html&profile_id={profile['id']}")
        self.assertEqual(rep_html.status_code, 200)
        self.assertIn("8 维度 GPU 瓶颈检查矩阵", rep_html.text)
        self.assertNotIn("secret_user", rep_html.text)

        rep_md = self.client.get(f"/api/gpu/report/{run['id']}?format=md&profile_id={profile['id']}")
        self.assertEqual(rep_md.status_code, 200)
        self.assertIn("显存带宽瓶颈", rep_md.text)

        pub = self.client.post(
            "/api/leaderboard/publish",
            json={"source_id": run["id"]},
            headers={"x-inferlab": "1"},
        )
        self.assertEqual(pub.status_code, 200)
        self.assertEqual(pub.json()["added"], 1)


if __name__ == "__main__":
    unittest.main()
