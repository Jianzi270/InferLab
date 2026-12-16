"""Unit tests for Phase 2 Profiler: GGUF parser, memory specs, capabilities, Roofline, and API."""

import json
import struct
import subprocess
import tempfile
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from backend.capabilities import inspect_bench_capabilities
from backend.gguf import inspect_gguf, safe_inspect_gguf, workload_cost
from backend.hardware import summarize_memory_spec
from backend.profiler import (ProfileRunner, ProfileStore, analyze_experiment, build_profile_summary,
                              run_hardware_profile)

WEB_TESTS = (find_spec("fastapi") and find_spec("uvicorn")
             and (find_spec("httpx") or find_spec("httpx2")))
if WEB_TESTS:
    from fastapi.testclient import TestClient

    from backend.server import create_app


def _gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_synthetic_gguf(path: Path, *, tied: bool = False, moe: bool = False) -> Path:
    """Create a valid minimal GGUF v3 file with KV metadata and tensor headers."""
    kvs = [
        ("general.architecture", 8, _gguf_str("llama")),
        ("general.name", 8, _gguf_str("demo-1b")),
        ("general.file_type", 4, struct.pack("<I", 15)),  # Q4_K_M
        ("llama.block_count", 4, struct.pack("<I", 16)),
        ("llama.embedding_length", 4, struct.pack("<I", 2048)),
        ("llama.feed_forward_length", 4, struct.pack("<I", 5632)),
        ("llama.attention.head_count", 4, struct.pack("<I", 16)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", 4)),
        ("llama.context_length", 4, struct.pack("<I", 8192)),
    ]
    if moe:
        kvs.append(("llama.expert_count", 4, struct.pack("<I", 8)))
        kvs.append(("llama.expert_used_count", 4, struct.pack("<I", 2)))
    # Include tokenizer array to exercise fast skipping & vocab count extraction
    tokens_payload = struct.pack("<IQ", 8, 3) + _gguf_str("a") + _gguf_str("b") + _gguf_str("c")
    kvs.append(("tokenizer.ggml.tokens", 9, tokens_payload))

    # Tensors: Q4_K (type 12: 256 elems -> 144 bytes), Q8_0 (type 8: 32 elems -> 34 bytes)
    tensors = [
        ("token_embd.weight", [2048, 32000], 8, 0),
        ("blk.0.ffn_gate.weight" if not moe else "blk.0.ffn_gate_exps.weight", [2048, 4096], 12, 1024),
    ]
    if not tied:
        tensors.append(("output.weight", [2048, 32000], 8, 2048))

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for key, vtype, payload in kvs:
        buf.extend(_gguf_str(key))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(payload)
    for name, dims, gtype, offset in tensors:
        buf.extend(_gguf_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", gtype, offset))
    path.write_bytes(bytes(buf))
    return path


class GgufTests(unittest.TestCase):
    def test_parse_gguf_metadata_and_workload_cost(self):
        with tempfile.TemporaryDirectory() as td:
            p = _build_synthetic_gguf(Path(td) / "demo.gguf", tied=False)
            info = inspect_gguf(p)
            self.assertEqual(info["architecture"], "llama")
            self.assertEqual(info["quant_type"], "Q4_K_M")
            self.assertEqual(info["n_layers"], 16)
            self.assertEqual(info["head_count"], 16)
            self.assertEqual(info["head_count_kv"], 4)
            self.assertEqual(info["head_dim"], 128)
            self.assertEqual(info["vocab_size"], 3)
            self.assertFalse(info["tied_embeddings"])
            # Untied: active_params excludes token_embd (65,536,000), keeps ffn + output
            self.assertEqual(info["active_params"], 2048 * 4096 + 2048 * 32000)

            dec = workload_cost(info, info["file_bytes"], "decode")
            pref = workload_cost(info, info["file_bytes"], "prefill")
            self.assertLess(dec["arithmetic_intensity"], 5.0)
            self.assertGreater(pref["arithmetic_intensity"], dec["arithmetic_intensity"] * 20)

    def test_tied_embeddings_and_moe_scaling(self):
        with tempfile.TemporaryDirectory() as td:
            p_tied = _build_synthetic_gguf(Path(td) / "tied.gguf", tied=True)
            info_tied = inspect_gguf(p_tied)
            self.assertTrue(info_tied["tied_embeddings"])
            self.assertEqual(info_tied["active_params"], info_tied["total_params"])

            p_moe = _build_synthetic_gguf(Path(td) / "moe.gguf", tied=False, moe=True)
            info_moe = inspect_gguf(p_moe)
            self.assertEqual(info_moe["expert_count"], 8)
            self.assertEqual(info_moe["expert_used_count"], 2)
            # ffn_gate_exps scaled by 2/8 = 0.25
            self.assertEqual(info_moe["active_params"], (2048 * 4096) // 4 + 2048 * 32000)

    def test_safe_inspect_handles_minimal_stub(self):
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "stub.gguf"
            stub.write_bytes(b"GGUF" + bytes(4) + (1).to_bytes(8, "little"))
            self.assertIsNone(safe_inspect_gguf(stub))

    def test_invalid_dimensions_fail_before_allocating(self):
        with tempfile.TemporaryDirectory() as td:
            path = _build_synthetic_gguf(Path(td) / "bad.gguf")
            content = bytearray(path.read_bytes())
            key = _gguf_str("token_embd.weight")
            struct.pack_into("<I", content, content.index(key) + len(key), 2**32 - 1)
            path.write_bytes(content)
            self.assertIsNone(safe_inspect_gguf(path))
            with self.assertRaises(ValueError):
                inspect_gguf(path)

    def test_kv_width_depth_and_uneven_ubatches(self):
        info = dict(active_params=1000, active_weight_bytes=500, n_layers=2, head_count=4,
                    head_count_kv=2, head_dim=32, value_dim=16, output_params=100)
        dec = workload_cost(info, 500, "decode", n_gen=3, n_depth=7)
        self.assertEqual(dec["bytes_per_token"], 500 + 2 * 2 * 48 * 2 * 9)
        pref = workload_cost(info, 500, "prefill", n_prompt=5, n_ubatch=4)
        self.assertEqual(pref["effective_batch"], 2.5)
        self.assertEqual(pref["flops_per_token"], 2 * (900 + 100 / 5) + 2 * 2 * 4 * 48 * 3)


class MemoryAndCapabilitiesTests(unittest.TestCase):
    def test_memory_spec_ddr5_dual_channel(self):
        spec = summarize_memory_spec([
            {"manufacturer": "Samsung", "capacity_bytes": 8 * 2**30, "speed_mts": 4800,
             "type": "DDR5", "data_width_bits": 64, "locator": "C0"},
            {"manufacturer": "Micron", "capacity_bytes": 8 * 2**30, "speed_mts": 4800,
             "type": "DDR5", "data_width_bits": 64, "locator": "C1"},
        ])
        self.assertEqual(spec["channels"], 2)
        self.assertEqual(spec["theoretical_bandwidth_gbs"], 76.8)
        self.assertIn("76.8 GB/s", spec["formula"])

    def test_memory_spec_single_and_empty(self):
        self.assertIsNone(summarize_memory_spec([]))
        spec = summarize_memory_spec([
            {"speed_mts": 3200, "type": "DDR4", "data_width_bits": 64},
        ])
        self.assertEqual(spec["channels"], 1)
        self.assertEqual(spec["theoretical_bandwidth_gbs"], 25.6)

    def test_capabilities_cpu_only_vs_cuda(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bench = root / "llama-bench.exe"
            bench.touch()
            help_out = "usage: -m -ngl -t -p -n -b -ub -ctk -ctv -fa -dev -r -o json --no-warmup"

            with patch("backend.capabilities._run_quick", side_effect=[
                (0, "Available devices:\n  (none)\n",
                 "load_backend: loaded CPU backend from C:\\tools\\ggml-cpu-alderlake.dll\n"),
                (0, help_out, ""),
            ]):
                cap = inspect_bench_capabilities(
                    bench, root, gpus=[{"name": "NVIDIA RTX 3060", "vram_bytes": 6 * 2**30}]
                )
            self.assertFalse(cap["gpu_offload_supported"])
            self.assertEqual(cap["active_cpu_dll"], "ggml-cpu-alderlake.dll")
            self.assertIn("RTX 3060", cap["gpu_hint"])
            self.assertTrue(cap["supported_flags"]["ngl"])

            with patch("backend.capabilities._run_quick", side_effect=[
                (0, "Available devices:\n  CUDA0: NVIDIA GeForce RTX 3060 (6144 MiB)\n",
                 "load_backend: loaded CUDA backend from C:\\tools\\ggml-cuda.dll\n"),
                (0, help_out, ""),
            ]):
                cap_gpu = inspect_bench_capabilities(bench, root, gpus=[])
            self.assertTrue(cap_gpu["gpu_offload_supported"])
            self.assertEqual(len(cap_gpu["gpu_devices"]), 1)


class ProfilerAnalysisTests(unittest.TestCase):
    def _experiment(self, *, decode=75.0, threads=8):
        rows = [dict(threads=threads, phase=phase, count=5, complete=True, median_tokens_per_s=tps)
                for phase, tps in (("decode", decode), ("prefill", 150.0))]
        return dict(id="E001-demo", status="completed", model="/missing/model.gguf",
                    model_bytes=500_000_000, threads=[threads], repeats=5, summary=rows,
                    environment={"cpu": "Test Hybrid CPU"})

    def _sample_profile(self, read_gbs=50.0, peak_gflops=300.0):
        env = {
            "cpu": "Test Hybrid CPU",
            "power_plan": "电源方案 GUID: a1841308-3541-4fab-bc81-f71556f20b4a (节能)",
            "memory_spec": {
                "type": "DDR5", "speed_mts": 4800, "channels": 2,
                "theoretical_bandwidth_gbs": 76.8,
                "formula": "4800 MT/s × 8 B × 2 通道 = 76.8 GB/s",
            },
        }
        topo = {
            "physical_cores": 12, "logical_threads": 16, "hybrid": True,
            "core_classes": [
                {"efficiency_class": 1, "physical_cores": 4, "logical_threads": 8, "smt": True},
                {"efficiency_class": 0, "physical_cores": 8, "logical_threads": 8, "smt": False},
            ],
            "caches": [
                {"level": 1, "type": "data", "size_bytes": 49152, "line_size": 64, "associativity": 12, "instances": 4},
                {"level": 2, "type": "unified", "size_bytes": 1310720, "line_size": 64, "associativity": 10, "instances": 4},
                {"level": 3, "type": "unified", "size_bytes": 18874368, "line_size": 64, "associativity": 12, "instances": 1},
            ],
        }
        raw = {
            "bandwidth": {
                "array_bytes": 128 * 2**20, "iterations": 5, "isa": "AVX2+FMA",
                "peak_read_gbs": read_gbs, "peak_read_threads": 8,
                "peak_triad_gbs": read_gbs * 0.85, "peak_triad_threads": 8,
                "sweep": [
                    {"threads": 1, "read_gbs": read_gbs * 0.4, "read_min_gbs": 18, "read_max_gbs": 21, "copy_gbs": 18, "triad_gbs": 18},
                    {"threads": 4, "read_gbs": read_gbs * 0.85, "read_min_gbs": 40, "read_max_gbs": 44, "copy_gbs": 36, "triad_gbs": 38},
                    {"threads": 8, "read_gbs": read_gbs, "read_min_gbs": 48, "read_max_gbs": 52, "copy_gbs": 42, "triad_gbs": 42.5},
                ],
            },
            "compute": {
                "isa": "AVX2+FMA (FP32)", "single_thread_gflops": 45.0,
                "peak_gflops": peak_gflops, "peak_threads": 8,
                "sweep": [{"threads": 1, "gflops": 45.0}, {"threads": 8, "gflops": peak_gflops}],
            },
            "cache_sweep": [
                {"size_kib": 16, "read_bw_gbs": 100.0, "latency_ns": 2.5},
                {"size_kib": 256, "read_bw_gbs": 70.0, "latency_ns": 8.5},
                {"size_kib": 8192, "read_bw_gbs": 25.0, "latency_ns": 60.0},
                {"size_kib": 131072, "read_bw_gbs": 15.0, "latency_ns": 140.0},
            ],
            "topology": topo,
        }
        return {
            "id": "P-20261214-000000-000001", "schema": 1, "mode": "full",
            "started": "2026-12-14T10:00:00+08:00", "ended": "2026-12-14T10:00:10+08:00",
            "duration_s": 10.0, "engine": "native-c++", "openmp": True,
            "environment": env, "topology": topo,
            "simd": {"simd_width_bits": 256, "flags": {"AVX2": True, "FMA": True, "AVX-VNNI": True}},
            **raw,
            "summary": build_profile_summary(raw, env),
        }

    def test_memory_bound_diagnosis_and_roofline(self):
        prof = self._sample_profile(read_gbs=50.0, peak_gflops=300.0)
        # 500 MB model -> ceiling = 50e9 / 500e6 = 100 t/s; actual 75 t/s -> 75% attainment!
        exp = {
            "id": "E001-demo", "status": "completed",
            "model": "/nonexistent/model.gguf", "model_bytes": 500_000_000,
            "threads": [1, 4, 8], "repeats": 5, "backend": {"n_ubatch": 512},
            "environment": prof["environment"],
            "summary": [
                {"threads": 1, "phase": "prefill", "count": 5, "complete": True, "median_tokens_per_s": 30.0, "min_tokens_per_s": 29.0, "max_tokens_per_s": 31.0, "speedup_vs_1": 1.0},
                {"threads": 1, "phase": "decode", "count": 5, "complete": True, "median_tokens_per_s": 25.0, "min_tokens_per_s": 24.0, "max_tokens_per_s": 26.0, "speedup_vs_1": 1.0},
                {"threads": 4, "phase": "prefill", "count": 5, "complete": True, "median_tokens_per_s": 100.0, "min_tokens_per_s": 98.0, "max_tokens_per_s": 102.0, "speedup_vs_1": 3.33},
                {"threads": 4, "phase": "decode", "count": 5, "complete": True, "median_tokens_per_s": 60.0, "min_tokens_per_s": 58.0, "max_tokens_per_s": 62.0, "speedup_vs_1": 2.4},
                {"threads": 8, "phase": "prefill", "count": 5, "complete": True, "median_tokens_per_s": 160.0, "min_tokens_per_s": 158.0, "max_tokens_per_s": 162.0, "speedup_vs_1": 5.33},
                {"threads": 8, "phase": "decode", "count": 5, "complete": True, "median_tokens_per_s": 75.0, "min_tokens_per_s": 74.0, "max_tokens_per_s": 76.0, "speedup_vs_1": 3.0},
            ],
        }
        res = analyze_experiment(exp, prof)
        self.assertEqual(res["bottleneck"]["primary_code"], "memory_bandwidth")
        self.assertAlmostEqual(res["ceiling_comparison"]["estimated_decode_ceiling_tps"], 100.0, places=1)
        self.assertAlmostEqual(res["ceiling_comparison"]["decode_ceiling_attainment_pct"], 75.0, places=1)
        self.assertEqual(res["roofline"]["ridge_point"], 6.0)
        self.assertTrue(any("节能" in i["title"] for i in res["bottleneck"]["insights"]))

        # Verify scaling rows include parallel efficiency and DRAM BW speedup
        dec_8 = next(r for r in res["scaling"]["rows"] if r["phase"] == "decode" and r["threads"] == 8)
        self.assertAlmostEqual(dec_8["parallel_efficiency_pct"], 37.5, places=1)
        self.assertAlmostEqual(dec_8["bw_speedup_vs_1"], 2.5, places=1)

        # Without a profile, degrades cleanly to needs_profile
        res_no_prof = analyze_experiment(exp, None, hardware=prof["environment"])
        self.assertEqual(res_no_prof["bottleneck"]["primary_code"], "needs_profile")
        self.assertFalse(res_no_prof["roofline"]["has_profile"])

    def test_profile_store_and_runner_guards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "results"
            store = ProfileStore(out)
            self.assertEqual(store.list(), [])
            self.assertIsNone(store.get("../escape"))

            runner = ProfileRunner(root, out)
            with self.assertRaises(RuntimeError):
                runner.start("full", bench_busy=True)
            with self.assertRaises(ValueError):
                runner.start("invalid")

    def test_above_estimate_keeps_percentage_and_rejects_false_diagnosis(self):
        result = analyze_experiment(self._experiment(decode=130), self._sample_profile())
        c = result["ceiling_comparison"]
        self.assertAlmostEqual(c["theoretical_decode_ceiling_tps"], 153.6)
        self.assertEqual(c["decode_ceiling_attainment_pct"], 130.0)
        self.assertEqual(c["decode_ceiling_at_threads_attainment_pct"], 130.0)
        self.assertIn("130.0%", result["bottleneck"]["decode_diagnosis"])
        self.assertEqual(result["bottleneck"]["primary_code"], "estimate_exceeded")
        self.assertIn("超过", c["note"])

    def test_missing_threads_not_interpolated_or_extrapolated(self):
        for threads in (2, 16):
            with self.subTest(threads=threads):
                result = analyze_experiment(self._experiment(threads=threads), self._sample_profile())
                self.assertIsNone(result["ceiling_comparison"]["measured_bw_at_best_decode_gbs"])
                self.assertIsNone(result["ceiling_comparison"]["decode_ceiling_at_threads_attainment_pct"])
                self.assertEqual(result["bottleneck"]["primary_code"], "inconclusive")

    def test_different_cpu_or_memory_does_not_mix_measurements(self):
        for fields in ({"cpu": "Other CPU"}, {"memory_spec": {"channels": 1}}):
            exp = self._experiment()
            exp["environment"].update(fields)
            result = analyze_experiment(exp, self._sample_profile())
            self.assertEqual(result["bottleneck"]["primary_code"], "profile_mismatch")
            self.assertIsNone(result["ceiling_comparison"]["measured_bw_gbs"])
            self.assertIsNone(result["ceiling_comparison"]["theoretical_bw_gbs"])
            self.assertFalse(result["roofline"]["has_profile"])
            self.assertEqual(result["roofline"]["curve"], [])
            self.assertTrue(all(r["bw_at_threads_gbs"] is None for r in result["scaling"]["rows"]))

    def test_incomplete_group_not_ranked_or_used_as_baseline(self):
        exp = self._experiment()
        exp["summary"].append(dict(threads=1, phase="decode", complete=False, count=1,
                                   median_tokens_per_s=200))
        result = analyze_experiment(exp, self._sample_profile())
        self.assertEqual(result["ceiling_comparison"]["actual_decode_threads"], 8)
        self.assertTrue(all(r["speedup_vs_1"] is None for r in result["scaling"]["rows"]))
        exp["summary"][0]["count"] = 2
        result = analyze_experiment(exp, self._sample_profile())
        self.assertEqual(result["bottleneck"]["primary_code"], "insufficient_data")
        self.assertIsNone(result["ceiling_comparison"]["actual_decode_tps"])
        self.assertEqual(len(result["roofline"]["points"]), 1)

    def test_quantized_model_cannot_use_fp32_as_peak(self):
        with tempfile.TemporaryDirectory() as td:
            path = _build_synthetic_gguf(Path(td) / "example.gguf")
            exp = self._experiment()
            exp.update(model=str(path), model_bytes=path.stat().st_size)
            result = analyze_experiment(exp, self._sample_profile())
            self.assertEqual(result["model"]["quant_type"], "Q4_K_M")
            self.assertIsNone(result["ceiling_comparison"]["prefill_compute_attainment_pct"])
            self.assertTrue(result["roofline"]["reference_only"])
            self.assertTrue(result["roofline"]["curve"])
            for point in result["roofline"]["points"]:
                self.assertIsNone(point["roof_gflops"])
                self.assertIsNone(point["efficiency_pct"])
                self.assertEqual(point["regime"], "unknown")
            exp["model_bytes"] += 1
            changed = analyze_experiment(exp, self._sample_profile())
            self.assertEqual(changed["roofline"]["cost_source"], "file_size_estimate")
            self.assertIn("已改变", changed["ceiling_comparison"]["note"])

    def test_fp32_compute_diagnosis_requires_intensity_and_matched_measurements(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fp32.gguf"
            # A single dense 1000 × 1000 F32 matrix costs ~2 MFLOP/token.
            with path.open("wb") as f:
                f.write(struct.pack("<4sIQQ", b"GGUF", 3, 1, 1))
                f.write(_gguf_str("general.file_type") + struct.pack("<II", 4, 0))
                f.write(_gguf_str("blk.0.ffn_up.weight") + struct.pack("<IQQIQ", 2, 1000, 1000, 0, 0))
                f.truncate((f.tell() + 31) // 32 * 32 + 4_000_000)
            exp = self._experiment()
            exp.update(model=str(path), model_bytes=path.stat().st_size)
            for row in exp["summary"]:
                row["median_tokens_per_s"] = 4000
            prof = self._sample_profile(read_gbs=50, peak_gflops=10)
            result = analyze_experiment(exp, prof)
            self.assertFalse(result["roofline"]["reference_only"])
            self.assertEqual(result["bottleneck"]["primary_code"], "compute_bound")
            for phase in ("decode", "prefill"):
                self.assertEqual(result["bottleneck"][phase + "_regime"], "compute_bound")
            self.assertEqual(result["ceiling_comparison"]["prefill_compute_attainment_pct"], 80)

            # Near the ridge, with mismatched threads, low attainment, or
            # above the FP32 reference throughput, do not claim compute limits.
            near = self._sample_profile(read_gbs=21, peak_gflops=10)
            self.assertNotEqual(analyze_experiment(exp, near)["bottleneck"]["decode_regime"], "compute_bound")
            prof["compute"]["sweep"][-1]["threads"] = 4
            unmatched = analyze_experiment(exp, prof)
            self.assertTrue(all(p["regime"] == "unknown" for p in unmatched["roofline"]["points"]))
            prof["compute"]["sweep"][-1]["threads"] = 8
            for speed in (800, 5100):
                for row in exp["summary"]:
                    row["median_tokens_per_s"] = speed
                result = analyze_experiment(exp, prof)
                self.assertNotEqual(result["bottleneck"]["primary_code"], "compute_bound")
                self.assertTrue(all(p["regime"] == "unknown" for p in result["roofline"]["points"]))
            self.assertEqual(result["ceiling_comparison"]["prefill_compute_attainment_pct"], 102)

    def test_missing_measurements_never_become_measured_values(self):
        profile = self._sample_profile()
        profile["summary"] = {}
        profile["bandwidth"] = {}
        result = analyze_experiment(self._experiment(), profile)
        self.assertEqual(result["bottleneck"]["primary_code"], "needs_profile")
        self.assertIsNone(result["roofline"]["bw_ceiling_gbs"])
        self.assertEqual(result["roofline"]["curve"], [])
        self.assertIsNone(result["ceiling_comparison"]["estimated_decode_ceiling_tps"])
        self.assertIsNotNone(result["ceiling_comparison"]["theoretical_decode_ceiling_tps"])
        raw = {"bandwidth": {"peak_read_gbs": float("nan")}, "cache_sweep": [
            {"size_kib": 32, "read_bw_gbs": 23.0, "latency_ns": None}
        ]}
        s = build_profile_summary(raw, {"topology": profile["topology"]})
        self.assertIsNone(s["measured_read_gbs"])
        self.assertIsNone(s["cache_levels"]["l1"]["latency_ns"])
        self.assertIsNone(s["cache_levels"]["dram"])

    @patch("backend.profiler.snapshot", return_value={})
    @patch("backend.profiler.probe_binary", return_value=Path("test-probe"))
    @patch("backend.profiler.subprocess.run", side_effect=subprocess.TimeoutExpired("test", 1))
    @patch("backend.profiler._numpy_fallback_profile")
    def test_unavailable_probe_falls_back_or_explains_both_failures(self, fallback, *_):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fallback.return_value = {"engine": "numpy-fallback", "bandwidth": {"peak_read_gbs": 3.2}}
            result = run_hardware_profile(root, root, "quick", allow_compile=False)
            self.assertEqual(result["engine"], "numpy-fallback")
            self.assertTrue(result["fallback_reason"])
            self.assertEqual(ProfileStore(root).latest()["id"], result["id"])
            fallback.side_effect = RuntimeError("缺少 NumPy")
            with self.assertRaisesRegex(RuntimeError, "原生探针.*NumPy"):
                run_hardware_profile(root, root, allow_compile=False)


@unittest.skipUnless(WEB_TESTS, "API tests require FastAPI, uvicorn and httpx")
class ProfilerServerTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.bench = self.root / "llama-bench.exe"
        self.bench.touch()
        queue = stack.enter_context(patch("backend.server.Queue", autospec=True))
        self.queue = queue.return_value
        self.queue.list.return_value = []
        stack.enter_context(patch("backend.server.snapshot", return_value={
            "cpu": "Mock CPU", "logical_threads": 8, "physical_cores": 4,
            "gpus": [], "machine": "AMD64",
        }))
        stack.enter_context(patch("backend.server.inspect_bench_capabilities", return_value={
            "bench_path": str(self.bench), "exists": True, "loaded_backends": ["CPU"],
            "active_cpu_dll": "ggml-cpu-x64.dll", "gpu_devices": [],
            "gpu_offload_supported": False, "supported_flags": {"ngl": True},
            "available_builds": [], "native_probe": {"available": False, "engine": "numpy-fallback"},
            "gpu_hint": None,
        }))
        app = create_app(self.root, self.bench)
        self.client = stack.enter_context(TestClient(app, base_url="http://127.0.0.1"))
        self.model = _build_synthetic_gguf(self.root / "models" / "demo.gguf")

    def post(self, path, data=None):
        return self.client.post(path, json=data, headers={"x-inferlab": "1"})

    def test_capabilities_and_model_inspect(self):
        caps = self.client.get("/api/capabilities")
        self.assertEqual(caps.status_code, 200)
        self.assertEqual(caps.json()["active_cpu_dll"], "ggml-cpu-x64.dll")

        insp = self.client.get("/api/models/inspect", params={"path": str(self.model)})
        self.assertEqual(insp.status_code, 200)
        self.assertEqual(insp.json()["architecture"], "llama")
        self.assertEqual(insp.json()["quant_type"], "Q4_K_M")

    def test_profiler_endpoints_and_busy_conflict(self):
        state = self.client.get("/api/profiler")
        self.assertEqual(state.status_code, 200)
        self.assertEqual(state.json()["status"]["status"], "idle")
        self.assertIsNone(state.json()["latest"])

        # Refuse profiler start when benchmark job is active
        self.queue.list.return_value = [{"id": "j1", "status": "running"}]
        blocked = self.post("/api/profiler/run", {"mode": "quick"})
        self.assertEqual(blocked.status_code, 409)

        # Missing experiment -> 404
        self.assertEqual(self.client.get("/api/profiler/analyze/E001-missing").status_code, 404)

        # Create a valid E001 experiment and analyze without profile
        folder = self.root / "results" / "E001-20261214-010203-000001"
        folder.mkdir(parents=True)
        manifest = {
            "experiment": "E001", "schema": 1, "status": "completed",
            "started": "2026-12-14T01:02:03+08:00", "ended": "2026-12-14T01:02:10+08:00",
            "model": {"path": str(self.model), "bytes": self.model.stat().st_size},
            "threads": [1, 4], "repeats": 1, "runs": [], "environment": {"cpu": "Mock CPU"},
            "backend": {"n_ubatch": 512},
        }
        (folder / "experiment.json").write_text(json.dumps(manifest), encoding="utf-8")
        (folder / "summary.csv").write_text(
            "threads,phase,count,complete,median_tokens_per_s,min_tokens_per_s,max_tokens_per_s,speedup_vs_1\n"
            "1,prefill,1,True,50.0,50.0,50.0,1.0\n"
            "1,decode,1,True,20.0,20.0,20.0,1.0\n"
            "4,prefill,1,True,150.0,150.0,150.0,3.0\n"
            "4,decode,1,True,55.0,55.0,55.0,2.75\n",
            encoding="utf-8",
        )
        (folder / "samples.csv").write_text(
            "threads,sample,phase,tokens_per_s,run,process_peak_mib\n"
            "1,1,prefill,50.0,t1-s1,200.0\n"
            "1,1,decode,20.0,t1-s1,200.0\n"
            "4,1,prefill,150.0,t4-s1,200.0\n"
            "4,1,decode,55.0,t4-s1,200.0\n",
            encoding="utf-8",
        )
        res = self.client.get(f"/api/profiler/analyze/{folder.name}")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["bottleneck"]["primary_code"], "needs_profile")
        self.assertEqual(body["model"]["architecture"], "llama")
        self.assertEqual(len(body["roofline"]["points"]), 4)
