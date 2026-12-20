"""Tests for Phase 2/3 repeatable toolchain: Bayesian GP search, diffs, offline reports, CLI & suites."""

import json
import struct
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from backend.cli import build_parser, run_suite_spec
from backend.optimizer import (
    BayesianAdvisor,
    Search,
    build_replay_suite,
    export_tuning_csv,
    plan,
    recommended_flags,
    search,
)
from backend.profiler import compare_experiments, compare_profiles
from backend.profiler_export import (
    render_optimization_html,
    render_optimization_markdown,
    render_profiler_html,
    render_profiler_markdown,
)

WEB_TESTS = (find_spec("fastapi") and find_spec("uvicorn")
             and (find_spec("httpx") or find_spec("httpx2")))
if WEB_TESTS:
    from fastapi.testclient import TestClient

    from backend.server import create_app


def _make_gguf(path: Path) -> Path:
    name = b"blk.0.ffn_up.weight"
    header = (
        struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name))
        + name
        + struct.pack("<IQQIQ", 2, 4, 4, 0, 0)
    )
    path.write_bytes(header + bytes(-len(header) % 32 + 64))
    return path


class BayesianAndReportsTests(unittest.TestCase):
    def test_bayesian_gp_and_rbf_advisor_search_converges(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            model = _make_gguf(folder / "demo.gguf")
            stat = model.stat()
            req = Search(
                models=[str(model)],
                threads=[1, 2, 4, 8],
                batches=[128, 256, 512],
                gpu_layers=[0],
                caches=["f16", "q8_0"],
                objective="decode",
                strategy="bayesian",
                budget=6,
                repeats=2,
            )
            # Test both advisor engines directly
            advisor = BayesianAdvisor(req)
            obs = [
                ({"model": str(model), "threads": 1, "batch": 128, "gpu_layers": 0, "kv_cache": "f16"}, 15.0),
                ({"model": str(model), "threads": 8, "batch": 512, "gpu_layers": 0, "kv_cache": "f16"}, 70.0),
            ]
            pool = [
                {"model": str(model), "threads": 2, "batch": 128, "gpu_layers": 0, "kv_cache": "f16"},
                {"model": str(model), "threads": 8, "batch": 256, "gpu_layers": 0, "kv_cache": "q8_0"},
            ]
            pick, meta = advisor.suggest(obs, pool)
            self.assertIn(pick, pool)
            self.assertIsNotNone(meta["predicted"])
            rbf_preds = advisor._predict_rbf([[0, 0, 0, 0, 1], [0, 1, 1, 0, 1]], [-1.0, 1.0], [[0, 0.9, 0.9, 0, 0.5]])
            self.assertGreater(rbf_preds[0][0], 0.0)

            # End-to-end Bayesian search with synthetic throughput surface peaking at 8T, b512
            flags = dict(ngl=True, batch=True, json_output=True, device=True,
                         cache_type_k=True, cache_type_v=True, flash_attn=True)
            caps = dict(exists=True, supported_flags=flags, gpu_devices=[])
            models = {str(model): dict(name="demo", architecture="llama", total_params=16,
                                       n_layers=4, file_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)}
            with patch("backend.optimizer.os.cpu_count", return_value=8):
                total, configs = plan(req, models, caps)
            self.assertEqual(total, 24)

            def fake_measure(f, b, cfg, name, cancel, fl):
                score = cfg["threads"] * 8.0 + (cfg["batch"] / 128.0) * 2.0 + (1.5 if cfg["kv_cache"] == "q8_0" else 0.0)
                return dict(id=name, status="completed", prefill=score * 2.5, decode=score, peak_mib=320.0)

            record = {
                "id": "T-test", "schema": 1, "status": "running", "started": "2026-12-14T12:00:00+08:00",
                "space": total, "done": 0, "total": len(configs), "settings": req.model_dump(),
                "models": models,
                "candidates": [{"id": f"C{i:02d}", "config": c, "samples": [], "screen": None, "validation": None}
                               for i, c in enumerate(configs, 1)],
            }
            with patch("backend.optimizer.measure", side_effect=fake_measure):
                search(record, req, folder, folder / "llama-bench.exe", flags, Event(), Mock())

            self.assertEqual(record["status"], "completed")
            self.assertIn("surrogate_engine", record)
            self.assertTrue(any(c.get("surrogate") for c in record["candidates"]))
            self.assertIsNotNone(record["result"]["winner"])

            # Verify CSV, Replay Suite, Flags, HTML & Markdown report generation
            csv_text = export_tuning_csv(record)
            self.assertIn("val_decode", csv_text)
            suite = build_replay_suite(record)
            self.assertEqual(suite["tune"]["strategy"], "bayesian")
            rec_flags = recommended_flags(record)
            self.assertIn("-t ", rec_flags["llama_server_flags"])

            html = render_optimization_html(record)
            md = render_optimization_markdown(record)
            self.assertIn("Content-Security-Policy", html)
            self.assertNotIn(str(folder), html)
            self.assertIn("python -m backend.cli replay T-test", md)

    def test_anisotropic_gp_and_numpy_gp_isolate_gpu_layer_cliff(self):
        with tempfile.TemporaryDirectory() as td:
            model = str(_make_gguf(Path(td) / "qwen7b.gguf"))
            req = Search(
                models=[model],
                threads=[4, 8],
                batches=[256, 512, 1024],
                gpu_layers=[0, 14, 29],
                caches=["f16", "q8_0"],
                objective="decode",
                strategy="bayesian",
                budget=8,
                repeats=2,
            )
            # Reproduces real NVIDIA A10 T-20261218-093802 observation: 4 GPU configs (~92 t/s) + 1 CPU config (~5.8 t/s)
            obs = [
                ({"model": model, "threads": 4, "batch": 256, "gpu_layers": 29, "kv_cache": "f16"}, 92.4),
                ({"model": model, "threads": 8, "batch": 512, "gpu_layers": 29, "kv_cache": "f16"}, 92.8),
                ({"model": model, "threads": 4, "batch": 1024, "gpu_layers": 29, "kv_cache": "q8_0"}, 91.5),
                ({"model": model, "threads": 8, "batch": 256, "gpu_layers": 29, "kv_cache": "q8_0"}, 91.9),
                ({"model": model, "threads": 4, "batch": 256, "gpu_layers": 0, "kv_cache": "f16"}, 5.8),
            ]
            cand_gpu = {"model": model, "threads": 8, "batch": 1024, "gpu_layers": 29, "kv_cache": "f16"}
            cand_cpu = {"model": model, "threads": 8, "batch": 512, "gpu_layers": 0, "kv_cache": "f16"}

            advisor = BayesianAdvisor(req)
            # Check engine fallback chain: numpy-gp-matern when sklearn missing, rbf-fallback when numpy missing
            with patch.dict(sys.modules, {"sklearn.gaussian_process": None}):
                np_adv = BayesianAdvisor(req)
                self.assertEqual(np_adv.engine, "numpy-gp-matern" if find_spec("numpy") else "rbf-fallback")
            with patch.dict(sys.modules, {"numpy": None, "sklearn.gaussian_process": None}):
                rbf_adv = BayesianAdvisor(req)
                self.assertEqual(rbf_adv.engine, "rbf-fallback")

            # Verify every active surrogate isolates the ngl=0 CPU cliff from ngl=29 GPU points
            engines = ["rbf-fallback"]
            if find_spec("numpy"):
                engines.append("numpy-gp-matern")
            if advisor.engine == "sklearn-gp-matern":
                engines.append("sklearn-gp-matern")

            for engine in engines:
                with self.subTest(engine=engine):
                    advisor.engine = engine
                    pick, meta = advisor.suggest(obs, [cand_cpu, cand_gpu])
                    self.assertEqual(pick, cand_gpu)
                    self.assertGreater(meta["predicted"], 70.0)
                    _, cpu_meta = advisor.suggest(obs, [cand_cpu])
                    self.assertLess(cpu_meta["predicted"], 25.0)

    def test_profile_and_experiment_diffs_and_profiler_reports(self):
        p1 = {
            "id": "P-1", "started": "2026-12-14T10:00:00+08:00", "mode": "full",
            "environment": {"cpu": "Test CPU", "power_plan": "节能"},
            "bandwidth": {"sweep": [{"threads": 4, "read_gbs": 30.0}, {"threads": 8, "read_gbs": 40.0}]},
            "summary": {
                "measured_read_gbs": 40.0, "measured_triad_gbs": 35.0,
                "peak_compute_gflops": 300.0, "single_thread_gflops": 40.0,
                "ridge_point_flops_per_byte": 7.5,
                "cache_levels": {"l1": {"bw_gbs": 100.0, "latency_ns": 3.0}, "dram": {"bw_gbs": 15.0, "latency_ns": 150.0}},
            },
        }
        p2 = {
            "id": "P-2", "started": "2026-12-14T11:00:00+08:00", "mode": "full",
            "environment": {"cpu": "Test CPU", "power_plan": "高性能"},
            "bandwidth": {"sweep": [{"threads": 4, "read_gbs": 45.0}, {"threads": 8, "read_gbs": 60.0}]},
            "summary": {
                "measured_read_gbs": 60.0, "measured_triad_gbs": 52.5,
                "peak_compute_gflops": 450.0, "single_thread_gflops": 55.0,
                "ridge_point_flops_per_byte": 7.5,
                "cache_levels": {"l1": {"bw_gbs": 140.0, "latency_ns": 2.0}, "dram": {"bw_gbs": 22.0, "latency_ns": 105.0}},
            },
        }
        pdiff = compare_profiles(p1, p2)
        self.assertEqual(pdiff["metrics"]["measured_read_gbs"]["delta_pct"], 50.0)
        self.assertEqual(len(pdiff["environment_changes"]), 1)
        self.assertEqual(pdiff["cache_diff"]["dram"]["latency_delta_pct"], -30.0)

        e1 = {
            "id": "E001-1", "model": "/tmp/a/qwen.gguf", "started": "2026-12-14T10:00:00+08:00",
            "peak_mib": 500.0, "environment": {"power_plan": "节能"}, "backend": {"build_number": 12977},
            "summary": [
                {"threads": 4, "phase": "prefill", "median_tokens_per_s": 100.0},
                {"threads": 4, "phase": "decode", "median_tokens_per_s": 50.0},
            ],
        }
        e2 = {
            "id": "E001-2", "model": "/tmp/b/qwen.gguf", "started": "2026-12-14T11:00:00+08:00",
            "peak_mib": 510.0, "environment": {"power_plan": "高性能"}, "backend": {"build_number": 12977},
            "summary": [
                {"threads": 4, "phase": "prefill", "median_tokens_per_s": 130.0},
                {"threads": 4, "phase": "decode", "median_tokens_per_s": 65.0},
            ],
        }
        ediff = compare_experiments(e1, e2)
        self.assertEqual(ediff["best_decode"]["delta_pct"], 30.0)
        self.assertEqual(ediff["best_prefill"]["delta_pct"], 30.0)
        self.assertEqual(ediff["peak_mib"]["delta_mib"], 10.0)

        # Sanitized Profiler HTML / Markdown exports
        analysis = {
            "experiment_id": "E001-1", "profile_id": "P-1", "profile_engine": "native-c++",
            "model": {"name": "C:\\Users\\secret\\qwen.gguf", "quant_type": "Q4_K_M"},
            "ceiling_comparison": {
                "theoretical_bw_gbs": 76.8, "memory_formula": "DDR5-4800 x 2",
                "measured_bw_gbs": 40.0, "measured_triad_gbs": 35.0, "bw_vs_theoretical_pct": 52.1,
                "active_weight_bytes": 400 * 2**20, "bits_per_weight": 5.0,
                "estimated_decode_ceiling_tps": 95.0, "theoretical_decode_ceiling_tps": 180.0,
                "actual_decode_tps": 60.0, "actual_decode_threads": 8,
                "decode_ceiling_attainment_pct": 63.2, "achieved_decode_bw_gbs": 25.0,
                "peak_compute_gflops": 300.0,
            },
            "roofline": {"ridge_point": 7.5, "points": [
                {"phase": "decode", "threads": 8, "tokens_per_s": 60.0, "arithmetic_intensity": 2.5,
                 "achieved_gflops": 60.0, "roof_gflops": 100.0, "efficiency_pct": 60.0, "effective_bw_gbs": 25.0}
            ]},
            "scaling": {"rows": [
                {"phase": "decode", "threads": 8, "tokens_per_s": 60.0, "speedup_vs_1": 3.5,
                 "parallel_efficiency_pct": 43.8, "amdahl_serial_fraction": 0.18, "bw_at_threads_gbs": 40.0}
            ]},
            "bottleneck": {
                "primary_label": "访存带宽瓶颈", "decode_diagnosis": "受限于带宽",
                "prefill_diagnosis": "受限于算力", "insights": [{"severity": "warn", "title": "节能", "detail": "建议切换"}],
            },
        }
        p_html = render_profiler_html(analysis, p1)
        p_md = render_profiler_markdown(analysis, p1)
        self.assertNotIn("secret", p_html)
        self.assertNotIn("secret", p_md)
        self.assertIn("InferLab", p_html)
        self.assertIn("python -m backend.cli analyze E001-1", p_md)


class CliAndSuiteTests(unittest.TestCase):
    def test_cli_subcommands_parse(self):
        p = build_parser()
        for argv in (
            ["doctor"],
            ["--json", "profile", "--mode", "quick"],
            ["bench", "--model", "a.gguf", "--threads", "1", "4"],
            ["analyze", "E001-1", "--out", "r.md"],
            ["diff", "--kind", "profile", "P-1", "P-2"],
            ["tune", "--model", "a.gguf", "--strategy", "bayesian", "--budget", "6"],
            ["suite", "benchmarks/default_suite.json"],
            ["replay", "T-123"],
        ):
            with self.subTest(argv=argv):
                ns = p.parse_args(argv)
                self.assertEqual(ns.command, argv[-len(argv) if not argv[0].startswith("-") else 1])

    def test_declarative_suite_runner(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "results"
            bench = root / "llama-bench.exe"
            bench.touch()
            model = _make_gguf(root / "models" / "demo.gguf" if (root / "models").mkdir() or True else root / "demo.gguf")
            spec = {
                "name": "CI-Suite",
                "profile": {"mode": "quick"},
                "tune": {
                    "models": [str(model)], "threads": [1], "batches": [128, 256],
                    "gpu_layers": [0], "caches": ["f16"], "objective": "decode",
                    "strategy": "screen", "budget": 2, "repeats": 2,
                },
            }
            fake_prof = {"id": "P-mock", "schema": 1, "summary": {"measured_read_gbs": 40.0}}
            fake_caps = {"exists": True, "gpu_devices": [], "supported_flags": {"ngl": True, "batch": True, "device": True, "json_output": True}}

            def fake_measure(folder, b, cfg, name, cancel, flags):
                return dict(id=name, status="completed", prefill=100.0, decode=cfg["batch"] / 8.0, peak_mib=120.0)

            with patch("backend.cli.run_hardware_profile", return_value=fake_prof), \
                 patch("backend.cli.snapshot", return_value={"cpu": "Mock", "gpus": []}), \
                 patch("backend.cli.inspect_bench_capabilities", return_value=fake_caps), \
                 patch("backend.optimizer.measure", side_effect=fake_measure), \
                 patch("backend.optimizer.environment", return_value={"cpu": "Mock"}):
                rec = run_suite_spec(spec, root, out, bench, verbose=False)

            self.assertEqual(rec["status"], "completed")
            self.assertEqual(rec["artifacts"]["profile_id"], "P-mock")
            self.assertTrue(rec["artifacts"]["tuning_id"].startswith("T-"))
            self.assertTrue(Path(rec["artifacts"]["tuning_report_html"]).is_file())
            self.assertTrue(Path(rec["artifacts"]["tuning_report_md"]).is_file())


@unittest.skipUnless(WEB_TESTS, "API tests require FastAPI, uvicorn and httpx")
class ToolchainServerApiTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.bench = self.root / "llama-bench.exe"
        self.bench.touch()
        self.queue = stack.enter_context(patch("backend.server.Queue", autospec=True)).return_value
        self.queue.list.return_value = []
        stack.enter_context(patch("backend.server.snapshot", return_value={"cpu": "Mock CPU", "gpus": [], "machine": "AMD64"}))
        stack.enter_context(patch("backend.server.inspect_bench_capabilities", return_value={
            "exists": True, "gpu_devices": [], "gpu_offload_supported": False,
            "supported_flags": dict(ngl=True, batch=True, device=True, json_output=True),
            "native_probe": {"available": False, "engine": "numpy-fallback"},
        }))
        stack.enter_context(patch("backend.optimizer.environment", return_value={"cpu": "Mock CPU"}))
        stack.enter_context(patch("backend.optimizer.measure", side_effect=lambda f, b, c, n, ev, fl: dict(
            id=n, status="completed", prefill=100.0, decode=c["batch"] / 10.0, peak_mib=150.0
        )))
        app = create_app(self.root, self.bench)
        self.client = stack.enter_context(TestClient(app, base_url="http://127.0.0.1"))
        self.model = _make_gguf(self.root / "models" / "demo.gguf")

    def test_tuning_exports_and_profiler_diff_endpoints(self):
        res = self.client.post(
            "/api/tuning",
            json=dict(models=[str(self.model)], threads=[1], batches=[128, 256],
                      gpu_layers=[0], caches=["f16"], budget=2, repeats=2, strategy="screen"),
            headers={"x-inferlab": "1"},
        )
        self.assertEqual(res.status_code, 202)
        key = res.json()["id"]
        for _ in range(200):
            if self.client.get(f"/api/tuning/{key}").json()["status"] not in ("running", "cancelling"):
                break
            time.sleep(0.01)

        self.assertEqual(self.client.get(f"/api/tuning/{key}/report?format=html").status_code, 200)
        self.assertEqual(self.client.get(f"/api/tuning/{key}/report?format=md").status_code, 200)
        self.assertEqual(self.client.get(f"/api/tuning/{key}/trials.csv").status_code, 200)
        suite = self.client.get(f"/api/tuning/{key}/suite")
        self.assertEqual(suite.status_code, 200)
        self.assertIn("tune", suite.json())
        flags = self.client.get(f"/api/tuning/{key}/flags")
        self.assertEqual(flags.status_code, 200)
        self.assertIn("-b 256", flags.json()["llama_server_flags"])
        self.assertEqual(self.client.get("/api/suites").json(), [])
