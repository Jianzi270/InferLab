"""Tests for Phase 4 Leaderboard, strict sanitization, Linux VRAM fallback, and CLI."""

import json
import subprocess
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from backend import cli, fit_measure
from backend.leaderboard import (
    LeaderboardStore,
    _lookup_price,
    extract_from_e001,
    extract_from_fit,
    extract_from_tuning,
    sanitize_entry,
)

try:
    from fastapi.testclient import TestClient
    from backend.server import create_app

    WEB_TESTS = True
except ImportError:
    WEB_TESTS = False

SEED_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "leaderboard_seed.json"


class LeaderboardCoreTests(unittest.TestCase):
    def test_sanitizer_strips_paths_and_normalizes_models(self):
        dirty = {
            "source": "local",
            "source_type": "fit",
            "source_id": "F-20261215-185540-611539",
            "hardware": {
                "device_type": "gpu",
                "device_name": "NVIDIA GeForce RTX 3060 Laptop GPU",
                "cpu": r"C:\Users\secret_user\bad_cpu",
                "gpu": "NVIDIA GeForce RTX 3060 Laptop GPU",
                "vram_gib": 6.0,
                "os_family": "Windows-11-10.0.26300",
            },
            "backend": {"framework": "llama.cpp", "backend_name": "Vulkan", "engine_version": "b12977"},
            "model": {
                "name": r"C:\Users\secret_user\models\qwen2.5-0.5b-instruct-q4_k_m.gguf",
                "quant": "q4_k_m",
                "weight_mib": 463.0,
                "sha256_prefix": "74a4da8c9fdb",
            },
            "workload": {"prompt": 512, "generation": 128, "threads": 8, "batch": 512, "kv_cache": "f16", "gpu_layers": 25},
            "metrics": {"prefill_tps": 10313.3, "decode_tps": 231.06, "peak_ram_mib": 792.2, "peak_vram_mib": 716.0, "repeats": 3},
        }
        clean = sanitize_entry(dirty)
        dumped = json.dumps(clean, ensure_ascii=False)
        self.assertNotIn("secret_user", dumped)
        self.assertNotIn("C:", dumped)
        self.assertEqual(clean["model"]["name"], "Qwen2.5-0.5B-Instruct")
        self.assertEqual(clean["model"]["quant"], "Q4_K_M")
        self.assertEqual(clean["hardware"]["os_family"], "Windows")
        self.assertEqual(clean["hardware"]["cpu"], "未知 CPU")
        self.assertTrue(clean["id"].startswith("LB-"))

    def test_model_name_space_normalization_and_cloud_price_boundary_matching(self):
        for raw_name, expected in (
            ("Qwen2.5 7B Instruct", "Qwen2.5-7B-Instruct"),
            ("Qwen2.5 32B Instruct", "Qwen2.5-32B-Instruct"),
            ("Llama 3.1 8B Instruct", "Llama-3.1-8B-Instruct"),
        ):
            clean = sanitize_entry({
                "hardware": {"device_type": "gpu", "device_name": "NVIDIA A10", "cpu": "Intel(R) Xeon(R) Platinum 8369B CPU @ 2.90GHz"},
                "backend": {"framework": "llama.cpp", "backend_name": "CUDA"},
                "model": {"name": raw_name, "quant": "Q4_K_M"},
                "metrics": {"decode_tps": 92.45, "prefill_tps": 3794.4},
            })
            self.assertEqual(clean["model"]["name"], expected)
            self.assertEqual(clean["price_cny"], 16500)

        self.assertEqual(_lookup_price("NVIDIA A10"), 16500)
        self.assertEqual(_lookup_price("NVIDIA A100-SXM4-80GB"), 68000)
        self.assertEqual(_lookup_price("NVIDIA A100 80GB"), 88000)
        self.assertEqual(_lookup_price("NVIDIA GeForce RTX 4060 Ti"), 3400)
        self.assertEqual(_lookup_price("RTX 4060"), 2300)
        self.assertEqual(_lookup_price("Intel(R) Xeon(R) Platinum 8369B CPU @ 2.90GHz"), 4200)

    def test_extract_fit_distinguishes_cpu_on_vulkan_build_from_gpu(self):
        fit_cpu = {
            "id": "F-20261215-185156-484489",
            "status": "completed",
            "os": "Windows-11",
            "config": {"prompt": 512, "generation": 128, "device": "cpu", "threads": 8, "repeats": 3},
            "resources": {
                "cpu": "12th Gen Intel(R) Core(TM) i5-12500H",
                "gpus": ["NVIDIA GeForce RTX 3060 Laptop GPU"],
                "total_mib": 16192,
                "logical_threads": 16,
                "devices": [{"id": "Vulkan0", "name": "NVIDIA GeForce RTX 3060 Laptop GPU", "total_mib": 5996}],
            },
            "rows": [
                {
                    "name": "qwen2.5-0.5b-instruct",
                    "path": r"C:\Users\secret_user\qwen2.5-0.5b-instruct-q4_k_m.gguf",
                    "quant": "Q4_K_M",
                    "status": "completed",
                    "done": 3,
                    "actual_device": "cpu",
                    "peak_mib": 557.7,
                    "vram_peak_mib": None,
                    "estimate": {"weights_mib": 463},
                    "prefill": {"median": 180.08},
                    "decode": {"median": 61.51},
                    "backend": {"backends": "Vulkan", "n_gpu_layers": 0, "n_threads": 8, "n_batch": 512, "build_number": 12977},
                }
            ],
        }
        entries = extract_from_fit(fit_cpu, profile={"summary": {"measured_read_gbs": 52.3}})
        self.assertEqual(len(entries), 1)
        e = entries[0]
        self.assertEqual(e["hardware"]["device_type"], "cpu")
        self.assertEqual(e["backend"]["backend_name"], "CPU")
        self.assertEqual(e["hardware"]["memory_bw_gbs"], 52.3)
        self.assertNotIn("secret_user", json.dumps(e))

        fit_gpu = json.loads(json.dumps(fit_cpu))
        fit_gpu["id"] = "F-20261215-185540-611539"
        fit_gpu["config"]["device"] = "Vulkan0"
        fit_gpu["rows"][0]["actual_device"] = "Vulkan0"
        fit_gpu["rows"][0]["vram_peak_mib"] = 716.0
        fit_gpu["rows"][0]["decode"]["median"] = 231.06
        fit_gpu["rows"][0]["backend"].update(n_gpu_layers=999, offloaded_layers=25)
        gpu_entries = extract_from_fit(fit_gpu)
        self.assertEqual(gpu_entries[0]["hardware"]["device_type"], "gpu")
        self.assertEqual(gpu_entries[0]["backend"]["backend_name"], "Vulkan")
        self.assertEqual(gpu_entries[0]["hardware"]["device_name"], "NVIDIA GeForce RTX 3060 Laptop GPU")
        self.assertEqual(gpu_entries[0]["metrics"]["peak_vram_mib"], 716.0)

    def test_extract_e001_and_tuning(self):
        e001 = {
            "id": "E001-20261214-100000-000001",
            "status": "completed",
            "model": r"C:\Users\secret_user\qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "model_bytes": 491_000_000,
            "repeats": 5,
            "peak_mib": 580.0,
            "environment": {"cpu": "Test CPU", "os": "Linux-6.8", "physical_cores": 8, "logical_threads": 16, "memory_bytes": 32 * 2**30},
            "backend": {"build_number": 12977},
            "summary": [
                {"phase": "prefill", "threads": 8, "complete": True, "count": 5, "median_tokens_per_s": 210.0},
                {"phase": "decode", "threads": 8, "complete": True, "count": 5, "median_tokens_per_s": 72.5},
            ],
        }
        e_items = extract_from_e001(e001)
        self.assertEqual(len(e_items), 1)
        self.assertEqual(e_items[0]["metrics"]["decode_tps"], 72.5)
        self.assertEqual(e_items[0]["hardware"]["os_family"], "Linux")
        self.assertNotIn("secret_user", json.dumps(e_items[0]))

        tuning = {
            "id": "T-20261214-233613-476160",
            "status": "completed",
            "environment": {"cpu": "Test CPU", "os": "Windows-11", "physical_cores": 12, "logical_threads": 16, "memory_bytes": 16 * 2**30},
            "settings": {"repeats": 3},
            "models": {r"D:\secret_user\qwen2.5-0.5b-instruct-q5_k_m.gguf": {"name": "qwen2.5-0.5b-instruct", "quant_type": "Q5_K_M", "weight_bytes": 520 * 2**20}},
            "result": {"winner": "C05"},
            "candidates": [
                {
                    "id": "C05",
                    "config": {"model": r"D:\secret_user\qwen2.5-0.5b-instruct-q5_k_m.gguf", "threads": 6, "gpu_layers": 0, "batch": 512, "kv_cache": "q8_0"},
                    "validation": {"eligible": True, "prefill": 165.0, "decode": 64.2, "peak_mib": 540.0},
                    "samples": [{"backend": {"build_number": 12977, "devices": "none"}}],
                }
            ],
        }
        t_items = extract_from_tuning(tuning)
        self.assertEqual(len(t_items), 1)
        self.assertEqual(t_items[0]["model"]["quant"], "Q5_K_M")
        self.assertEqual(t_items[0]["workload"]["kv_cache"], "q8_0")
        self.assertNotIn("secret_user", json.dumps(t_items[0]))

    def test_store_seed_dedup_export_import_and_delete(self):
        with tempfile.TemporaryDirectory() as td:
            store = LeaderboardStore(Path(td), SEED_PATH)
            seed_entries = store.list()
            self.assertGreaterEqual(len(seed_entries), 20)
            self.assertTrue(all(e["source"] == "reference" for e in seed_entries))

            sample = sanitize_entry({
                "source_type": "fit",
                "source_id": "F-test-1",
                "hardware": {"device_type": "gpu", "device_name": "RTX 4060", "cpu": "i7"},
                "backend": {"framework": "llama.cpp", "backend_name": "CUDA"},
                "model": {"name": "Qwen2.5-7B-Instruct", "quant": "Q4_K_M"},
                "metrics": {"decode_tps": 55.0, "prefill_tps": 1950.0},
            }, force_source="local")

            r1 = store.publish([sample])
            self.assertEqual((r1["added"], r1["updated"]), (1, 0))
            r2 = store.publish([sample])
            self.assertEqual((r2["added"], r2["updated"]), (0, 1))

            bundle = store.export_bundle(include_reference=False)
            self.assertEqual(bundle["count"], 1)

            # Import into another store (different machine)
            with tempfile.TemporaryDirectory() as td2:
                store2 = LeaderboardStore(Path(td2), SEED_PATH)
                imp = store2.import_bundle(bundle)
                self.assertEqual(imp["imported"], 1)
                user_only = store2.list(include_reference=False)
                self.assertEqual(len(user_only), 1)
                self.assertEqual(user_only[0]["source"], "imported")
                self.assertTrue(store2.delete(user_only[0]["id"]))
                self.assertFalse(store2.delete(seed_entries[0]["id"]))

    def test_linux_nvidia_smi_vram_fallback(self):
        fake = subprocess.CompletedProcess(
            args=["nvidia-smi"],
            returncode=0,
            stdout="101, 256\n4242, 712\n4242, 128\n",
            stderr="",
        )
        with patch.object(fit_measure.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
             patch.object(fit_measure.subprocess, "run", return_value=fake), \
             patch.object(fit_measure.os, "name", "posix"):
            with fit_measure._vram_counter(True) as sampler:
                self.assertIsNotNone(sampler)
                self.assertEqual(sampler(4242), 840 * 2**20)
                self.assertIsNone(sampler(9999))

    def test_cli_publish_and_leaderboard_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            fit_dir = out / "fit" / "F-20261215-120000-000001"
            fit_dir.mkdir(parents=True)
            (fit_dir / "report.json").write_text(json.dumps({
                "schema": 1,
                "id": "F-20261215-120000-000001",
                "status": "completed",
                "os": "Linux",
                "config": {"prompt": 512, "generation": 128, "device": "CUDA0", "threads": 8, "repeats": 3},
                "resources": {"cpu": "EPYC 7763", "gpus": ["NVIDIA A100 80GB"], "total_mib": 131072, "logical_threads": 64, "devices": [{"id": "CUDA0", "name": "NVIDIA A100 80GB", "total_mib": 81920}]},
                "rows": [{
                    "name": "Qwen2.5-7B-Instruct",
                    "path": "/home/secret/qwen2.5-7b-q4_k_m.gguf",
                    "quant": "Q4_K_M",
                    "status": "completed",
                    "done": 3,
                    "actual_device": "CUDA0",
                    "peak_mib": 1400.0,
                    "vram_peak_mib": 5400.0,
                    "estimate": {"weights_mib": 4460},
                    "prefill": {"median": 8200.0},
                    "decode": {"median": 185.0},
                    "backend": {"backends": "CUDA", "n_gpu_layers": 999, "offloaded_layers": 29, "n_threads": 8, "n_batch": 512, "build_number": 12977},
                }],
            }), encoding="utf-8")

            export_file = out / "bundle.json"
            self.assertEqual(cli.main(["--output", str(out), "publish", "F-20261215-120000-000001", "--price-cny", "45000"]), 0)
            self.assertEqual(cli.main(["--output", str(out), "leaderboard", "--view", "gpu", "--export", str(export_file)]), 0)
            exported_text = export_file.read_text(encoding="utf-8")
            self.assertIn("NVIDIA A100 80GB", exported_text)
            self.assertNotIn("/home/secret", exported_text)


@unittest.skipUnless(WEB_TESTS, "API tests require FastAPI and httpx")
class LeaderboardApiTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        (self.root / "benchmarks").mkdir()
        (self.root / "benchmarks" / "leaderboard_seed.json").write_text(
            SEED_PATH.read_text(encoding="utf-8"), encoding="utf-8"
        )
        bench = self.root / "llama-bench.exe"
        bench.touch()
        self.out = self.root / "results"
        app = create_app(root=self.root, bench=bench, output=self.out, models=self.root / "models")
        self.client = stack.enter_context(TestClient(app, base_url="http://127.0.0.1:8765"))
        self.headers = {"X-InferLab": "1"}

    def test_leaderboard_api_publish_export_import_delete(self):
        r = self.client.get("/api/leaderboard")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertGreater(data["counts"]["reference"], 15)
        self.assertEqual(data["counts"]["local"], 0)

        # Create a completed Fit report to publish
        fit_dir = self.out / "fit" / "F-20261215-185540-611539"
        fit_dir.mkdir(parents=True)
        (fit_dir / "report.json").write_text(json.dumps({
            "schema": 1,
            "id": "F-20261215-185540-611539",
            "status": "completed",
            "os": "Windows-11",
            "config": {"prompt": 512, "generation": 128, "device": "Vulkan0", "threads": 8, "repeats": 3},
            "resources": {"cpu": "i5-12500H", "gpus": ["RTX 3060 Laptop"], "total_mib": 16192, "logical_threads": 16, "devices": [{"id": "Vulkan0", "name": "RTX 3060 Laptop", "total_mib": 5996}]},
            "rows": [{
                "name": "qwen2.5-0.5b-instruct",
                "path": r"C:\Users\private_me\model.gguf",
                "quant": "Q4_K_M",
                "status": "completed",
                "done": 3,
                "actual_device": "Vulkan0",
                "peak_mib": 792.2,
                "vram_peak_mib": 716.0,
                "estimate": {"weights_mib": 463},
                "prefill": {"median": 10313.3},
                "decode": {"median": 231.06},
                "backend": {"backends": "Vulkan", "n_gpu_layers": 999, "offloaded_layers": 25, "n_threads": 8, "n_batch": 512, "build_number": 12977},
            }],
        }), encoding="utf-8")

        # Missing header must be rejected by local-only guard
        self.assertEqual(self.client.post("/api/leaderboard/publish", json={"source_id": "F-20261215-185540-611539"}).status_code, 403)

        pub = self.client.post("/api/leaderboard/publish", json={"source_id": "F-20261215-185540-611539"}, headers=self.headers)
        self.assertEqual(pub.status_code, 200, pub.text)
        body = pub.json()
        self.assertEqual(body["added"], 1)
        entry_id = body["entries"][0]["id"]
        self.assertNotIn("private_me", json.dumps(body))

        exp = self.client.get("/api/leaderboard/export")
        self.assertEqual(exp.status_code, 200)
        bundle = exp.json()
        self.assertEqual(bundle["count"], 1)
        self.assertNotIn("private_me", exp.text)

        # Delete local entry, then re-import bundle
        self.assertEqual(self.client.post(f"/api/leaderboard/{entry_id}/delete", headers=self.headers).status_code, 200)
        imp = self.client.post("/api/leaderboard/import", json={"entries": bundle["entries"]}, headers=self.headers)
        self.assertEqual(imp.status_code, 200)
        self.assertEqual(imp.json()["imported"], 1)
        after = self.client.get("/api/leaderboard").json()
        self.assertEqual(after["counts"]["imported"], 1)


if __name__ == "__main__":
    unittest.main()
