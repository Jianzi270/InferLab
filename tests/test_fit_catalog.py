"""Resource snapshots and estimates without external drivers or large model files."""

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.fit_catalog import candidates, resources
from backend.recommend import DEFAULT_PRESETS_PATH, load_presets, recommend_plan


CATALOG = Path(__file__).resolve().parents[1] / "benchmarks" / "fit_catalog.json"
CPU = {"device": "cpu", "prompt": 512, "generation": 128}
GPU = {**CPU, "device": "Vulkan0"}
HW = {"available_mib": 12000, "devices": [{"id": "Vulkan0", "free_mib": 5228}]}


def _model(path: Path) -> Path:
    def string(value):
        return struct.pack("<Q", len(value)) + value.encode()

    fields = {"general.file_type": 0, "llama.context_length": 1024, "llama.block_count": 16,
              "llama.attention.head_count_kv": 4, "llama.attention.key_length": 128,
              "llama.attention.value_length": 64}
    buf = b"GGUF" + struct.pack("<IQQ", 3, 1, len(fields) + 1)
    buf += string("general.architecture") + struct.pack("<I", 8) + string("llama")
    buf += b"".join(string(key) + struct.pack("<II", 4, value) for key, value in fields.items())
    buf += string("blk.0.test") + struct.pack("<IQIQ", 1, 256, 0, 0)
    path.write_bytes(buf + bytes(-len(buf) % 32 + 1024))
    return path


class ResourceTests(unittest.TestCase):
    @patch("backend.fit_catalog.psutil")
    def test_refresh_ram_and_distinguish_adapters_from_backend_devices(self, psutil):
        psutil.virtual_memory.return_value.total = 16 * 2**30
        psutil.virtual_memory.return_value.available = 3 * 2**30
        hw = {"available_bytes": 123, "gpus": [{"name": "GPU 1"}, {"name": "GPU 2"}]}
        self.assertEqual(resources(hw, {})["devices"], [])
        result = resources(hw, {"gpu_devices": [
            "Vulkan0: GPU 1 (5996 MiB, 5228 MiB free)", "CUDA0: GPU 1", "CPU: CPU device",
            "Vulkan1: GPU 2 (2048 MiB, 0 MiB free)",
        ]})
        self.assertEqual(result["gpus"], ["GPU 1", "GPU 2"])
        self.assertEqual((result["available_mib"], result["total_mib"]), (3072, 16384))
        self.assertEqual(result["devices"], [
            dict(id="Vulkan0", name="GPU 1", free_mib=5228, total_mib=5996),
            dict(id="CUDA0", name="GPU 1", free_mib=None, total_mib=None),
            dict(id="Vulkan1", name="GPU 2", free_mib=0, total_mib=2048),
        ])

    @patch("backend.fit_catalog.psutil", None)
    def test_unknown_ram_and_snapshot_fallback(self):
        self.assertIsNone(resources({}, {})["available_mib"])
        self.assertEqual(resources({"available_bytes": 0}, {})["available_mib"], 0)


class CatalogTests(unittest.TestCase):
    def test_downloadable_models_in_fit_catalog(self):
        presets = load_presets()
        self.assertEqual(len({p["id"] for p in presets}), len(presets))
        self.assertEqual(len({p["filename"].lower() for p in presets}), len(presets))
        rows = {(r["name"], r["quant"]): r for r in candidates([], HW, CPU, CATALOG)}
        self.assertIn(("Qwen3-8B", "Q4_K_M"), rows)
        self.assertIn(("Qwen4-35B-A3B", "Q4_K_M"), rows)
        for p in presets:
            with self.subTest(preset=p["id"]):
                self.assertRegex(p["sha256"], r"^[0-9a-f]{64}$")
                self.assertNotIn("/", p["filename"])
                row = rows[p["name"], p["quant"]]
                self.assertEqual(row["context_limit"], p["context_limit"])
                self.assertEqual(row["estimate"]["weights_mib"], math.ceil(p["size_bytes"] / 2**20))

    @patch("backend.fit_catalog.psutil", None)
    def test_qwen_context_limit_in_plan(self):
        plan = recommend_plan({"available_bytes": 128 * 2**30}, {}, [], device="cpu",
                              prompt=40960, generation=1)
        by_id = {item["id"]: item for item in plan["candidates"]}
        self.assertFalse(by_id["qwen3-8b-q4"]["fits"])
        self.assertIn("上下文", by_id["qwen3-8b-q4"]["reason"])
        self.assertTrue(by_id["qwen4-35b-a3b-q4"]["fits"])

    @patch("backend.fit_catalog.inspect_gguf")
    def test_missing_kv_parameters_or_shards_do_not_become_zero_byte_estimates(self, inspect):
        info = dict(name="partial", weight_bytes=2**20, n_layers=16, head_count_kv=4)
        inspect.side_effect = [info, {**info, "head_dim": 128, "split_count": 2}]
        partial, shard = candidates([Path("partial.gguf"), Path("shard.gguf")], HW, CPU)
        for row in (partial, shard):
            self.assertEqual(row["estimate"]["status"], "unknown")
            self.assertIsNone(row["estimate"]["ram_mib"])
        self.assertIsNone(partial["estimate"]["kv_mib"])
        self.assertIsNone(shard["estimate"]["weights_mib"])

    def test_local_gguf_parse_error_isolated_and_context_checked(self):
        with tempfile.TemporaryDirectory() as td:
            good = _model(Path(td) / "sample.gguf")
            bad = Path(td) / "broken.gguf"
            bad.write_bytes(b"GGUF")
            error, local, *extra = candidates([bad, good], HW, CPU, CATALOG)
            self.assertTrue(error["error"])
            self.assertEqual(error["estimate"]["status"], "unknown")
            self.assertTrue(extra)
            self.assertEqual(local["quant"], "ALL_F32")
            self.assertEqual(local["context_limit"], 1024)
            self.assertEqual(local["estimate"]["kv_mib"], 18)
            self.assertEqual(local["estimate"]["status"], "likely")
            over, = candidates([good], HW, {**CPU, "prompt": 1024})
            self.assertEqual(over["estimate"]["status"], "tight")
            self.assertIn("上下文", over["estimate"]["reason"])
            q8, = candidates([good], HW, {**CPU, "kv_cache": "q8_0"})
            q4, = candidates([good], HW, {**CPU, "kv_cache": "q4_0"})
            self.assertLess(q8["estimate"]["kv_mib"], local["estimate"]["kv_mib"])
            self.assertLess(q4["estimate"]["kv_mib"], q8["estimate"]["kv_mib"])

    def test_catalog_weights_cache_and_gpu_staging(self):
        cpu = candidates([], HW, CPU, CATALOG)
        gpu = candidates([], HW, GPU, CATALOG)
        self.assertTrue(all(row["error"] is None and row["path"] is None for row in cpu))
        q4, q5, q8 = [row["estimate"] for row in cpu if row["name"] == "通用 7B"]
        self.assertLess(q4["weights_mib"], q5["weights_mib"])
        self.assertLess(q5["weights_mib"], q8["weights_mib"])
        self.assertEqual(q4["kv_mib"], 96)
        self.assertEqual(q4["vram_mib"], 0)
        self.assertEqual(q4["ram_mib"], q4["weights_mib"] + 96 + 512 + 1024)
        q4_gpu = next(row["estimate"] for row in gpu
                      if row["name"] == "通用 7B" and row["quant"] == "Q4_K_M")
        self.assertLess(q4_gpu["ram_mib"], q4["ram_mib"])
        self.assertEqual(q4_gpu["vram_mib"], q4["weights_mib"] + 96 + 512 + 512)
        self.assertEqual(q4["status"], "likely")
        self.assertEqual(q4_gpu["status"], "tight")
        self.assertIn("显存", q4_gpu["reason"])

    def test_selected_device_unknown_vs_zero_and_ram_exhaustion(self):
        devices = [*HW["devices"], {"id": "Vulkan1", "total_mib": 8192, "free_mib": None},
                   {"id": "Vulkan2", "free_mib": 0}]
        for device, expected in (("Vulkan0", "likely"), ("Vulkan1", "unknown"),
                                 ("Vulkan2", "tight"), ("Vulkan3", "unknown")):
            result = candidates([], {**HW, "devices": devices}, {**CPU, "device": device}, CATALOG)
            self.assertEqual(result[0]["estimate"]["status"], expected)
        for ram, status in ((None, "unknown"), (0, "tight")):
            rows = candidates([], {**HW, "available_mib": ram}, GPU, CATALOG)
            self.assertEqual(rows[0]["estimate"]["status"], status)

    def test_partial_or_invalid_catalog_does_not_break_local_inspection(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "catalog.json"
            model = _model(Path(td) / "model.gguf")
            for raw in ("[", json.dumps([{"name": "未填完整", "bits_per_weight": 5}])):
                path.write_text(raw, encoding="utf-8")
                local, entry = candidates([model], HW, CPU, path)
                self.assertEqual(local["estimate"]["status"], "likely")
                self.assertIsNone(entry["error"])
                self.assertEqual(entry["estimate"]["status"], "unknown")
                self.assertIsNone(entry["estimate"]["weights_mib"])

    def test_linux_gpu_mmap_ram_estimate_matches_empirical_weights_plus_overhead(self):
        linux_hw = {**HW, "os": "Linux-6.8.0-87-generic-x86_64"}
        win_hw = {**HW, "os": "Windows-11-10.0.26100"}
        cpu_rows = candidates([], linux_hw, CPU, CATALOG)
        linux_gpu_rows = candidates([], linux_hw, GPU, CATALOG)
        win_gpu_rows = candidates([], win_hw, GPU, CATALOG)

        q4_cpu = next(r["estimate"] for r in cpu_rows if r["name"] == "通用 7B" and r["quant"] == "Q4_K_M")
        q4_linux = next(r["estimate"] for r in linux_gpu_rows if r["name"] == "通用 7B" and r["quant"] == "Q4_K_M")
        q4_win = next(r["estimate"] for r in win_gpu_rows if r["name"] == "通用 7B" and r["quant"] == "Q4_K_M")

        self.assertEqual(q4_linux["ram_mib"], q4_linux["weights_mib"] + 512)
        self.assertLess(q4_linux["ram_mib"], q4_cpu["ram_mib"])
        self.assertTrue(any("mmap" in note for note in q4_linux["notes"]))
        self.assertEqual(q4_win["ram_mib"], math.ceil(q4_win["weights_mib"] / 5) + 512 + 1024)

        # Linux 24 GiB GPU host with only 16 GiB RAM cannot mmap a 32B Q4_K_M (~19.4 GiB) -> recommends 14B instead
        hw_tight_ram = {
            "cpu": "Xeon Server",
            "physical_cores": 8,
            "logical_threads": 16,
            "memory_bytes": 16 * 2**30,
            "available_bytes": 14 * 2**30,
            "gpus": [{"name": "NVIDIA A10", "vram_bytes": 24 * 2**30}],
            "os": "Linux-6.8.0",
        }
        caps = {
            "bench_path": "/usr/bin/llama-bench",
            "gpu_devices": ["CUDA0: NVIDIA A10 (22600 MiB, 22400 MiB free)"],
        }
        with patch("backend.fit_catalog.psutil", None):
            plan = recommend_plan(hw_tight_ram, caps, [], presets_path=DEFAULT_PRESETS_PATH)
        c32 = next(c for c in plan["candidates"] if c["id"] == "qwen2.5-32b-q4")
        self.assertFalse(c32["fits"])
        self.assertIn("内存", c32["reason"])
        self.assertEqual(plan["primary"]["id"], "qwen2.5-14b-q4")


if __name__ == "__main__":
    unittest.main()
