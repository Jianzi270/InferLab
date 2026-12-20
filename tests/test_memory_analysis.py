"""Memory accounting from small GGUF headers and saved benchmark records."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.bench import benchmark_args
from backend.fit_catalog import candidates
from backend.gguf import inspect_gguf, kv_bytes_per_token, workload_cost
from backend.profiler import analyze_experiment
from backend.server import create_app


def _model(path, arch, fields):
    def string(text):
        return struct.pack("<Q", len(text)) + text.encode()

    data = b"GGUF" + struct.pack("<IQQ", 3, 1, len(fields) + 1)
    data += string("general.architecture") + struct.pack("<I", 8) + string(arch)
    for key, value in fields.items():
        data += string(f"{arch}.{key}")
        if isinstance(value, list):
            data += struct.pack("<IIQ", 9, 4, len(value)) + struct.pack(f"<{len(value)}I", *value)
        else:
            data += struct.pack("<II", 4, value)
    data += string("blk.0.test") + struct.pack("<IQIQ", 1, 256, 0, 0)
    path.write_bytes(data + bytes(-len(data) % 32 + 1024))
    return path


class MemoryAnalysisTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "test.gguf"

    def test_hybrid_qwen_cache_and_recurrent_state(self):
        model = _model(self.path, "qwen35", {
            "block_count": 32, "full_attention_interval": 4, "attention.head_count": 16,
            "attention.head_count_kv": 4, "attention.key_length": 256,
            "ssm.conv_kernel": 4, "ssm.inner_size": 4096, "ssm.state_size": 128, "ssm.group_count": 16,
        })
        info = inspect_gguf(model)
        self.assertEqual(info["kv_layers"], 8)
        self.assertEqual(info["recurrent_bytes"], 50.25 * 2**20)
        self.assertEqual(info["kv_bytes_per_token"], {"f16": 32768, "q8_0": 17408, "q4_0": 9216})
        cost = workload_cost(info, info["file_bytes"], "decode", n_gen=1, n_depth=511)
        self.assertEqual(cost["bytes_per_token"], 1024 + 16 * 2**20)
        cache = analyze_experiment(dict(id="E001-1", model=str(model)), None)["cache_analysis"]
        self.assertEqual([cache[f"kv_1k_{p}_mib"] for p in ("fp16", "q8", "q4")], [32, 17, 9])

        # 513 tokens pad to 768. Round the fixed state once, separately from KV.
        for device, field, overhead in (("cpu", "ram_mib", 1536), ("CUDA0", "vram_mib", 1024)):
            config = dict(prompt=512, generation=1, device=device)
            estimate = candidates([model], {}, config)[0]["estimate"]
            self.assertEqual(estimate["kv_mib"], 24)
            self.assertEqual(estimate[field], 1 + 24 + 51 + overhead)

    def test_kv_widths_and_block_scales(self):
        model = _model(self.path, "llama", {
            "block_count": 2, "attention.head_count": 4, "attention.head_count_kv": 2,
            "attention.key_length": 64, "attention.value_length": 32,
        })
        info = inspect_gguf(model)
        self.assertEqual(info["kv_bytes_per_token"], {"f16": 768, "q8_0": 408, "q4_0": 216})
        self.assertEqual(kv_bytes_per_token(info | {"value_dim": 16}), {"f16": 640})
        self.assertIsNone(info["recurrent_bytes"])

    def test_unknown_cache_layout_cannot_be_treated_as_all_attention_heads(self):
        fields = {"block_count": 2, "attention.head_count": 4, "attention.key_length": 64}
        for arch, kv_heads in (("llama", 0), ("llama", [2, 1]), ("qwen35", 2)):
            with self.subTest(arch=arch, heads=kv_heads):
                model = _model(self.path, arch, fields | {"attention.head_count_kv": kv_heads})
                self.assertEqual(inspect_gguf(model)["kv_bytes_per_token"], {})
        for dim in (None, False, -1, 0):
            self.assertEqual(kv_bytes_per_token(dict(n_layers=1, head_count_kv=4, head_dim=dim)), {})

    def test_sample_logging_only_if_supported(self):
        help_text = "-m -ngl -t -p -n -b -r -o json\n"
        for flags, expected in (("", []), ("-v, --verbose", ["-v"]), ("--verbose", ["--verbose"])):
            args = benchmark_args(help_text + flags, self.path)
            self.assertEqual([arg for arg in args if arg in ("-v", "--verbose")], expected)

    def test_saved_allocations_api(self):
        folder = self.root / "results" / "gpu" / "GR-123"
        (folder / "raw").mkdir(parents=True)
        record = dict(id=folder.name, kind="single", rows=[dict(batch=128, decode=10)])
        manifest = folder / "record.json"
        manifest.write_text(json.dumps(record))
        url = "/api/profiler/memory/"
        with TestClient(create_app(self.root, self.root / "bench"), base_url="http://127.0.0.1") as client:
            self.assertEqual(client.get(url + "E001-1").status_code, 404)
            self.assertEqual(client.get(url + "GR-1").status_code, 404)
            self.assertEqual(client.get(url + folder.name).json(), [])
            (folder / "raw" / "case-1.stderr").write_text(
                "load_tensors: CUDA0 model buffer size = 200 MiB\nllama_context: n_ctx = 512\n"
                "llama_kv_cache: CUDA0 KV buffer size = 16 MiB\n")
            segment, = client.get(url + folder.name).json()
            self.assertEqual(segment["context"], 512)
            self.assertEqual({x["kind"]: x["mib"] for x in segment["buffers"]}, {"model": 200, "kv": 16})
            manifest.write_text(json.dumps(record | {"status": "failed"}))
            self.assertEqual(client.get(url + folder.name).status_code, 400)
