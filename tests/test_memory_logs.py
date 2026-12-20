"""Allocation reports from saved llama-bench stderr, without running a model."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.memory_logs import read_memory_logs


LOG = """\
load_tensors:   CPU_Mapped model buffer size = 178.22 MiB
load_tensors:   CPU_Mapped model buffer size =   9.27 MiB
load_tensors:      Vulkan0 model buffer size = 205.04 MiB
llama_context: n_ctx         = 512
llama_context: n_ctx_seq     = 256
llama_context: Vulkan_Host  output buffer size = 0.95 MiB
llama_kv_cache:    Vulkan0 KV buffer size = 16.00 MiB
llama_kv_cache: size = 16.00 MiB (512 cells, 8 layers), K (f16): 8.00 MiB, V (f16): 8.00 MiB
llama_memory_recurrent: Vulkan0 RS buffer size = 50.25 MiB
sched_reserve:    Vulkan0 compute buffer size = 505.52 MiB
sched_reserve: Vulkan_Host compute buffer size = 20.53 MiB
~llama_context: Vulkan0 compute buffer size is 505.52 MiB, matches expectation of 505.52 MiB
llama_context: n_ctx = 256
llama_kv_cache: CPU KV buffer size = 2.12 MiB
llama_kv_cache: Vulkan0 KV buffer size = 0.88 MiB
"""


class MemoryLogsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "results"
        self.gpu = self.output / "gpu" / "GR-123"
        self.raw = self.gpu / "raw"
        self.raw.mkdir(parents=True)

    def gpu_record(self, kind, rows, filename="record.json", **fields):
        record = dict(id=self.gpu.name, kind=kind, rows=rows, **fields)
        (self.gpu / filename).write_text(json.dumps(record), encoding="utf-8")
        return read_memory_logs(self.output, self.gpu.name)

    def test_model_reuse_and_separate_contexts_across_repeats(self):
        samples = [dict(batch=512, decode=12.5) for _ in range(3)]
        for i in (2, 3):  # first sample's raw file is missing
            (self.raw / f"case-{i}.stderr").write_text(LOG)
        first, second = self.gpu_record("standard", samples[:1], samples=samples, status="completed")
        self.assertEqual((first["label"], first["context"], second["context"]), ("Batch 512", 512, 256))
        self.assertEqual(first["buffers"], [
            dict(device="CPU_Mapped", kind="model", mib=187.49),
            dict(device="Vulkan0", kind="model", mib=205.04),
            dict(device="Vulkan_Host", kind="output", mib=0.95),
            dict(device="Vulkan0", kind="kv", mib=16.0),
            dict(device="Vulkan0", kind="rs", mib=50.25),
            dict(device="Vulkan0", kind="compute", mib=505.52),
            dict(device="Vulkan_Host", kind="compute", mib=20.53),
        ])
        self.assertEqual(second["buffers"], first["buffers"][:2] + [
            dict(device="CPU", kind="kv", mib=2.12),
            dict(device="Vulkan0", kind="kv", mib=0.88),
        ])

    def test_old_gpu_records_preserve_indices_and_ignore_failed_rows(self):
        for i in (1, 2):
            (self.raw / f"case-{i}.stderr").write_text(LOG)
        rows = [dict(batch=64, decode=1, error="oops"), dict(batch=128, decode=2, offloaded=8)]
        self.assertEqual([s["label"] for s in self.gpu_record("single", rows)], ["Batch 128"] * 2)
        self.assertEqual([s["label"] for s in self.gpu_record("hybrid", rows)], ["卸载 8 层"] * 2)
        self.assertEqual(self.gpu_record("multi", [dict(decode=1, devices=["a", "b"])])[0]["label"],
                         "2 张 GPU")
        self.assertEqual(self.gpu_record("single", rows, status="failed"), [])
        self.assertEqual(self.gpu_record("load", rows), [])

    def test_context_attempt_requires_completion_and_verification(self):
        (self.raw / "context-1.stderr").write_text(LOG)
        row = dict(context_tokens=128, verified=True, decode=7.0)
        self.assertEqual(self.gpu_record("context", [row], "attempt.json", status="cancelled"), [])
        result = self.gpu_record("context", [row], "attempt.json", status="completed")
        self.assertEqual(result[0]["label"], "预填 128 token")
        row["verified"] = False
        self.assertEqual(self.gpu_record("context", [row], "attempt.json", status="completed"), [])

    def test_e001_completed_samples_only(self):
        folder = self.output / "E001-20261214-162931-541547"
        (folder / "raw").mkdir(parents=True)
        runs = []
        for name, status in (("t1-s1", "failed"), ("t2-s1", "completed"), ("t2-s2", "completed")):
            (folder / "raw" / f"{name}.stderr").write_text(LOG)
            runs.append(dict(id=name, status=status, kind="sample"))
        data = dict(experiment="E001", runs=runs, status="completed")
        (folder / "experiment.json").write_text(json.dumps(data))
        result = read_memory_logs(self.output, folder.name)
        self.assertEqual([s["label"] for s in result], ["2 线程", "2 线程"])

    def test_no_untrusted_paths_partial_or_oversized_files(self):
        row = dict(batch=512, decode=1, raw=dict(stderr="../../other.stderr"))
        (self.output / "other.stderr").write_text(LOG)
        for content in ("", "not a log", LOG.split("llama_context:")[0], LOG + " " * 2**22):
            (self.raw / "case-1.stderr").write_text(content)
            self.assertEqual(self.gpu_record("single", [row]), [])
        (self.raw / "case-1.stderr").write_text(LOG)
        for key in ("GR-123/../GR-123", "E001-../gpu/GR-123", "GR-123\n", "GR-１２３"):
            self.assertEqual(read_memory_logs(self.output, key), [])
        (self.gpu / "record.json").write_text("{")
        self.assertEqual(read_memory_logs(self.output, self.gpu.name), [])

    def test_resolved_path_outside_results_is_not_followed(self):
        target = self.output.parent / "other.stderr"
        target.write_text(LOG)
        log = self.raw / "case-1.stderr"
        log.write_text(LOG)
        # Emulate a symlink on hosts where only an administrator can create one.
        resolve = Path.resolve

        def redirected(path, *args, **kwargs):
            return target if path.name == log.name else resolve(path, *args, **kwargs)

        with patch.object(Path, "resolve", redirected):
            self.assertEqual(self.gpu_record("single", [dict(batch=512, decode=1)]), [])
