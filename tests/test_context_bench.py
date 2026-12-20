"""E005 must time generation on an executed, non-empty prompt."""

import json
import subprocess
import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from unittest.mock import patch

from backend.context_bench import _verified_result, run_context


class ContextTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.model = self.folder / "tiny.gguf"
        self.model.write_bytes(b"GGUF" + bytes(4) + (1).to_bytes(8, "little"))
        self.item = dict(model_filename=str(self.model), n_gpu_layers=0, devices="none",
                         n_threads=4, n_gen=128, n_prompt=0, n_depth=512, n_batch=512,
                         samples_ns=[2_000_000_000], samples_ts=[64.0])
        self.cancel = Event()

    @staticmethod
    def log(depth):
        return f"llama_perf_context_print: prompt eval time =   0.00 ms /  {depth} tokens"

    def test_rejects_wrong_depth_timing_and_non_generation_phases(self):
        for fields in ({"n_depth": 0}, {"n_depth": None}, {"n_gen": 127}, {"n_prompt": 512},
                       {"n_threads": 3}, {"n_gpu_layers": 999}, {"n_batch": 128},
                       {"samples_ns": [1]}, {"samples_ts": [64.0, 64.0]}, {"samples_ts": [float("inf")]}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                _verified_result(json.dumps([{**self.item, **fields}]), self.log(512), self.model, "none", 4, 512, 512)
        with self.assertRaises(ValueError):
            _verified_result(json.dumps([self.item, self.item]), self.log(512), self.model, "none", 4, 512, 512)

    def test_does_not_trust_requested_depth_when_log_disagrees(self):
        for log in ("", self.log(256)):
            with self.subTest(log=log), self.assertRaisesRegex(ValueError, "预填"):
                _verified_result(json.dumps([self.item]), log, self.model, "none", 4, 512, 512)

    def test_gpu_requires_complete_offload_to_requested_device(self):
        item = dict(self.item, n_gpu_layers=999, devices="CUDA0", backends="CUDA")
        log = self.log(512) + "\nload_tensors: offloaded 25/25 layers to GPU\n   CUDA0 model buffer size = 123.5 MiB"

        def verify(text):
            return _verified_result(json.dumps([item]), text, self.model, "CUDA0", 4, 512, 512)

        self.assertEqual(verify(log)["offloaded"], 25)
        for bad in (log.replace("25/25", "10/25"), log.replace("CUDA0", "CUDA1")):
            with self.assertRaisesRegex(ValueError, "卸载"):
                verify(bad)

    def test_custom_measurement_and_energy_follow_requested_parameters(self):
        item = dict(self.item, n_gpu_layers=999, devices="CUDA0", backends="CUDA",
                    n_gen=64, n_ubatch=128, type_k="q4_0", type_v="q4_0", flash_attn=1,
                    samples_ts=[32.0])
        log = self.log(512) + "\noffloaded 25/25 layers to GPU\nCUDA0 model buffer size = 123.5 MiB"
        def execute(folder, record, *_args, **kwargs):
            args = record["argv"]
            for flag, value in {"-n": "64", "-ub": "128", "-ctk": "q4_0", "-ctv": "q4_0", "-fa": "on"}.items():
                self.assertEqual(args[args.index(flag) + 1], value)
            record.update(stdout="raw/test.stdout", stderr="raw/test.stderr")
            (folder / record["stdout"]).write_text(json.dumps([item]))
            (folder / record["stderr"]).write_text(log)

        with patch("backend.context_bench.execute", side_effect=execute), patch("backend.context_bench._check_memory"), \
                patch("backend.context_bench.Measurement") as measurement:
            meter = measurement.return_value.__enter__.return_value
            meter.summary.return_value = {}
            options = dict(generation=64, ubatch=128, kv_cache="q4_0")
            row, = run_context(Path("llama-bench"), self.model, "CUDA0", 4, 512, [512], self.cancel,
                               lambda _: None, "GPU-A", self.folder, **options)
        self.assertTrue(row["verified"], row["error"])
        self.assertEqual(row["generated_tokens"], 64)
        self.assertEqual(row["decode"], 32)
        meter.summary.assert_called_once_with(512 + 64)
        for wrong in (dict(type_k="f16"), dict(type_v=None), dict(n_ubatch=512),
                      dict(flash_attn=0), dict(n_gen=128), dict(samples_ts=[64.0])):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                _verified_result(json.dumps([item | wrong]), log, self.model, "CUDA0", 4, 512, 512, **options)

    def run_cpu(self, levels, emitted):
        return run_context(Path("llama-bench"), self.model, "none", 4, 512, levels,
                           self.cancel, lambda _: None, None, self.folder, on_row=emitted.append)

    def test_independent_depths_callback_and_timeout_recovery(self):
        def execute(folder, record, cancel, **kwargs):
            argv = record["argv"]
            self.assertEqual(argv[argv.index("-p") + 1], "0")
            self.assertEqual(argv[argv.index("-n") + 1], "128")
            self.assertEqual(argv[argv.index("-dev") + 1], "none")
            self.assertIs(cancel, self.cancel)
            if argv[argv.index("-d") + 1] == "1024":
                raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
            record.update(stdout="raw/one.stdout", stderr="raw/one.stderr", peak_rss_bytes=2**24)
            (folder / record["stdout"]).write_text(json.dumps([self.item]), encoding="utf8")
            (folder / record["stderr"]).write_text(self.log(512), encoding="utf8")

        events = []
        with patch("backend.context_bench.execute", side_effect=execute), patch("backend.context_bench._check_memory"):
            rows = self.run_cpu([1024, 512], events)
        self.assertEqual(events, rows)
        self.assertIn("超时", rows[0]["error"])
        self.assertFalse(rows[0]["verified"])
        self.assertIsNone(rows[0]["decode"])
        self.assertTrue(rows[1]["verified"])
        self.assertEqual(rows[1]["decode"], 64.0)
        self.assertEqual(rows[1]["process_peak_mib"], 16)
        self.assertIsNone(rows[1]["peak_mib"])
        self.assertIsNone(rows[1]["prefill"])
        self.assertEqual(rows[1]["context_tokens"], 512)
        self.assertEqual(rows[1]["generated_tokens"], 128)

    def test_cancel_does_not_publish_partial_row(self):
        events = []
        with patch("backend.context_bench.execute", side_effect=CancelledError), patch("backend.context_bench._check_memory"):
            with self.assertRaises(CancelledError):
                self.run_cpu([512, 1024], events)
        self.assertEqual(events, [])

    def test_unsupported_depth_is_not_replaced_with_empty_prompt(self):
        def unsupported(folder, record, *_args, **_kwargs):
            record.update(stderr="raw/bad.stderr", exit_code=1)
            (folder / record["stderr"]).write_text("invalid parameter: -d", encoding="utf8")
            raise ValueError("llama-bench exit 1")

        with patch("backend.context_bench.execute", side_effect=unsupported) as execute, \
                patch("backend.context_bench._check_memory"):
            row, = self.run_cpu([512], [])
        self.assertEqual(execute.call_count, 1)
        self.assertIn("--n-depth", row["error"])
        self.assertFalse(row["verified"])
        self.assertIsNone(row["decode"])
