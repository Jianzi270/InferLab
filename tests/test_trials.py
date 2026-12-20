import json
import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from unittest.mock import patch

from backend.trials import measure


class TrialTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / "raw").mkdir()
        model = self.folder / "模型 1.gguf"
        model.write_bytes(b"GGUF" + bytes(4) + (1).to_bytes(8, "little"))
        self.config = dict(model=str(model), threads=8, batch=512, gpu_layers=0, kv_cache="q4_0")
        self.flags = dict(ngl=True, device=True, batch=True, cache_type_k=True, cache_type_v=True,
                          flash_attn=True, json_output=True)
        base = dict(model_filename=str(model), n_threads=8, n_batch=512, n_gpu_layers=0,
                    type_k="q4_0", type_v="q4_0", flash_attn=1, devices="none",
                    backends="CPU", build_number=12977)
        self.rows = [base | dict(n_prompt=0, n_gen=128, samples_ts=[15.5]),
                     base | dict(n_prompt=512, n_gen=0, avg_ts=72.5)]
        self.cancel = Event()
        stub = patch("backend.trials.execute", side_effect=self.execute)
        self.execute_mock = stub.start()
        self.addCleanup(stub.stop)

    def execute(self, folder, record, cancel):
        self.assertIs(cancel, self.cancel)
        record.update(stdout="raw/test.stdout", stderr="raw/test.stderr",
                      exit_code=0, peak_rss_bytes=5242880)
        (folder / record["stdout"]).write_text(json.dumps(self.rows), encoding="utf8")

    def trial(self):
        return measure(self.folder, Path("llama-bench.exe"), self.config, "test", self.cancel, self.flags)

    def test_quantized_cpu(self):
        result = self.trial()
        self.assertEqual(result["status"], "completed", result["error"])
        self.assertEqual((result["prefill"], result["decode"], result["peak_mib"]), (72.5, 15.5, 5))
        self.assertEqual(result["backend"]["build_number"], 12977)
        self.assertEqual(result["kv_cache"], "q4_0")
        args = result["argv"][1:]
        self.assertEqual(dict(zip(args[::2], args[1::2])), {
            "-m": self.config["model"], "-ngl": "0", "-dev": "none", "-t": "8", "-b": "512",
            "-p": "512", "-n": "128", "-r": "1", "-o": "json",
            "-ctk": "q4_0", "-ctv": "q4_0", "-fa": "on",
        })

    def test_gpu_f16(self):
        self.config.update(kv_cache="f16", gpu_layers=6)
        self.flags.update(flash_attn=False)
        for row in self.rows:
            row.update(type_k="f16", type_v="f16", flash_attn=-1, devices="auto",
                       n_gpu_layers=6, backends="Vulkan")
        result = self.trial()
        self.assertEqual(result["status"], "completed", result["error"])
        self.assertNotIn("-dev", result["argv"])
        self.assertNotIn("-fa", result["argv"])
        self.assertEqual(result["argv"][result["argv"].index("-ngl") + 1], "6")
        self.rows[0]["backends"] = "CPU"
        self.assertEqual(self.trial()["status"], "failed")

    def test_out_of_contract_results_have_no_scores(self):
        valid = self.rows[0]
        for change in (dict(n_batch=128), dict(n_threads=1), dict(n_gpu_layers=4), dict(type_k="q8_0"),
                       dict(type_v="f16"), dict(flash_attn=-1), dict(model_filename="other.gguf"),
                       dict(n_gen=0), dict(samples_ts=[2, 4]), dict(samples_ts=[float("inf")]),
                       dict(build_number=0), dict(devices="auto")):
            with self.subTest(change=change):
                self.rows[0] = valid | change
                result = self.trial()
                self.assertEqual(result["status"], "failed")
                self.assertTrue(result["error"])
                self.assertIsNone(result["prefill"])
                self.assertIsNone(result["decode"])
                self.assertEqual(result["exit_code"], 0)
                self.assertTrue((self.folder / result["stdout"]).exists())

    def test_missing_flag_or_early_cancel_does_not_spawn(self):
        self.flags["flash_attn"] = False
        self.assertEqual(self.trial()["status"], "failed")
        self.cancel.set()
        self.assertEqual(self.trial()["status"], "cancelled")
        self.execute_mock.assert_not_called()

    def test_subprocess_failure_and_cancellation(self):
        def failed(folder, record, cancel):
            record.update(exit_code=7, stderr="raw/test.stderr")
            raise ValueError("backend failed")

        self.execute_mock.side_effect = failed
        result = self.trial()
        self.assertEqual((result["status"], result["exit_code"]), ("failed", 7))
        self.assertEqual(result["stderr"], "raw/test.stderr")
        self.execute_mock.side_effect = CancelledError
        self.assertEqual(self.trial()["status"], "cancelled")

    def test_custom_workload_options_and_flag_checks(self):
        self.flags.update(depth=True, ubatch=True)
        self.config.update(prompt=1024, generation=64, depth=256, ubatch=128)
        for row in self.rows:
            row.update(n_depth=256, n_ubatch=128)
        self.rows[0].update(n_prompt=0, n_gen=64)
        self.rows[1].update(n_prompt=1024, n_gen=0)
        result = self.trial()
        self.assertEqual(result["status"], "completed", result["error"])
        args = result["argv"][1:]
        parsed = dict(zip(args[::2], args[1::2]))
        self.assertEqual((parsed["-p"], parsed["-n"], parsed["-d"], parsed["-ub"]), ("1024", "64", "256", "128"))

        self.flags["depth"] = False
        self.assertEqual(self.trial()["status"], "failed")
        self.flags["depth"] = True
        self.config["ubatch"] = 1024  # exceeds batch=512
        self.assertEqual(self.trial()["status"], "failed")
