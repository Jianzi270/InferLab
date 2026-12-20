import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import CancelledError
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from unittest.mock import patch

from backend import fit_measure, runtime


class FitMeasureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.model = self.folder / "模型 Q4.gguf"
        self.model.write_bytes(b"GGUF" + bytes(4) + (1).to_bytes(8, "little"))
        self.config = dict(device="cpu", prompt=4096, generation=64, threads=4, repeats=2, timeout=12)
        self.flags = dict(combined=True, device=True, verbose=True, ngl=True, batch=True, json_output=True)
        self.cancel = Event()
        self.events = []
        self.patch_row = {}
        self.log = "load_tensors: offloaded 25/25 layers to GPU"
        self.stub = patch.object(fit_measure, "execute", side_effect=self.fake_run)
        self.execute = self.stub.start()
        self.addCleanup(self.stub.stop)
        ram = patch.object(fit_measure, "psutil")
        self.memory = ram.start().virtual_memory.return_value
        self.memory.available = 4 * 2**30
        self.addCleanup(ram.stop)

    def fake_run(self, folder, run, cancel, *, timeout, sample_process):
        self.assertEqual(timeout, 12)
        self.assertIs(cancel, self.cancel)
        args = run["argv"]
        name = run["id"]
        run.update(stdout=f"raw/{name}.stdout", stderr=f"raw/{name}.stderr",
                   exit_code=0, peak_rss_bytes=10 * 2**20 if name == "check" else 8 * 2**20)
        sample_process(1234)
        sample_process(1234)
        base = dict(model_filename=str(self.model), devices=args[args.index("-dev") + 1],
                    n_gpu_layers=int(args[args.index("-ngl") + 1]), n_threads=4, n_batch=512,
                    build_number=1, backends="Vulkan", type_k="f16", type_v="f16")
        if "-pg" in args:
            self.assertEqual(args[-6:], ["-p", "0", "-n", "0", "-pg", "4096,64"])
            rows = [base | dict(n_prompt=4096, n_gen=64, samples_ts=[123])]
        else:
            p, n = (8, 4) if name == "check" else (4096, 64)
            self.assertEqual(args[-4:], ["-p", str(p), "-n", str(n)])
            rows = [base | dict(n_prompt=0, n_gen=n, samples_ts=[15]),
                    base | dict(n_prompt=p, n_gen=0, avg_ts=200)]
        rows[0].update(self.patch_row)
        (folder / run["stdout"]).write_text(json.dumps(rows), encoding="utf8")
        (folder / run["stderr"]).write_text(self.log, encoding="utf8")

    def measure(self):
        return fit_measure.measure_model(
            self.folder, Path(sys.executable), self.model, self.config, self.flags,
            self.cancel, lambda stage, done: self.events.append((stage, done)))

    def test_cpu_on_vulkan_build_preflight_not_timed(self):
        result = self.measure()
        self.assertEqual(result["status"], "completed", result["error"])
        self.assertTrue(result["verified"])
        self.assertEqual(result["actual_device"], "cpu")
        self.assertEqual(result["samples"], [dict(prefill=200, decode=15)] * 2)
        self.assertEqual(result["peak_mib"], 10)
        self.assertIsNone(result["vram_peak_mib"])
        self.assertEqual([done for _, done in self.events], [0, 0, 1, 2])
        self.assertEqual(len(result["runs"]), 3)

    def test_no_pg_never_claims_full_input_verified(self):
        self.flags["combined"] = False
        result = self.measure()
        self.assertEqual(result["status"], "completed", result["error"])
        self.assertFalse(result["verified"])
        self.assertIn("未验证", result["stage"])
        self.assertEqual(len(result["samples"]), 2)

    def test_gpu_peak_and_unknown(self):
        self.config["device"] = "Vulkan0"
        values = iter([10, 11, 15, 13, 9, 10])
        with patch.object(fit_measure, "_vram_counter", return_value=nullcontext(lambda pid: next(values) * 2**20)):
            result = self.measure()
        self.assertEqual(result["status"], "completed", result["error"])
        self.assertEqual(result["backend"]["offloaded_layers"], 25)
        self.assertEqual(result["actual_device"], "Vulkan0")
        self.assertEqual(result["vram_peak_mib"], 15)
        with patch.object(fit_measure, "_vram_counter", return_value=nullcontext(None)):
            self.assertIsNone(self.measure()["vram_peak_mib"])
            self.log = "offloaded 0/25 layers to GPU"
            self.assertEqual(self.measure()["status"], "failed")
            self.log = ""
            self.flags["verbose"] = False
            self.assertIsNone(self.measure()["actual_device"])

    def test_malformed_or_mismatched_result_stops_current_model(self):
        for change in [dict(n_prompt=128), dict(n_gen=0), dict(n_threads=1), dict(n_gpu_layers=12),
                       dict(devices="Vulkan0"), dict(model_filename="other.gguf"),
                       dict(samples_ts=[10, 20]), dict(samples_ts=[float("inf")])]:
            with self.subTest(change=change):
                self.patch_row = change
                result = self.measure()
                self.assertEqual(result["status"], "failed")
                self.assertFalse(result["verified"])
                self.assertEqual(result["samples"], [])
                self.assertEqual(len(result["runs"]), 1)
                self.assertTrue((self.folder / result["runs"][0]["stdout"]).is_file())

    def test_no_spawn_when_out_of_memory_or_cancelled(self):
        self.memory.available = 100 * 2**20
        self.assertIn("内存不足", self.measure()["error"])
        self.cancel.set()
        self.assertEqual(self.measure()["status"], "cancelled")
        self.execute.assert_not_called()

    def test_timeout_and_backend_oom_have_distinct_reasons(self):
        self.execute.side_effect = subprocess.TimeoutExpired("bench", 12)
        self.assertIn("12 秒", self.measure()["error"])

        def oom(folder, run, *args, **kwargs):
            run.update(exit_code=1, stderr="raw/oom.stderr")
            (folder / run["stderr"]).write_text("CUDA error: out of memory")
            raise ValueError("error")

        self.execute.side_effect = oom
        self.assertIn("分配失败", self.measure()["error"])

    def test_custom_batch_ubatch_and_quantized_kv_cache(self):
        self.config.update(batch=1024, ubatch=256, kv_cache="q8_0")
        self.flags.update(ubatch=True, cache_type_k=True, cache_type_v=True, flash_attn=True)

        def custom_run(folder, run, cancel, *, timeout, sample_process):
            args = run["argv"]
            for flag, expected in (("-b", "1024"), ("-ub", "256"), ("-ctk", "q8_0"), ("-ctv", "q8_0"), ("-fa", "on")):
                self.assertEqual(args[args.index(flag) + 1], expected)
            name = run["id"]
            run.update(stdout=f"raw/{name}.stdout", stderr=f"raw/{name}.stderr", exit_code=0, peak_rss_bytes=8 * 2**20)
            base = dict(model_filename=str(self.model), devices="none", n_gpu_layers=0, n_threads=4,
                        n_batch=1024, n_ubatch=256, build_number=1, backends="CPU",
                        type_k="q8_0", type_v="q8_0", flash_attn=1)
            if "-pg" in args:
                rows = [base | dict(n_prompt=4096, n_gen=64, samples_ts=[123])]
            else:
                rows = [base | dict(n_prompt=0, n_gen=64, samples_ts=[18]),
                        base | dict(n_prompt=4096, n_gen=0, avg_ts=220)]
            rows[0].update(self.patch_row)
            (folder / run["stdout"]).write_text(json.dumps(rows), encoding="utf8")
            (folder / run["stderr"]).write_text("", encoding="utf8")

        self.execute.side_effect = custom_run
        result = self.measure()
        self.assertEqual(result["status"], "completed", result["error"])
        self.assertEqual(result["backend"]["n_batch"], 1024)
        self.assertEqual(result["backend"]["n_ubatch"], 256)
        self.assertEqual(result["backend"]["type_k"], "q8_0")

        self.patch_row = dict(flash_attn=0)
        self.assertEqual(self.measure()["status"], "failed")
        self.patch_row = {}
        self.flags["flash_attn"] = False
        self.assertEqual(self.measure()["status"], "failed")


class InterruptibleRuntimeTests(unittest.TestCase):
    def test_reaps_child_and_retains_logs_on_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "raw").mkdir()
            for cause in (CancelledError, MemoryError, subprocess.TimeoutExpired):
                with self.subTest(cause=cause):
                    cancel = Event()
                    run = dict(id="slow", argv=[sys.executable, "-c", "import time;time.sleep(10)"])

                    def sample(pid):
                        if cause is CancelledError:
                            cancel.set()
                        elif cause is MemoryError:
                            raise MemoryError

                    with self.assertRaises(cause):
                        runtime.execute(folder, run, cancel, timeout=0.5, sample_process=sample)
                    self.assertIsNotNone(run["exit_code"])
                    self.assertTrue((folder / run["stdout"]).is_file())
                    self.assertTrue((folder / run["stderr"]).is_file())
