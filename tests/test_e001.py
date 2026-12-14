import csv
import io
import json
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from backend import e001, runtime
from backend.bench import benchmark_args, check_model, parse_sample


class ParseTests(unittest.TestCase):
    def setUp(self):
        self.pair = [
            dict(n_prompt=512, n_gen=0, samples_ts=[101.25], n_threads=4, n_gpu_layers=0),
            dict(n_prompt=0, n_gen=128, avg_ts=10.5, n_threads=4, n_gpu_layers=0),
        ]

    def test_standalone_stages(self):
        rates, _ = parse_sample(json.dumps(self.pair).encode(), 4)
        self.assertEqual(rates, {"prefill": 101.25, "decode": 10.5})

    def test_invalid_measurements(self):
        for change in (dict(n_prompt=1), dict(n_gen=0), dict(n_gpu_layers=1),
                       dict(n_threads=8), dict(n_batch=64), dict(avg_ts=0),
                       dict(avg_ts=True), dict(avg_ts=float("nan")), dict(avg_ts=float("inf")),
                       dict(samples_ts=[10, 11]), dict(samples_ns=[1, 2])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bad = [self.pair[0], self.pair[1] | change]
                parse_sample(json.dumps(bad).encode(), 4)
        for bad in (b"[", b"{}", b"[]", b"[{},{}]", json.dumps(self.pair * 2).encode()):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_sample(bad, 4)

    def test_reject_unavailable_options_before_sampling(self):
        for help_text in ("-m -ngl -t -b -p -n -r -o jsonl", "-m -ngl -t -b -pg -n -r -o json"):
            with self.assertRaises(ValueError):
                benchmark_args(help_text, Path("test.gguf"))


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "路径 with spaces"
        self.root.mkdir()
        self.output = self.root / "results"
        self.log = io.StringIO()
        self.enter_patches()

    def enter_patches(self):
        popen = subprocess.Popen
        script = str(Path(__file__).with_name("fake_bench.py"))

        def launch(cmd, **kwargs):
            return popen([cmd[0], script, *cmd[1:]], **kwargs)

        for p in (patch("backend.e001.environment", return_value={}),
                  patch("backend.runtime.subprocess.Popen", side_effect=launch)):
            p.start()
            self.addCleanup(p.stop)

    def invoke(self, mode, threads=("1", "2"), repeats=1):
        model = self.root / f"{mode}.gguf"
        model.write_bytes(b"GGUF" + bytes(4) + (1).to_bytes(8, "little"))
        with redirect_stdout(self.log), redirect_stderr(self.log):
            code = e001.main(["--bench", sys.executable, "--model", str(model),
                              "--threads", *threads, "--repeats", str(repeats),
                              "--output", str(self.output)])
        self.folder, = self.output.iterdir()
        self.manifest = json.loads((self.folder / "experiment.json").read_text(encoding="utf-8"))
        return code

    def table(self, name):
        with (self.folder / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_run_and_rebuild(self):
        self.assertEqual(self.invoke("ok", ("2", "1"), 2), 0, self.log.getvalue())
        self.assertEqual(self.manifest["status"], "completed")
        self.assertEqual(len(self.manifest["runs"]), 5)
        self.assertEqual(len(self.table("samples.csv")), 8)
        summary = self.table("summary.csv")
        self.assertEqual([float(r["speedup_vs_1"]) for r in summary], [2, 2, 1, 1])
        self.assertEqual([float(r["median_tokens_per_s"]) for r in summary], [160, 20, 80, 10])
        saved = {p: p.read_bytes() for p in self.folder.glob("*.csv")}
        for path in saved:
            path.unlink()
        with redirect_stdout(self.log):
            self.assertEqual(e001.main(["--rebuild", str(self.folder)]), 0)
        self.assertEqual({p: p.read_bytes() for p in saved}, saved)

    def test_missing_field(self):
        self.assertEqual(self.invoke("missing"), 1)
        self.assertIn("avg_ts", self.log.getvalue())
        self.assertEqual(self.manifest["runs"][-1]["status"], "failed")
        self.assertEqual(self.table("samples.csv"), [])

    def test_raw_samples_drive_median_and_range_without_baseline(self):
        self.assertEqual(self.invoke("ok", ("4",), 3), 0)
        for i, value in enumerate([23, 10, 90], 1):
            path = self.folder / f"raw/t4-s{i}.stdout"
            rows = json.loads(path.read_bytes())
            rows[0]["samples_ts"] = [value]
            path.write_text(json.dumps(rows), encoding="utf-8")
        e001.rebuild(self.folder)
        _, decode = self.table("summary.csv")
        self.assertEqual(decode["phase"], "decode")
        self.assertEqual(decode["median_tokens_per_s"], "23")
        self.assertEqual(decode["min_tokens_per_s"], "10")
        self.assertEqual(decode["max_tokens_per_s"], "90")
        self.assertEqual(decode["speedup_vs_1"], "")

    def test_fallback_warmup_is_excluded(self):
        original = e001.run_once

        def old_bench(*args):
            result = original(*args)
            if isinstance(result, str):
                return result.replace("--no-warmup", "")
            return result

        with patch.object(e001, "run_once", side_effect=old_bench):
            self.assertEqual(self.invoke("ok", ("1",)), 0)
        self.assertEqual([r["kind"] for r in self.manifest["runs"]], ["probe", "warmup", "sample"])
        self.assertEqual(len(self.table("samples.csv")), 2)

    def test_nonzero_exit_preserves_first_group(self):
        self.assertEqual(self.invoke("fail"), 1)
        self.assertEqual(self.manifest["status"], "failed")
        self.assertEqual(self.manifest["runs"][-1]["exit_code"], 7)
        self.assertIn("model load failed", self.log.getvalue())
        self.assertIn("partial data", (self.folder / "raw/t2-s1.stdout").read_text())
        self.assertEqual([r["threads"] for r in self.table("samples.csv")], ["1", "1"])

    def test_ctrl_c_reaps_child_and_keeps_only_completed_samples(self):
        original = runtime.monitor
        children = []

        def interrupt(proc, record):
            if record["sample"] == 2:
                children.append(proc)
                signal.raise_signal(signal.SIGINT)
            original(proc, record)

        with patch.object(runtime, "monitor", side_effect=interrupt):
            self.assertEqual(self.invoke("ok", repeats=3), 130)
        self.assertIsNotNone(children[0].returncode)
        self.assertEqual(self.manifest["status"], "cancelled")
        self.assertEqual(self.manifest["runs"][-1]["status"], "cancelled")
        self.assertEqual(len(self.table("samples.csv")), 2)
        for row in self.table("summary.csv"):
            self.assertEqual(row["complete"], "False")
            self.assertEqual(row["speedup_vs_1"], "")

    def test_invalid_model(self):
        model = self.root / "broken.gguf"
        for contents in (None, b"hello", b"GGUF" + bytes(12)):
            if contents:
                model.write_bytes(contents)
            with self.assertRaises(ValueError):
                check_model(model)
