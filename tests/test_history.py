import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from backend.history import History


SUMMARY = (
    "threads,phase,count,complete,median_tokens_per_s,min_tokens_per_s,max_tokens_per_s,speedup_vs_1\n"
    "4,prefill,1,True,87.2,87.2,87.2,\n"
    "4,decode,1,True,23,23,23,\n"
)
SAMPLES = (
    "threads,sample,phase,tokens_per_s,run,process_peak_mib\n"
    "4,1,prefill,87.2,t4-s1,100.5\n"
    "4,1,decode,23,t4-s1,100.5\n"
)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "测试 results"
        self.output.mkdir()
        self.base = dict(
            experiment="E001", schema=1, status="completed", threads=[4], repeats=1,
            started="2026-12-14T08:00:00+08:00", ended="2026-12-14T08:01:00+08:00",
            model=dict(path=str(self.output / "模型.gguf"), bytes=8000),
            environment={"cpu": "test CPU"}, runs=[{"id": "t4-s1"}],
        )

    def record(self, name, **changes):
        folder = self.output / name
        folder.mkdir(exist_ok=True)
        (folder / "experiment.json").write_text(
            json.dumps(self.base | changes), encoding="utf-8"
        )
        return folder

    def tables(self, folder, summary=SUMMARY, samples=SAMPLES):
        (folder / "summary.csv").write_text(summary, encoding="utf-8")
        (folder / "samples.csv").write_text(samples, encoding="utf-8")

    def test_import_cli_history_and_reopen(self):
        folder = self.record("E001-01", backend={"build_number": 12977})
        self.tables(folder)
        self.record("E001-02", status="failed", error="bad model", started="2026-12-14T02:00:00+00:00")
        history = History(self.output)
        failed, good = history.list()
        self.assertEqual([failed["id"], good["id"]], ["E001-02", "E001-01"])
        self.assertEqual(failed["error"], "bad model")
        self.assertIsNone(failed["peak_mib"])
        self.assertEqual(good["peak_mib"], 100.5)
        self.assertNotIn("runs", good)
        self.assertEqual(good["backend"]["build_number"], 12977)
        self.assertEqual(good["model"], self.base["model"]["path"])
        self.assertIs(good["summary"][0]["complete"], True)
        self.assertIsNone(good["summary"][0]["speedup_vs_1"])
        detail = history.get("E001-01")
        self.assertEqual(detail["runs"], self.base["runs"])
        self.assertEqual(detail["environment"], self.base["environment"])
        self.assertEqual(detail["samples"][0]["tokens_per_s"], 87.2)
        self.assertEqual(detail["samples"][0]["sample"], 1)
        self.assertIsNone(history.get("' OR 1=1 --"))
        with patch("backend.history._read", side_effect=AssertionError("Unchanged files parsed again")):
            self.assertEqual(History(self.output).get("E001-01"), detail)

    def test_incomplete_and_corrupt_writes_skip_then_refresh(self):
        folder = self.record("E001-01")
        self.record("E001-bad", schema=99)
        self.record("E001-broken", model={})
        (self.output / "E001-broken" / "experiment.json").write_text("{", encoding="utf-8")
        history = History(self.output)
        self.assertEqual(history.list(), [])
        self.tables(folder, samples=SAMPLES.replace("87.2", "nan"))
        history.refresh()
        self.assertEqual(history.list(), [])
        self.tables(folder)
        history.refresh()
        self.assertEqual(len(history.list()), 1)
        self.tables(folder, samples="threads,sample")
        history.refresh()
        self.assertEqual(history.get(folder.name)["peak_mib"], 100.5)
        self.tables(folder, samples=SAMPLES.replace("100.5", ""))
        history.refresh()
        self.assertIsNone(history.get(folder.name)["peak_mib"])
        self.assertIsNone(history.get(folder.name)["samples"][1]["process_peak_mib"])

    def test_cancelled_keeps_partial_groups(self):
        folder = self.record("E001-01", status="cancelled", repeats=2)
        self.tables(folder, summary=SUMMARY.replace("True", "False"))
        history = History(self.output)
        detail = history.get(folder.name)
        self.assertEqual(detail["status"], "cancelled")
        self.assertIs(detail["summary"][0]["complete"], False)
        self.assertEqual(len(detail["samples"]), 2)

    def test_running_owner_rechecked_without_mutating_manifest(self):
        folder = self.record("E001-01", status="running", owner_pid=os.getpid(), ended=None)
        with patch("backend.history._owner_alive", side_effect=[True, False]):
            history = History(self.output)
            self.assertEqual(history.get(folder.name)["status"], "running")
            history.refresh()
        self.assertEqual(history.get(folder.name)["status"], "failed")
        self.assertTrue(history.get(folder.name)["error"])
        self.assertEqual(json.loads((folder / "experiment.json").read_bytes())["status"], "running")
        self.record("E001-01", status="completed")
        self.tables(folder)
        history.refresh()
        self.assertEqual(history.get(folder.name)["status"], "completed")

    def test_parallel_polling(self):
        history = History(self.output)
        folder = self.record("E001-01")
        self.tables(folder)

        def check(_):
            history.refresh()
            self.assertEqual(len(history.list()), 1)
            return history.get(folder.name)["id"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(check, range(12))), [folder.name] * 12)
