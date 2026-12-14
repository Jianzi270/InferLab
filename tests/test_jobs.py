import csv
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from threading import Event
from unittest.mock import patch

from backend.e001 import save
from backend.jobs import Queue


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "runs"
        self.blocked = Event()
        self.block_probe = False
        popen = subprocess.Popen
        script = str(Path(__file__).with_name("fake_bench.py"))

        def launch(cmd, **kwargs):
            if ((self.block_probe and "--help" in cmd)
                    or ("-m" in cmd and Path(cmd[2]).stem == "block" and cmd[-1] == "2")):
                self.child = popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
                self.blocked.set()
                return self.child
            return popen([cmd[0], script, *cmd[1:]], **kwargs)

        for p in (patch("backend.e001.environment", return_value={}),
                  patch("backend.runtime.subprocess.Popen", new=launch)):
            p.start()
            self.addCleanup(p.stop)
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        self.queue = Queue(Path(sys.executable), self.output)
        self.addCleanup(self.queue.close)

    def model(self, name):
        path = self.root / f"{name}.gguf"
        path.write_bytes(b"GGUF" + bytes(4) + (1).to_bytes(8, "little"))
        return path

    def wait_for_idle(self):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            jobs = self.queue.list()
            if all(j["status"] in ("completed", "cancelled", "failed") for j in jobs):
                return jobs
            time.sleep(0.02)
        self.fail(f"queue did not finish: {self.queue.list()}")

    def test_running_and_queued_cancellation(self):
        first = self.queue.submit(self.model("block"), [1, 2], 1)
        second = self.queue.submit(self.model("ok"), [1], 2)
        self.assertTrue(self.blocked.wait(10))
        running, pending = self.queue.list()
        self.assertEqual(running["status"], "running")
        self.assertEqual(running["current_threads"], 2)
        self.assertEqual((running["done"], running["total"]), (1, 2))
        self.assertEqual(pending["status"], "queued")
        self.assertTrue(self.queue.cancel(second))
        self.assertTrue(self.queue.cancel(first))
        cancelled, skipped = self.wait_for_idle()
        self.assertEqual([cancelled["status"], skipped["status"]], ["cancelled", "cancelled"])
        self.assertIsNone(skipped["folder"])
        self.assertIsNotNone(self.child.returncode)
        self.assertFalse(self.queue.cancel(first))
        folder = self.output / cancelled["folder"]
        manifest = json.loads((folder / "experiment.json").read_bytes())
        self.assertEqual(manifest["status"], "cancelled")
        self.assertEqual(manifest["runs"][-1]["status"], "cancelled")
        with (folder / "samples.csv").open(newline="") as f:
            self.assertEqual([r["threads"] for r in csv.DictReader(f)], ["1", "1"])

    def test_failure_does_not_block_next_job(self):
        self.queue.submit(self.model("fail"), [1, 2], 1)
        threads = [4]
        second = self.queue.submit(self.model("ok"), threads, 1)
        threads.clear()
        self.queue.list()[1]["threads"].append(8)
        failed, completed = self.wait_for_idle()
        self.assertIn("model load failed", failed["error"])
        self.assertEqual((failed["status"], failed["done"]), ("failed", 1))
        self.assertEqual(completed["threads"], [4])
        self.assertEqual(completed["id"], second)
        self.assertEqual((completed["status"], completed["done"]), ("completed", 1))
        self.assertIsNone(completed["current_threads"])
        self.assertTrue((self.output / completed["folder"] / "summary.csv").is_file())

    def test_shutdown_during_help_without_psutil(self):
        self.block_probe = True
        model = self.model("ok")
        with patch("backend.runtime.psutil", None):
            self.queue.submit(model, [1], 1)
            self.queue.submit(model, [2], 1)
            self.assertTrue(self.blocked.wait(10))
            self.queue.close()
        self.assertIsNotNone(self.child.returncode)
        self.assertEqual([j["status"] for j in self.queue.list()], ["cancelled", "cancelled"])
        with self.assertRaises(RuntimeError):
            self.queue.submit(model, [1], 1)

    def test_invalid_config(self):
        for threads, repeats in [([], 1), ([0], 1), ([1, 1], 1), ([1], 0), ([True], 1)]:
            with self.assertRaises(ValueError):
                self.queue.submit(self.model("ok"), threads, repeats)
        self.assertFalse(self.queue.cancel("unknown"))
        self.assertEqual(self.queue.list(), [])

    @unittest.skipUnless(sys.platform == "win32", "Windows file sharing semantics")
    def test_manifest_replacement_retries_after_reader_closes(self):
        save(self.root, {"status": "running"})
        path = self.root / "experiment.json"
        with path.open("rb") as reader:
            with patch("backend.e001.time.sleep", side_effect=lambda _: reader.close()) as pause:
                save(self.root, {"status": "completed"})
                pause.assert_called_once()
        self.assertEqual(json.loads(path.read_bytes()), {"status": "completed"})
