import json
import tempfile
import time
import unittest
from concurrent.futures import CancelledError
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import benchmark_center
from backend.server import create_app


class CenterTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        bench = root / "llama-bench.exe"
        bench.touch()
        self.output = root / "results"
        self.fake = stack.enter_context(patch("backend.benchmark_center.experiment"))
        stack.enter_context(patch("backend.gpu_monitor.devices", return_value=[dict(name="card", uuid="GPU-A")]))
        self.client = stack.enter_context(TestClient(create_app(root, bench), base_url="http://127.0.0.1",
                                                     headers={"X-InferLab": "1"}))
        self.model = root / "models" / "tiny.gguf"
        self.model.write_bytes(b"GGUF" + bytes(4) + (1).to_bytes(8, "little"))

    def submit(self, kind="context", levels=(64, 256), **updates):
        data = dict(kind=kind, levels=list(levels), threads=1, model=str(self.model),
                    uuids=[] if kind == "context" else ["GPU-A"])
        return self.client.post("/api/benchmarks", json={**data, **updates})

    def finished(self):
        for _ in range(300):
            state = self.client.get("/api/state").json()
            if all(j["status"] in ("failed", "completed", "cancelled") for j in state["jobs"]):
                return state
            time.sleep(.01)
        self.fail("queue did not finish")

    def test_context_and_partial(self):
        def partial(req, bench, folder, devices, cancel, progress, on_row):
            self.assertFalse(devices)
            rows = [dict(decode=87.5, verified=True, context_tokens=64),
                    dict(error="该长度未验证", context_tokens=256)]
            for row in rows:
                on_row(row)
            return dict(rows=rows, backend="CPU")

        self.fake.side_effect = partial
        self.assertEqual(self.submit().status_code, 202)
        state = self.finished()
        job, entry = state["jobs"][0], state["benchmarks"][0]
        self.assertEqual((job["code"], job["done"], job["total"]), ("E005", 2, 2))
        self.assertTrue(entry["partial"] and job["partial"])
        self.assertEqual(entry["decode"], 87.5)
        key = job["folder"]
        record = self.client.get("/api/benchmarks/" + key).json()
        self.assertEqual(record["config"]["levels"], [64, 256])
        self.assertEqual(self.client.get("/api/gpu/analyze/" + key).status_code, 404)

    def test_no_published_score_for_failed_standard(self):
        def broken(*args, on_row):
            on_row(dict(sample=1, decode=50))
            raise ValueError("unconfirmed")

        self.fake.side_effect = broken
        self.assertEqual(self.submit("standard", []).status_code, 202)
        state = self.finished()
        summary = state["benchmarks"][0]
        self.assertEqual(summary["status"], "failed")
        self.assertIsNone(summary["decode"])
        item = benchmark_center.detail(self.output, summary["id"])
        self.assertEqual(len(item["samples"]), 1)
        self.assertFalse(item["rows"])
        self.assertFalse((self.output / "gpu" / item["id"] / "record.json").exists())

    def test_serial_queue_and_cancel(self):
        started = Event()

        def block(req, bench, folder, devices, cancel, progress, on_row):
            progress("sampling")
            started.set()
            cancel.wait(3)
            raise CancelledError

        self.fake.side_effect = block
        active = self.submit().json()["id"]
        self.assertTrue(started.wait(2))
        waiting = self.client.post("/api/jobs", json={"threads": [1], "model": str(self.model), "repeats": 1}).json()["id"]
        jobs = self.client.get("/api/state").json()["jobs"]
        self.assertEqual(jobs[0]["progress"], "sampling")
        self.assertEqual(jobs[1]["status"], "queued")
        self.assertEqual(self.client.post("/api/gpu/probe", json={"uuid": "GPU-A"}).status_code, 409)
        for key in [waiting, active]:
            self.assertEqual(self.client.post("/api/jobs/" + key + "/cancel").status_code, 200)
        state = self.finished()
        self.assertEqual([j["status"] for j in state["jobs"]], ["cancelled"] * 2)
        self.assertEqual(state["benchmarks"][0]["status"], "cancelled")

    def test_preexisting_gpu_history(self):
        folder = self.output / "gpu" / "GR-123"
        folder.mkdir(parents=True)
        row = dict(id=folder.name, device_name="A", kind="single", started="2026-01-01",
                   model="q.gguf", threads=2, rows=[dict(batch=128, decode=10)])
        (folder / "record.json").write_text(json.dumps(row))
        entry = self.client.get("/api/state").json()["benchmarks"][0]
        self.assertEqual((entry["code"], entry["decode"], entry["status"]), ("E004", 10, "completed"))

    def test_reject_invalid_workloads(self):
        self.assertEqual(self.submit("standard", [1]).status_code, 422)
        self.assertEqual(self.submit("hybrid", [0]).status_code, 422)
        self.assertEqual(self.submit("single", [64], uuids=[]).status_code, 422)
        self.assertEqual(self.submit("load", [33]).status_code, 422)
        self.assertEqual(self.submit(levels=[20]).status_code, 422)
        self.assertEqual(self.submit(uuids=["missing"]).status_code, 400)
        self.assertEqual(self.submit(model="missing.gguf").status_code, 400)
        self.assertIsNone(benchmark_center.detail(self.output, "GR-../x"))
        self.fake.assert_not_called()
