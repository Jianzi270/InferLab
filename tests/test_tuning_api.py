"""Exercise the tuning scheduler and its on-disk history without running inference."""

import json
import struct
import tempfile
import time
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from unittest.mock import patch

WEB_TESTS = (find_spec("fastapi") and find_spec("uvicorn")
             and (find_spec("httpx") or find_spec("httpx2")))
if WEB_TESTS:
    from fastapi.testclient import TestClient

    from backend.server import create_app


@unittest.skipUnless(WEB_TESTS, "API tests require FastAPI, uvicorn and httpx")
class TuningApiTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.bench = self.root / "llama-bench.exe"
        self.bench.touch()
        self.queue = stack.enter_context(patch("backend.server.Queue", autospec=True)).return_value
        self.queue.list.return_value = []
        self.queue.submit.return_value = "job1"
        self.measure = stack.enter_context(patch("backend.optimizer.measure", side_effect=self.sample))
        self.profile = stack.enter_context(patch("backend.profiler.run_hardware_profile"))
        stack.enter_context(patch("backend.optimizer.environment", return_value={"cpu": "Test CPU"}))
        stack.enter_context(patch("backend.server.snapshot", return_value={"gpus": []}))
        self.capabilities = stack.enter_context(patch(
            "backend.server.inspect_bench_capabilities", return_value={
                "exists": True, "gpu_devices": [],
                "supported_flags": dict(ngl=True, batch=True, device=True, json_output=True),
            },
        ))
        self.clients = stack.enter_context(ExitStack())
        self.restart()
        # Minimal GGUF with one tensor. Exercise model_info and real file-change checks.
        self.model = self.root / "models" / "测试 模型.gguf"
        name = b"blk.0.ffn_up.weight"
        header = (struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name
                  + struct.pack("<IQQIQ", 2, 4, 4, 0, 0))
        self.model.write_bytes(header + bytes(-len(header) % 32 + 64))
        self.request = dict(models=[str(self.model)], threads=[1], batches=[128, 256],
                            gpu_layers=[0], caches=["f16"], budget=2, repeats=2)
        self.job = dict(model=str(self.model), threads=[1], repeats=1)

    def restart(self):
        self.clients.close()
        app = create_app(self.root, self.bench)
        self.client = self.clients.enter_context(TestClient(app, base_url="http://127.0.0.1"))

    @staticmethod
    def sample(folder, bench, config, name, cancel, flags):
        return dict(id=name, status="completed", prefill=100,
                    decode=config["batch"] / 16, peak_mib=100)

    def post(self, path, data=None):
        return self.client.post(path, json=data, headers={"x-inferlab": "1"})

    def start(self, **changes):
        response = self.post("/api/tuning", self.request | changes)
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["id"]

    def detail(self, key):
        response = self.client.get("/api/tuning/" + key)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def finished(self, key):
        end = time.monotonic() + 5
        while time.monotonic() < end:
            record = self.detail(key)
            if record["status"] not in ("running", "cancelling"):
                return record
            time.sleep(0.01)
        self.fail("The tuning worker did not finish")

    def test_start_compare_controls_and_restart(self):
        self.assertEqual(self.client.get("/api/tuning").json(), [])
        key = self.start()
        detail = self.finished(key)
        self.assertEqual(detail["status"], "completed", detail.get("error"))
        self.assertEqual((detail["space"], detail["done"], detail["total"]), (2, 6, 6))
        self.assertEqual(detail["result"]["winner"], "C02")
        self.assertEqual(detail["result"]["gain_pct"], 100)
        self.assertEqual(detail["settings"]["models"], [str(self.model)])
        self.assertEqual(self.measure.call_count, 6)
        self.assertEqual([r["stage"] for r in detail["candidates"][1]["samples"]],
                         ["screen", "validation", "validation"])
        self.assertIsNone(self.client.get("/api/state").json()["tuning"])
        self.assertEqual(self.post(f"/api/tuning/{key}/cancel").status_code, 409)
        other = self.start(min_decode=99)
        self.assertEqual(self.finished(other)["status"], "no_match")
        self.restart()
        history = self.client.get("/api/tuning").json()
        self.assertEqual([r["id"] for r in history], [other, key])
        self.assertIsNone(history[0]["result"])
        self.assertEqual(history[1]["result"], detail["result"])
        self.assertEqual(self.detail(key), detail)
        self.assertEqual(self.measure.call_count, 8)

    def test_tuning_blocks_other_work_cancel_retains_samples_then_unlocks(self):
        entered = Event()

        def wait_for_cancel(folder, bench, config, name, cancel, flags):
            if config["batch"] == 128:
                return self.sample(folder, bench, config, name, cancel, flags)
            entered.set()
            if not cancel.wait(10):
                raise TimeoutError("cancel signal missing")
            return dict(id=name, status="cancelled")

        self.measure.side_effect = wait_for_cancel
        key = self.start()
        self.assertTrue(entered.wait(5))
        self.assertEqual(self.detail(key)["done"], 1)
        self.assertEqual(self.client.get("/api/state").json()["tuning"], key)
        self.assertEqual(self.post("/api/tuning", self.request).status_code, 409)
        self.assertEqual(self.post("/api/jobs", self.job).status_code, 409)
        self.assertEqual(self.post("/api/profiler/run").status_code, 409)
        self.queue.submit.assert_not_called()
        self.profile.assert_not_called()
        self.assertEqual(self.post(f"/api/tuning/{key}/cancel").json(), {"id": key})
        saved = self.finished(key)
        self.assertEqual(saved["status"], "cancelled")
        self.assertIsNone(saved["result"])
        self.assertEqual(saved["candidates"][0]["screen"]["decode"], 8)
        self.assertEqual(self.post("/api/jobs", self.job).status_code, 202)
        self.restart()
        self.assertEqual(self.detail(key), saved)

    def test_active_queue_and_profiler_block_tuning(self):
        for state in ("queued", "running", "cancelling"):
            with self.subTest(state=state):
                self.queue.list.return_value = [dict(status=state)]
                self.assertEqual(self.post("/api/tuning", self.request).status_code, 409)
        self.queue.list.return_value = []
        entered, release = Event(), Event()

        def fake_probe(*args, **kwargs):
            entered.set()
            release.wait(10)
            return {"id": "P-test"}

        self.profile.side_effect = fake_probe
        try:
            self.assertEqual(self.post("/api/profiler/run", {"mode": "quick"}).status_code, 202)
            self.assertTrue(entered.wait(5))
            self.assertTrue(self.client.get("/api/state").json()["profiling"])
            self.assertEqual(self.post("/api/tuning", self.request).status_code, 409)
        finally:
            release.set()
        self.capabilities.assert_not_called()
        self.measure.assert_not_called()

    def test_rejects_bad_input_and_unsupported_axes_before_scheduling(self):
        self.assertEqual(self.client.post("/api/tuning", json=self.request).status_code, 403)
        self.assertEqual(self.client.get("/api/tuning/unknown").status_code, 404)
        self.assertEqual(self.post("/api/tuning/T-123/cancel").status_code, 409)
        for changes in (dict(threads=[True]), dict(caches=["unknown"]), dict(objective="max"),
                        dict(budget=129), dict(repeats=1), dict(max_rss_mib=0), dict(bench="other")):
            with self.subTest(changes=changes):
                self.assertEqual(self.post("/api/tuning", self.request | changes).status_code, 422)
        bad = self.root / "broken.gguf"
        bad.write_bytes(b"GGUF" + bytes(4) + (1).to_bytes(8, "little"))
        for changes in (dict(models=[str(bad)]), dict(models=[str(self.root / "missing.gguf")]),
                        dict(threads=[0]), dict(caches=["q8_0"]), dict(gpu_layers=[1]),
                        dict(batches=[128, 128]), dict(budget=1)):
            with self.subTest(changes=changes):
                self.assertEqual(self.post("/api/tuning", self.request | changes).status_code, 400)
        self.measure.assert_not_called()
        self.assertEqual(self.client.get("/api/tuning").json(), [])

    def test_recovered_running_record_is_not_ranked_or_resumed(self):
        key = self.start()
        record = self.finished(key)
        self.clients.close()
        folder = self.root / "results" / "tuning" / key
        record.update(status="running", ended=None)
        (folder / "search.json").write_text(json.dumps(record), encoding="utf8")
        self.restart()
        recovered = self.detail(key)
        self.assertEqual(recovered["status"], "interrupted")
        self.assertIsNone(recovered["result"])
        self.assertEqual(recovered["candidates"], record["candidates"])
        self.assertIsNone(self.client.get("/api/state").json()["tuning"])
        self.assertEqual(self.measure.call_count, 6)

    def test_measurement_exception_releases_scheduler_and_preserves_failure(self):
        self.measure.side_effect = OSError("test measurement failed")
        key = self.start()
        detail = self.finished(key)
        self.assertEqual(detail["status"], "failed")
        self.assertIn("test measurement failed", detail["error"])
        self.assertIsNone(detail["result"])
        self.assertIsNone(self.client.get("/api/state").json()["tuning"])
        self.measure.side_effect = self.sample
        self.assertEqual(self.finished(self.start())["status"], "completed")
        self.assertEqual(self.detail(key), detail)

    def test_bad_history_record_does_not_hide_completed_search(self):
        key = self.start()
        self.finished(key)
        bad = self.root / "results" / "tuning" / "T-123"
        bad.mkdir()
        invalid = dict(id=bad.name, schema=1, status="completed")
        (bad / "search.json").write_text(json.dumps(invalid), encoding="utf8")
        self.assertEqual([row["id"] for row in self.client.get("/api/tuning").json()], [key])
        self.assertEqual(self.client.get("/api/tuning/T-123").status_code, 404)
