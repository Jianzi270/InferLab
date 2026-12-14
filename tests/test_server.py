import json
import tempfile
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

WEB_TESTS = (find_spec("fastapi") and find_spec("uvicorn")
             and (find_spec("httpx") or find_spec("httpx2")))
if WEB_TESTS:
    from fastapi.testclient import TestClient

    from backend.server import create_app


@unittest.skipUnless(WEB_TESTS, "API tests require FastAPI, uvicorn and httpx")
class ServerTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.bench = self.root / "llama-bench.exe"
        self.bench.touch()
        queue = stack.enter_context(patch("backend.server.Queue", autospec=True))
        self.queue = queue.return_value
        self.queue.list.return_value = []
        app = create_app(self.root, self.bench)
        self.client = stack.enter_context(TestClient(app, base_url="http://127.0.0.1"))
        self.model = self.root / "models" / "本地 模型.gguf"
        self.model.write_bytes(b"GGUF" + bytes(4) + (1).to_bytes(8, "little"))
        self.config = dict(model=str(self.model), threads=[1], repeats=2)

    def post(self, path, data=None):
        return self.client.post(path, json=data, headers={"x-inferlab": "1"})

    def test_local_request_headers(self):
        for headers in ({"host": "example.invalid"}, {"origin": "https://example.invalid"},
                        {"sec-fetch-site": "cross-site"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.client.get("/api/state", headers=headers).status_code, 403)
        self.assertEqual(self.client.post("/api/jobs", json=self.config).status_code, 403)
        self.queue.submit.assert_not_called()
        self.queue.list.assert_not_called()
        response = self.client.get("/api/state", headers={"origin": "http://127.0.0.1"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.headers["x-frame-options"], "DENY")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")

    def test_state_and_registered_models(self):
        (self.model.parent / "broken.gguf").write_bytes(b"bad")
        self.queue.list.return_value = [{"id": "job1", "status": "running"}]
        state = self.client.get("/api/state").json()
        self.assertEqual(state["history"], [])
        self.assertEqual(state["jobs"], self.queue.list.return_value)
        self.assertEqual(state["models"], [{"path": str(self.model), "bytes": 16}])
        self.assertEqual(state["bench"], str(self.bench))
        external = self.root / "external.gguf"
        external.write_bytes(self.model.read_bytes())
        for _ in range(2):
            added = self.post("/api/models", {"model": f'"{external}"'})
            self.assertEqual(added.json()["path"], str(external))
        self.assertCountEqual([m["path"] for m in self.client.get("/api/state").json()["models"]],
                              [str(external), str(self.model)])
        external.unlink()
        self.assertEqual(self.client.get("/api/state").json()["models"], state["models"])

    def test_hardware_snapshot_cached_until_refresh(self):
        with patch("backend.server.snapshot", side_effect=[dict(cpu="first"), dict(cpu="second")]) as snap:
            for _ in range(2):
                self.assertEqual(self.client.get("/api/hardware").json()["cpu"], "first")
            self.assertEqual(self.client.get("/api/hardware?refresh=true").json()["cpu"], "second")
            self.assertEqual(snap.call_count, 2)

    def test_invalid_model_and_backend_paths(self):
        vocab = self.root / "vocab.gguf"
        vocab.write_bytes(b"GGUF" + bytes(12))
        for raw in (str(vocab), str(self.root), str(self.root / "missing.gguf"), "bad\0file"):
            with self.subTest(raw=raw):
                self.assertEqual(self.post("/api/models", {"model": raw}).status_code, 400)
                self.assertEqual(self.post("/api/jobs", self.config | {"model": raw}).status_code, 400)
        self.bench.unlink()
        self.assertIsNone(self.client.get("/api/state").json()["bench"])
        self.assertEqual(self.post("/api/jobs", self.config).status_code, 400)
        self.queue.submit.assert_not_called()

    def test_invalid_job_settings(self):
        for values in (dict(threads=[]), dict(threads=[True]), dict(threads=["1"]),
                       dict(repeats=0), dict(repeats=51), dict(bench="invalid")):
            with self.subTest(values=values):
                self.assertEqual(self.post("/api/jobs", self.config | values).status_code, 422)
        with patch("backend.server.os.cpu_count", return_value=4):
            for threads in ([0], [2, 2], [5]):
                result = self.post("/api/jobs", self.config | {"threads": threads})
                self.assertEqual(result.status_code, 400)
        self.queue.submit.assert_not_called()

    def test_submit_and_cancel(self):
        self.queue.submit.return_value = "job1"
        self.queue.cancel.side_effect = [True, False]
        started = self.post("/api/jobs", self.config)
        self.assertEqual(started.status_code, 202)
        self.assertEqual(started.json(), {"id": "job1"})
        self.queue.submit.assert_called_once_with(self.model, [1], 2)
        stopped = self.post("/api/jobs/job1/cancel")
        self.assertEqual(stopped.json(), {"id": "job1"})
        self.queue.cancel.assert_called_once_with("job1")
        self.assertEqual(self.post("/api/jobs/job1/cancel").status_code, 409)

    def test_experiment_detail_and_exports(self):
        self.assertEqual(self.client.get("/api/experiments/missing").status_code, 404)
        folder = self.root / "results" / "E001-example"
        folder.mkdir()
        manifest = dict(experiment="E001", schema=1, status="failed", error="bad model",
                        started="2026-12-14T00:00:00+00:00", model=dict(path=str(self.model), bytes=16),
                        threads=[1], repeats=1, runs=[])
        (folder / "experiment.json").write_text(json.dumps(manifest), encoding="utf8")
        (folder / "private.log").write_text("local only", encoding="utf8")
        url = f"/api/experiments/{folder.name}"
        self.assertEqual(self.client.get(url).json()["status"], "failed")
        self.assertEqual(self.client.get(url + "/files/experiment.json").json(), manifest)
        report = self.client.get(url + "/report")
        self.assertEqual(report.status_code, 200)
        self.assertIn("attachment", report.headers["content-disposition"])
        self.assertNotIn(str(self.root), report.text)
        self.assertEqual(self.client.get(url + "/raw/private.log").status_code, 404)
        for name in ("private.log", "summary.csv"):
            self.assertEqual(self.client.get(url + "/files/" + name).status_code, 404)
