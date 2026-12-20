"""Fit API, persistence, scheduler exclusions and CLI replay, with tiny local files."""

import hashlib
import io
import json
import struct
import tempfile
import time
import unittest
from contextlib import ExitStack, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from unittest.mock import patch

from backend.cli import main
from backend.fit import compare_fit_reports
from backend.server import create_app

WEB_TESTS = find_spec("httpx") or find_spec("httpx2")
if WEB_TESTS:
    from fastapi.testclient import TestClient


@unittest.skipUnless(WEB_TESTS, "API tests require httpx or httpx2")
class FitTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.bench = self.root / "llama-bench.exe"
        self.bench.touch()
        self.caps = dict(bench_path=str(self.bench), gpu_devices=[], supported_flags={})
        memory = stack.enter_context(patch("backend.fit_catalog.psutil.virtual_memory")).return_value
        memory.total, memory.available = 8 * 2**30, 4 * 2**30
        for module in ("server", "fit", "cli"):
            stack.enter_context(patch(f"backend.{module}.inspect_bench_capabilities", return_value=self.caps))
        for module in ("server", "cli"):
            stack.enter_context(patch(f"backend.{module}.snapshot", return_value={"cpu": "Test"}))
        self.measure = stack.enter_context(patch("backend.fit.measure_model", side_effect=self.sample))
        self.clients = stack.enter_context(ExitStack())
        self.restart()
        self.good = self.root / "models" / "测试 模型.gguf"
        self.bad = self.good.with_name("broken.gguf")
        self.bad.write_bytes(b"GGUF")
        name = b"blk.0.test"
        header = (struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name))
                  + name + struct.pack("<IQQIQ", 2, 4, 4, 0, 0))
        self.good.write_bytes(header + bytes(-len(header) % 32 + 64))
        self.config = dict(models=[str(self.good)], prompt=91, generation=3, repeats=3, min_decode=21)

    def restart(self):
        self.clients.close()
        self.client = self.clients.enter_context(TestClient(
            create_app(self.root, self.bench), base_url="http://127.0.0.1"))

    @staticmethod
    def sample(folder, bench, model, config, flags, cancel, progress):
        progress("独立测速", 2)
        return dict(status="completed", stage="已完成", verified=True, actual_device="cpu",
                    samples=[dict(prefill=i * 2, decode=i) for i in (25, 5, 20)])

    def post(self, path, data=None):
        return self.client.post(path, json=data, headers={"x-inferlab": "1"})

    def start(self, **changes):
        response = self.post("/api/fit", self.config | changes)
        self.assertEqual(response.status_code, 202, response.text)
        return "/api/fit/" + response.json()["id"]

    def finish(self, path):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, response.text)
            report = response.json()
            if report["status"] != "running":
                return report
            time.sleep(0.01)
        self.fail("Fit batch timed out")

    def test_preview_bad_first_then_good_history_export_and_replication(self):
        preview = self.post("/api/fit/preview", {"prompt": 91}).json()
        self.assertEqual(len(preview["candidates"]), 2)
        self.measure.assert_not_called()
        path = self.start(models=[str(self.bad), str(self.good)])
        result = self.finish(path)
        first, second = result["rows"]
        self.assertEqual(first["status"], "failed")
        self.assertEqual(first["stage"], "检查模型")
        self.assertIsNone(first["decode"])
        self.assertTrue(first["error"])
        self.assertEqual(second["status"], "completed")
        self.assertEqual(second["sha256"], hashlib.sha256(self.good.read_bytes()).hexdigest())
        self.assertEqual(second["decode"], {"median": 20, "min": 5, "max": 25})
        self.assertEqual(second["prefill"]["median"], 40)
        self.assertFalse(second["meets_target"])
        self.assertEqual(second["done"], 3)
        self.assertEqual(self.measure.call_args.args[3]["prompt"], 91)
        self.restart()
        self.assertEqual(self.client.get("/api/fit").json()[0]["id"], result["id"])
        exported = self.client.get(path + "/report.json")
        self.assertIn("attachment", exported.headers["content-disposition"])
        self.assertEqual(exported.json(), result)
        self.assertEqual(self.client.get("/api/fit/no-such-id").status_code, 404)
        followup = self.finish(self.start(min_decode=None))
        self.assertIsNone(followup["rows"][0]["meets_target"])
        self.assertEqual(len(self.client.get("/api/fit").json()), 2)

    def test_resource_skip_missing_backend_and_unavailable_device(self):
        with patch("backend.fit_catalog.inspect_gguf", return_value={
            "name": "huge", "weight_bytes": 10**14, "head_dim": 64, "head_count_kv": 2, "n_layers": 24
        }):
            row = self.finish(self.start())["rows"][0]
            self.assertEqual(row["status"], "skipped")
            self.assertIn("内存", row["error"])
            self.assertIsNone(row["meets_target"])
        self.assertIn("Vulkan0", self.finish(self.start(device="Vulkan0"))["rows"][0]["error"])
        self.caps["bench_path"] = None
        row = self.finish(self.start())["rows"][0]
        self.assertEqual(row["status"], "failed")
        self.assertIn("llama-bench", row["error"])
        self.measure.assert_not_called()

    def test_cancel_stops_pending_and_excludes_other_benchmarks(self):
        entered = Event()

        def wait_for_cancel(folder, bench, model, config, flags, cancel, progress):
            progress("独立测速", 1)
            entered.set()
            cancel.wait(5)
            return dict(status="cancelled", error="已取消", samples=[dict(decode=12, prefill=8)])

        self.measure.side_effect = wait_for_cancel
        path = self.start(models=[str(self.good), str(self.bad)])
        self.assertTrue(entered.wait(3))
        self.assertEqual(self.client.get("/api/state").json()["fitting"], path.split("/")[-1])
        self.assertEqual(self.client.get(path).json()["rows"][0]["done"], 1)
        self.assertEqual(self.post("/api/fit", self.config).status_code, 409)
        self.assertEqual(self.post("/api/profiler/run", {}).status_code, 409)
        job = dict(model=str(self.good), threads=[1], repeats=1)
        self.assertEqual(self.post("/api/jobs", job).status_code, 409)
        tune = dict(models=[str(self.good)], threads=[1], gpu_layers=[0], batches=[512], caches=["f16"])
        self.assertEqual(self.post("/api/tuning", tune).status_code, 409)
        self.assertEqual(self.post(path + "/cancel").status_code, 200)
        record = self.finish(path)
        self.assertEqual(record["status"], "cancelled")
        for row in record["rows"]:
            self.assertEqual(row["status"], "cancelled")
            self.assertIsNone(row["decode"])
        self.measure.assert_called_once()
        self.assertEqual(self.post(path + "/cancel").status_code, 409)
        with patch("backend.server.Queue.list", return_value=[dict(status="running")]):
            self.assertEqual(self.post("/api/fit", self.config).status_code, 409)

    def test_transport_and_limits(self):
        self.assertEqual(self.client.post("/api/fit", json=self.config).status_code, 403)
        for changes in (dict(prompt=False), dict(generation=0), dict(timeout=0), dict(threads=0),
                        dict(repeats=21), dict(batch=0), dict(ubatch=1024), dict(kv_cache="q2_k"),
                        dict(models=[]), dict(min_decode=-1),
                        dict(device="Vulkan0,Vulkan1"), dict(models=["//host/share/file.gguf"]),
                        dict(models=[str(self.good)] * 2), dict(bench="other")):
            with self.subTest(changes=changes):
                self.assertEqual(self.post("/api/fit", self.config | changes).status_code, 422)
        self.measure.assert_not_called()

    def test_cli_replays_web_report_by_file_or_id_and_supports_path_override(self):
        web = self.finish(self.start(min_decode=20))
        self.assertTrue(web["rows"][0]["meets_target"])
        output = self.root / "results"
        report = output / "fit" / web["id"] / "report.json"
        args = ["--output", str(output), "--bench", str(self.bench), "--json"]
        for command in (["fit", "--config", str(report)], ["replay", web["id"]]):
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(args + command), 0)
            result = json.loads(out.getvalue())
            self.assertNotEqual(result["id"], web["id"])
            self.assertEqual(result["config"], web["config"])
            self.assertEqual(result["rows"], web["rows"])
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(args + ["fit", "--preview", "--config", str(report),
                                          "--models", str(self.bad)]), 0)
        self.assertEqual(json.loads(out.getvalue())["candidates"][0]["path"], str(self.bad))


class FitCompareTests(unittest.TestCase):
    def _report(self, rid, os_name, machine, decode, prefill=150.0, extra=False):
        rows = [{
            "name": "Model A", "quant": "Q4_K_M", "sha256": "abc123", "status": "completed",
            "actual_device": "Vulkan0" if os_name == "Windows" else "CUDA0",
            "verified": True, "done": 3, "peak_mib": 600.0, "vram_peak_mib": 500.0,
            "prefill": {"min": prefill - 1, "median": prefill, "max": prefill + 1},
            "decode": {"min": decode - 1, "median": decode, "max": decode + 1},
        }]
        if extra:
            rows.append({
                "name": "Model B", "quant": "Q5_K_M", "sha256": "def456", "status": "completed",
                "actual_device": "CUDA0", "verified": True, "done": 3,
                "prefill": {"min": 90.0, "median": 100.0, "max": 110.0},
                "decode": {"min": 40.0, "median": 50.0, "max": 60.0},
            })
        device = "Vulkan0" if os_name == "Windows" else "CUDA0"
        return {
            "id": rid, "os": os_name, "machine_id": machine,
            "config": {"prompt": 512, "generation": 128, "threads": 8, "repeats": 3, "device": device},
            "rows": rows,
        }

    def test_compare_fit_reports_by_sha_and_workload(self):
        base = self._report("F-1", "Windows 11", "laptop", 60.0)
        target = self._report("F-2", "Linux", "server", 75.0, prefill=200.0, extra=True)
        diff = compare_fit_reports(base, target)
        self.assertTrue(diff["workload_match"])
        row = diff["rows"][0]
        self.assertEqual(row["sha256"], "abc123")
        self.assertEqual(row["deltas_pct"]["decode"], 25.0)
        self.assertEqual(row["deltas_pct"]["prefill"], 33.33)
        self.assertEqual(row["target"]["device"], "CUDA0")
        self.assertEqual(len(diff["only_target"]), 1)
        self.assertEqual(diff["only_target"][0]["name"], "Model B")

        mismatched = self._report("F-3", "Linux", "server", 75.0)
        mismatched["config"]["generation"] = 64
        self.assertFalse(compare_fit_reports(base, mismatched)["workload_match"])

    def test_cli_diff_fit(self):
        base = self._report("F-20261216-100000-000001", "Windows 11", "laptop", 60.0)
        target = self._report("F-20261216-110000-000002", "Linux", "server", 75.0, prefill=200.0)
        reports = {base["id"]: base, target["id"]: target}
        with patch("backend.cli.FitRunner") as runner_cls:
            runner_cls.return_value.get.side_effect = lambda key: reports.get(key)
            with redirect_stdout(io.StringIO()) as out:
                code = main(["--output", str(Path(tempfile.gettempdir())), "diff", "--kind", "fit",
                             base["id"], target["id"]])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("输入 150.00 -> 200.00 t/s", text)
        self.assertIn("生成 60.00 -> 75.00 t/s (+25.0%)", text)
