"""Tests for server hardware recommendation, resumable mirror downloads, Autopilot, and remote API."""

import hashlib
import io
import json
import struct
import tempfile
import threading
import time
import unittest
from concurrent.futures import CancelledError
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from backend import cli
from backend.autopilot import AutopilotRequest, AutopilotRunner
from backend.downloader import DownloadManager, download_preset
from backend.recommend import DEFAULT_PRESETS_PATH, load_presets, mirror_urls, recommend_plan
from backend.server import find_bench

try:
    from fastapi.testclient import TestClient
    from backend.server import create_app

    WEB_TESTS = True
except ImportError:
    WEB_TESTS = False


def _valid_gguf_bytes(size: int = 4096) -> bytes:
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    return header + b"\x00" * max(0, size - len(header))


class _FakeResponse:
    def __init__(self, data: bytes, status: int = 200, headers: dict | None = None, chunk_delay: float = 0.0):
        self._buf = io.BytesIO(data)
        self.status = status
        self.headers = headers or {"Content-Length": str(len(data))}
        self._delay = chunk_delay

    def read(self, n: int = -1) -> bytes:
        if self._delay:
            time.sleep(self._delay)
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class RecommendationTests(unittest.TestCase):
    def _caps(self, gpu_devices=None, bench_path="/usr/bin/llama-bench"):
        return {
            "bench_path": bench_path,
            "exists": bool(bench_path),
            "gpu_devices": gpu_devices or [],
            "gpu_offload_supported": bool(gpu_devices),
            "supported_flags": {"ngl": True, "batch": True, "json_output": True, "device": True, "combined": True},
        }

    def test_gpu_tiers_select_expected_flagship_models(self):
        cases = [
            # (vram_total, vram_free, ram_avail_gib, device_id, expected_primary_id, expected_tier)
            (5996, 5228, 8, "Vulkan0", "qwen2.5-3b-q4", "gpu_6g"),
            (8192, 7400, 16, "CUDA0", "qwen2.5-7b-q4", "gpu_8g_12g"),
            (16384, 15200, 32, "CUDA0", "qwen2.5-14b-q4", "gpu_16g"),
            (24576, 23200, 64, "CUDA0", "qwen2.5-32b-q4", "gpu_24g"),
            (81920, 79000, 256, "CUDA0", "qwen2.5-72b-q4", "gpu_80g_plus"),
        ]
        for v_tot, v_free, ram_g, dev_id, expected_id, expected_tier in cases:
            with self.subTest(expected_id=expected_id):
                hw = {
                    "cpu": "Server CPU",
                    "physical_cores": 16,
                    "logical_threads": 32,
                    "memory_bytes": ram_g * 2**30,
                    "available_bytes": int(ram_g * 0.85 * 2**30),
                    "gpus": [{"name": "NVIDIA Test GPU", "vram_bytes": v_tot * 2**20}],
                    "os": "Linux-6.8",
                }
                caps = self._caps([f"{dev_id}: NVIDIA Test GPU ({v_tot} MiB, {v_free} MiB free)"])
                with patch("backend.fit_catalog.psutil", None):
                    plan = recommend_plan(hw, caps, [], presets_path=DEFAULT_PRESETS_PATH)
                self.assertEqual(plan["hardware_profile"]["tier_id"], expected_tier)
                self.assertEqual(plan["hardware_profile"]["device"], dev_id)
                self.assertTrue(plan["hardware_profile"]["backend_ready"])
                self.assertEqual(plan["primary"]["id"], expected_id)
                self.assertEqual(plan["recommended_workload"]["gpu_layers"], 999)

    def test_cpu_servers_and_discrete_gpu_without_gpu_backend(self):
        # Pure 32 GiB CPU server -> recommends 7B Q4_K_M on CPU
        hw_cpu = {
            "cpu": "AMD EPYC 7763",
            "physical_cores": 16,
            "logical_threads": 32,
            "memory_bytes": 32 * 2**30,
            "available_bytes": 28 * 2**30,
            "gpus": [],
            "os": "Linux",
        }
        with patch("backend.fit_catalog.psutil", None):
            plan = recommend_plan(hw_cpu, self._caps([]), [], presets_path=DEFAULT_PRESETS_PATH)
        self.assertEqual(plan["hardware_profile"]["mode"], "cpu")
        self.assertEqual(plan["primary"]["id"], "qwen2.5-7b-q4")
        self.assertEqual(plan["recommended_workload"]["gpu_layers"], 0)
        self.assertEqual(plan["recommended_workload"]["threads"], 16)

        # Server has RTX 4090 via nvidia-smi, but llama-bench is CPU-only -> flags backend_ready=False
        hw_gpu = dict(hw_cpu, gpus=[{"name": "NVIDIA GeForce RTX 4090", "vram_bytes": 24 * 2**30}])
        with patch("backend.fit_catalog.psutil", None), patch("backend.recommend.query_nvidia_vram", return_value=[]):
            plan_gpu = recommend_plan(hw_gpu, self._caps([]), [], presets_path=DEFAULT_PRESETS_PATH)
        self.assertEqual(plan_gpu["hardware_profile"]["mode"], "gpu")
        self.assertFalse(plan_gpu["hardware_profile"]["backend_ready"])
        self.assertIn("RTX 4090", plan_gpu["hardware_profile"]["backend_action"])

    def test_local_model_reuse_and_mirror_ordering(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
            f.write_bytes(_valid_gguf_bytes())
            hw = {
                "cpu": "Small CPU",
                "physical_cores": 4,
                "logical_threads": 8,
                "memory_bytes": 8 * 2**30,
                "available_bytes": 4 * 2**30,
                "gpus": [],
                "os": "Linux",
            }
            with patch("backend.fit_catalog.psutil", None):
                plan = recommend_plan(hw, self._caps([]), [f], presets_path=DEFAULT_PRESETS_PATH)
            smoke = plan["smoke"]
            self.assertTrue(smoke["downloaded"])
            self.assertEqual(Path(smoke["local_path"]), f)

        preset = load_presets(DEFAULT_PRESETS_PATH)[0]
        self.assertEqual(mirror_urls(preset, "huggingface")[0][0], "huggingface")
        self.assertEqual(mirror_urls(preset, "hf-mirror")[0][0], "hf-mirror")
        self.assertEqual(mirror_urls(preset, "modelscope")[0][0], "modelscope")
        self.assertTrue(mirror_urls(preset, "https://mirror.local/hf")[0][1].startswith("https://mirror.local/hf/"))

    def test_device_validation_prompt_bounds_and_vram_edges(self):
        hw = {
            "cpu": "Server CPU",
            "physical_cores": 16,
            "logical_threads": 32,
            "memory_bytes": 64 * 2**30,
            "available_bytes": 60 * 2**30,
            "gpus": [{"name": "NVIDIA Test GPU", "vram_bytes": 24 * 2**30}],
            "os": "Linux",
        }
        caps = self._caps(["CUDA0: NVIDIA Test GPU (24576 MiB, 23200 MiB free)"])
        with patch("backend.fit_catalog.psutil", None):
            with self.assertRaises(ValueError):
                recommend_plan(hw, caps, [], presets_path=DEFAULT_PRESETS_PATH, device="Vulkan9")
            with self.assertRaises(ValueError):
                recommend_plan(hw, caps, [], presets_path=DEFAULT_PRESETS_PATH, prompt=0)
            with self.assertRaises(ValueError):
                recommend_plan(hw, caps, [], presets_path=DEFAULT_PRESETS_PATH, generation=999999)

            # A fully occupied GPU must not be recommended as a GPU target.
            busy = self._caps(["CUDA0: NVIDIA Test GPU (24576 MiB, 0 MiB free)"])
            plan_busy = recommend_plan(hw, busy, [], presets_path=DEFAULT_PRESETS_PATH)
            self.assertEqual(plan_busy["hardware_profile"]["mode"], "cpu")
            self.assertIn("不足 2048", plan_busy["hardware_profile"]["backend_action"])

            # 48 GiB card: 72B would use ~99% of free VRAM, so prefer the comfortable 32B primary.
            hw48 = dict(hw, gpus=[{"name": "NVIDIA Test GPU", "vram_bytes": 48 * 2**30}])
            caps48 = self._caps(["CUDA0: NVIDIA Test GPU (49152 MiB, 47000 MiB free)"])
            plan48 = recommend_plan(hw48, caps48, [], presets_path=DEFAULT_PRESETS_PATH)
            self.assertEqual(plan48["hardware_profile"]["tier_id"], "gpu_40g_48g")
            self.assertEqual(plan48["primary"]["id"], "qwen2.5-32b-q4")

            # Unknown VRAM is planned conservatively (4 GiB), not as unlimited.
            hw_novram = dict(hw, gpus=[])
            caps_unknown = self._caps(["CUDA0: NVIDIA Test GPU"])
            plan_unknown = recommend_plan(hw_novram, caps_unknown, [], presets_path=DEFAULT_PRESETS_PATH, device="CUDA0")
            self.assertTrue(plan_unknown["hardware_profile"]["vram_estimated"])
            self.assertEqual(plan_unknown["primary"]["id"], "qwen2.5-3b-q4")

            # CPU tiers use total RAM, not transient available RAM.
            hw96_busy = dict(hw, gpus=[], memory_bytes=96 * 2**30, available_bytes=88 * 2**30)
            plan96 = recommend_plan(hw96_busy, self._caps([]), [], presets_path=DEFAULT_PRESETS_PATH)
            self.assertEqual(plan96["hardware_profile"]["tier_id"], "cpu_high_mem")
            self.assertEqual(plan96["primary"]["id"], "qwen2.5-14b-q4")


class DownloaderTests(unittest.TestCase):
    def setUp(self):
        self.payload = _valid_gguf_bytes(8192)
        base = load_presets(DEFAULT_PRESETS_PATH)[0]
        self.preset = dict(
            base, size_mib=0.01, size_bytes=len(self.payload),
            sha256=hashlib.sha256(self.payload).hexdigest(),
        )

    def test_hash_and_size_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td)
            # Valid GGUF header and size, but wrong content hash: never promoted.
            bad = _valid_gguf_bytes(8192)[:-1] + b"\x01"
            wrong_hash = dict(self.preset, sha256=hashlib.sha256(self.payload).hexdigest())
            with self.assertRaises(RuntimeError) as ctx:
                download_preset(wrong_hash, models_dir, mirror="hf-mirror",
                                opener=lambda req, timeout=30: _FakeResponse(bad))
            self.assertIn("SHA-256", str(ctx.exception))
            self.assertFalse((models_dir / self.preset["filename"]).exists())
            self.assertFalse((models_dir / (self.preset["filename"] + ".part")).exists())

            # Truncated response without Content-Length: preset size catches it.
            with self.assertRaises(RuntimeError):
                download_preset(self.preset, models_dir, mirror="hf-mirror",
                                opener=lambda req, timeout=30: _FakeResponse(self.payload[:4096], headers={"X-Note": "chunked"}))
            self.assertFalse((models_dir / self.preset["filename"]).exists())

            # Stale/corrupt local .gguf is replaced by a good download.
            dest = models_dir / self.preset["filename"]
            dest.write_bytes(b"<html>not a model</html>")
            res = download_preset(self.preset, models_dir, mirror="hf-mirror",
                                  opener=lambda req, timeout=30: _FakeResponse(self.payload))
            self.assertFalse(res["cached"])
            self.assertEqual(dest.read_bytes(), self.payload)

    def test_resume_range_must_match_local_part(self):
        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td)
            part = models_dir / (self.preset["filename"] + ".part")
            part.write_bytes(self.payload[:3000])
            calls = []

            def fake(req, timeout=30):
                calls.append(req.get_header("Range"))
                rest = self.payload[3000:]
                return _FakeResponse(
                    rest, status=206,
                    headers={"Content-Length": str(len(rest)),
                             "Content-Range": f"bytes 1000-{len(self.payload) - 1}/{len(self.payload)}"},
                )

            with self.assertRaises(RuntimeError):
                download_preset(self.preset, models_dir, mirror="hf-mirror", opener=fake)
            # First attempt was rejected before writing, part removed; second mirror starts from zero.
            self.assertIn("bytes=3000-", calls[0])
            self.assertFalse((models_dir / self.preset["filename"]).exists())

    def test_parallel_download_of_same_preset_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td)
            started = threading.Event()
            release = threading.Event()

            def slow_open(req, timeout=30):
                started.set()
                release.wait(5)
                return _FakeResponse(self.payload)

            outcome = {}

            def first():
                try:
                    outcome["res"] = download_preset(self.preset, models_dir, mirror="hf-mirror", opener=slow_open)
                except Exception as exc:  # pragma: no cover - surfaced by assertion below
                    outcome["err"] = exc

            worker = threading.Thread(target=first)
            worker.start()
            self.assertTrue(started.wait(5))
            with self.assertRaises(RuntimeError) as ctx:
                download_preset(self.preset, models_dir, mirror="hf-mirror", opener=slow_open)
            self.assertIn("正在被其他任务下载", str(ctx.exception))
            release.set()
            worker.join(10)
            self.assertNotIn("err", outcome)
            self.assertEqual(outcome["res"]["status"], "completed")

    def test_mirror_failover_and_local_cache_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td)
            calls = []

            def fake_open(req, timeout=30.0):
                calls.append(req.full_url)
                if "hf-mirror.com" in req.full_url:
                    raise URLError("mirror down")
                return _FakeResponse(self.payload)

            res = download_preset(self.preset, models_dir, mirror="auto", opener=fake_open)
            self.assertEqual(res["status"], "completed")
            self.assertFalse(res["cached"])
            self.assertEqual(res["mirror"], "huggingface")
            self.assertEqual(len(calls), 2)
            self.assertTrue(Path(res["path"]).is_file())

            # Second call reuses valid local GGUF without network calls
            res2 = download_preset(self.preset, models_dir, mirror="auto", opener=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not fetch")))
            self.assertTrue(res2["cached"])

    def test_range_resume_and_corrupt_gguf_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            models_dir = Path(td)
            part = models_dir / (self.preset["filename"] + ".part")
            part.write_bytes(self.payload[:3000])
            seen_ranges = []

            def fake_resume(req, timeout=30.0):
                rng = req.get_header("Range")
                seen_ranges.append(rng)
                self.assertEqual(rng, "bytes=3000-")
                rest = self.payload[3000:]
                return _FakeResponse(
                    rest,
                    status=206,
                    headers={
                        "Content-Length": str(len(rest)),
                        "Content-Range": f"bytes 3000-{len(self.payload) - 1}/{len(self.payload)}",
                    },
                )

            res = download_preset(self.preset, models_dir, mirror="hf-mirror", opener=fake_resume)
            self.assertEqual(len(seen_ranges), 1)
            self.assertEqual(Path(res["path"]).read_bytes(), self.payload)

            # Corrupt HTML response disguised as GGUF must be rejected and never promoted to .gguf
            part2 = models_dir / "bad.gguf"
            bad_preset = dict(self.preset, id="bad", filename="bad.gguf", size_mib=1)
            with self.assertRaises(RuntimeError):
                download_preset(
                    bad_preset,
                    models_dir,
                    mirror="hf-mirror",
                    opener=lambda req, timeout=30: _FakeResponse(b"<html>502 Bad Gateway</html>"),
                )
            self.assertFalse(part2.exists())

    def test_download_cancellation(self):
        with tempfile.TemporaryDirectory() as td:
            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(CancelledError):
                download_preset(self.preset, Path(td), cancel=cancel, opener=lambda *a, **k: _FakeResponse(self.payload))


class AutopilotAndServerTests(unittest.TestCase):
    def test_find_bench_prefers_gpu_over_cpu(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cpu_dir = root / ".tools" / "b12977"
            cuda_dir = root / ".tools" / "b12977-cuda"
            cpu_dir.mkdir(parents=True)
            cuda_dir.mkdir(parents=True)
            name = "llama-bench.exe" if Path("C:\\").exists() else "llama-bench"
            (cpu_dir / name).touch()
            (cuda_dir / name).touch()
            (cuda_dir / "ggml-cuda.dll").touch()
            with patch.dict("os.environ", {}, clear=False):
                picked = find_bench(root)
            self.assertEqual(picked.parent.name, "b12977-cuda")

    def test_autopilot_runner_downloads_verifies_and_publishes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "results"
            models_dir = root / "models"
            models_dir.mkdir()
            bench = root / "llama-bench.exe"
            bench.touch()

            def fake_download(preset, mdir, **kwargs):
                dest = mdir / preset["filename"]
                dest.write_bytes(_valid_gguf_bytes())
                return {
                    "preset_id": preset["id"],
                    "filename": preset["filename"],
                    "path": str(dest),
                    "status": "completed",
                    "cached": False,
                    "mirror": "hf-mirror",
                    "bytes_done": dest.stat().st_size,
                    "bytes_total": dest.stat().st_size,
                    "pct": 100.0,
                    "speed_mbps": 50.0,
                    "eta_s": 0.0,
                    "error": None,
                }

            class FakeFit:
                def __init__(self):
                    self.active = None
                    self._reports = {}

                def start(self, req, hw):
                    fid = "F-20261216-120000-000001"
                    self._reports[fid] = {
                        "id": fid,
                        "status": "completed",
                        "os": "Linux",
                        "config": req.model_dump(),
                        "resources": {"cpu": hw["cpu"], "gpus": ["NVIDIA RTX 4090"], "total_mib": 65536, "logical_threads": 16, "devices": [{"id": "CUDA0", "name": "NVIDIA RTX 4090", "total_mib": 24576}]},
                        "rows": [
                            {
                                "name": "Qwen2.5-0.5B-Instruct",
                                "path": req.models[0],
                                "quant": "Q4_K_M",
                                "status": "completed",
                                "stage": "已完成",
                                "done": 3,
                                "verified": True,
                                "actual_device": "CUDA0",
                                "peak_mib": 780.0,
                                "vram_peak_mib": 720.0,
                                "estimate": {"weights_mib": 463},
                                "prefill": {"median": 25000.0},
                                "decode": {"median": 490.0},
                                "backend": {"backends": "CUDA", "n_gpu_layers": 999, "offloaded_layers": 25, "n_threads": 8, "n_batch": 512, "build_number": 12977},
                            }
                        ],
                    }
                    return fid

                def get(self, fid):
                    return self._reports.get(fid)

                def cancel(self, fid):
                    return False

                def close(self):
                    pass

            hw = {
                "cpu": "EPYC",
                "physical_cores": 16,
                "logical_threads": 32,
                "memory_bytes": 64 * 2**30,
                "available_bytes": 50 * 2**30,
                "gpus": [{"name": "NVIDIA RTX 4090", "vram_bytes": 24 * 2**30}],
                "os": "Linux",
            }
            fake_caps = {
                "bench_path": str(bench),
                "exists": True,
                "gpu_devices": ["CUDA0: NVIDIA RTX 4090 (24576 MiB, 23000 MiB free)"],
                "gpu_offload_supported": True,
                "supported_flags": {"ngl": True, "batch": True, "json_output": True, "device": True, "combined": True},
            }
            with patch("backend.autopilot.inspect_bench_capabilities", return_value=fake_caps), \
                 patch("backend.fit_catalog.psutil", None):
                runner = AutopilotRunner(
                    root, out, models_dir, bench,
                    fit_runner=FakeFit(),
                    presets_path=DEFAULT_PRESETS_PATH,
                    downloader=fake_download,
                )
                try:
                    key = runner.start(
                        AutopilotRequest(preset_ids=["qwen2.5-0.5b-q4"], batch=1024, ubatch=256, kv_cache="q8_0", publish=True),
                        hw, [],
                    )
                    deadline = time.monotonic() + 10
                    while runner.active and time.monotonic() < deadline:
                        time.sleep(0.05)
                    rec = runner.get(key)
                finally:
                    runner.close()

            self.assertEqual(rec["status"], "completed")
            self.assertEqual(rec["workload"]["batch"], 1024)
            self.assertEqual(rec["workload"]["ubatch"], 256)
            self.assertEqual(rec["workload"]["kv_cache"], "q8_0")
            self.assertEqual(rec["fit_id"], "F-20261216-120000-000001")
            self.assertEqual(len(rec["published_ids"]), 1)
            self.assertEqual(rec["results"][0]["decode_tps"], 490.0)

    def test_cli_recommend_and_autopilot_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(cli.main(["--output", td, "--json", "recommend", "--device", "cpu"]), 0)
            self.assertEqual(cli.main(["--output", td, "--json", "autopilot", "--device", "cpu", "--dry-run"]), 0)


@unittest.skipUnless(WEB_TESTS, "API tests require FastAPI and httpx")
class ServerAutopilotApiTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        (self.root / "benchmarks").mkdir()
        (self.root / "benchmarks" / "model_presets.json").write_text(
            DEFAULT_PRESETS_PATH.read_text(encoding="utf-8"), encoding="utf-8"
        )
        bench = self.root / "llama-bench.exe"
        bench.touch()
        self.bench = bench
        stack.enter_context(patch("backend.fit_catalog.psutil", None))
        stack.enter_context(patch("backend.server.snapshot", return_value={
            "cpu": "Test Server CPU",
            "physical_cores": 8,
            "logical_threads": 16,
            "memory_bytes": 32 * 2**30,
            "available_bytes": 24 * 2**30,
            "gpus": [],
            "os": "Linux-6.8",
        }))
        self.app = create_app(root=self.root, bench=bench, output=self.root / "results", models=self.root / "models")
        self.client = stack.enter_context(TestClient(self.app, base_url="http://127.0.0.1:8765"))
        self.headers = {"X-InferLab": "1"}

    def test_recommend_and_remote_binding_mode(self):
        r = self.client.get("/api/server/recommend?device=cpu")
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        self.assertEqual(data["hardware_profile"]["mode"], "cpu")
        self.assertGreaterEqual(len(data["candidates"]), 10)
        self.assertIsNotNone(data["primary"])

        # Default app rejects non-loopback Host
        self.assertEqual(self.client.get("/api/server/recommend", headers={"host": "10.0.0.5:8765"}).status_code, 403)
        self.assertEqual(self.client.get("/api/server/recommend?device=Vulkan9").status_code, 400)
        self.assertEqual(self.client.get("/api/server/recommend?prompt=0").status_code, 400)

        # allow_remote=True accepts matching LAN Host while still enforcing X-InferLab on POST
        remote_app = create_app(
            root=self.root, bench=self.bench, output=self.root / "results",
            models=self.root / "models", allow_remote=True, allowed_hosts=["bench.example"],
        )
        with TestClient(remote_app, base_url="http://10.0.0.5:8765") as rc:
            self.assertEqual(rc.get("/api/server/recommend", headers={"host": "10.0.0.5:8765"}).status_code, 200)
            # DNS-rebinding style hostname is rejected unless explicitly allowlisted.
            self.assertEqual(
                rc.get("/api/server/recommend",
                       headers={"host": "evil.example:8765", "origin": "http://evil.example:8765"}).status_code,
                403,
            )
            self.assertEqual(
                rc.get("/api/server/recommend",
                       headers={"host": "bench.example:8765", "origin": "http://bench.example:8765"}).status_code,
                200,
            )
            self.assertEqual(
                rc.get("/api/server/recommend",
                       headers={"host": "bench.example:8765", "origin": "http://evil.example:8765"}).status_code,
                403,
            )
            self.assertEqual(
                rc.post("/api/server/download", json={"preset_id": "qwen2.5-0.5b-q4"}, headers={"host": "10.0.0.5:8765"}).status_code,
                403,
            )


if __name__ == "__main__":
    unittest.main()
