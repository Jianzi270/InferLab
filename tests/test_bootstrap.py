"""Unit tests for the Linux server bootstrap planner and archive helpers (no network)."""

import io
import json
import os
import tarfile
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from backend import bootstrap as bs


def _args(**overrides):
    base = dict(
        backend="auto", llama_version=bs.LLAMA_VERSION, offline=False, from_dir=None,
        github_mirror=None, model=None, smoke=False, profile=False, deps_only=False,
        dry_run=False, json=False, quiet=False, output=Path(tempfile.gettempdir()) / "inferlab-bootstrap-test",
    )
    base.update(overrides)
    return Namespace(**base)


def _probe(version="3.12.3", ensurepip=False, pip=False, deps=None):
    return {"version": version, "ensurepip": ensurepip, "pip": pip, "venv": True,
            "deps": deps if deps is not None else {"fastapi": None, "uvicorn": None,
                                                   "psutil": None, "numpy": None, "pydantic": None}}


def _det(**overrides):
    base = {
        "linux": True,
        "hostname": "server",
        "platform": {"arch": "x86_64", "pretty": "Ubuntu 24.04 LTS", "system": "Linux"},
        "pkg_manager": None,
        "is_root": False,
        "sudo_ok": False,
        "can_elevate": False,
        "compiler": "/usr/bin/g++",
        "python": {"base": "/usr/bin/python3", "probe": _probe(), "venv": "/repo/.venv/bin/python",
                   "venv_exists": False, "target_probe": _probe(), "deps_ready": False},
        "bench": {"env": None, "env_ok": False, "tools": None, "which": None},
        "nvidia": None,
        "vulkan_loader": False,
        "gpu_names": [],
        "hw": {"cpu": "Test CPU", "gpus": [], "physical_cores": 4, "logical_threads": 8},
        "models": [],
        "paths": {"root": "/repo"},
        "free_bytes": 10 * 2**30,
        "frontend_built": False,
    }
    base.update(overrides)
    return base


def _write_tar(path: Path, entries: list[tuple]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for entry in entries:
            name, data = entry[0], entry[1]
            if isinstance(data, dict) and "link" in data:
                info = tarfile.TarInfo(name)
                info.type = tarfile.SYMTYPE
                info.linkname = data["link"]
                tar.addfile(info)
            elif isinstance(data, str):
                raw = data.encode("utf-8")
                info = tarfile.TarInfo(name)
                info.size = len(raw)
                info.mode = 0o755 if name.endswith("llama-bench") else 0o644
                tar.addfile(info, io.BytesIO(raw))
            elif data is None:
                info = tarfile.TarInfo(name)
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
            else:
                info = tarfile.TarInfo(name)
                info.type = tarfile.SYMTYPE
                info.linkname = data
                tar.addfile(info)


def _ready_python():
    ready = {"fastapi": "0.168.1", "uvicorn": "0.57.0", "psutil": "7.2.2",
             "numpy": "2.5.5", "pydantic": "2.14.4"}
    return {"base": "/usr/bin/python3", "probe": _probe(deps=ready), "venv": "/repo/.venv/bin/python",
            "venv_exists": False, "target_probe": _probe(deps=ready), "deps_ready": True}


def _wheels(folder: Path, *, pip=True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("fastapi-0.168.1-py3-none-any.whl", "uvicorn-0.57.0-py3-none-any.whl",
                 "psutil-7.2.2-cp36-abi3-manylinux2014_x86_64.whl",
                 "numpy-2.5.5-cp312-cp312-manylinux_2_28_x86_64.whl",
                 "pydantic-2.14.4-py3-none-any.whl",
                 "pydantic_core-2.50.5-cp312-cp312-manylinux_2_17_x86_64.whl",
                 "starlette-1.10.0-py3-none-any.whl", "httpx-0.29.0-py3-none-any.whl"):
        (folder / name).write_bytes(b"")
    if pip:
        (folder / "pip-26.3.1-py3-none-any.whl").write_bytes(b"")
    return folder


class VersionAndParsingTests(unittest.TestCase):
    def test_detect_deps_only_paths(self):
        det = bs.detect(deps_only=True)
        self.assertEqual(det["python"]["venv_dir"], str(bs.ROOT / ".venv"))
        self.assertEqual(det["python"]["venv"], str(bs.ROOT / ".venv" / "bin" / "python"))
        self.assertEqual(det["python"]["venv_exists"], (bs.ROOT / ".venv" / "bin" / "python").is_file())

    def test_version_helpers(self):
        self.assertEqual(bs.version_key("13.5"), (13, 5))
        self.assertEqual(bs.version_key("2.14.4"), (2, 14, 4))
        self.assertIsNone(bs.version_key(None))
        self.assertTrue(bs.at_least("0.168", "0.115"))
        self.assertTrue(bs.at_least("13.0", "12.8"))
        self.assertTrue(bs.at_least("2.0", "2.0.0"))
        self.assertFalse(bs.at_least("0.114.9", "0.115"))
        self.assertFalse(bs.at_least(None, "1.0"))

    def test_os_release_and_arch(self):
        parsed = bs.parse_os_release('# x\nPRETTY_NAME="Ubuntu 24.04 LTS"\nID=ubuntu\nVERSION_ID="24.04"\n')
        self.assertEqual(parsed["PRETTY_NAME"], "Ubuntu 24.04 LTS")
        self.assertEqual(parsed["VERSION_ID"], "24.04")
        self.assertEqual(bs.normalize_arch("AMD64"), "x86_64")
        self.assertEqual(bs.normalize_arch("arm64"), "aarch64")
        self.assertEqual(bs.normalize_arch("riscv64"), "riscv64")

    def test_parse_nvidia_info(self):
        text = "| NVIDIA-SMI 581.42  Driver Version: 581.42  CUDA Version: 13.0 |"
        self.assertEqual(bs.parse_nvidia_info(text), {"driver": "581.42", "cuda": "13.0"})
        text = "| NVIDIA-SMI 570.10  Driver Version: 570.10  CUDA Version: 12.8 |"
        self.assertEqual(bs.parse_nvidia_info(text)["cuda"], "12.8")
        self.assertEqual(bs.parse_nvidia_info(""), {"driver": None, "cuda": None})


class BackendSelectionTests(unittest.TestCase):
    def _nv(self, cuda):
        return {"driver": "581.42", "cuda": cuda, "gpus": [{"name": "NVIDIA RTX", "vram_mib": 24576}]}

    def test_auto_prefers_cuda_by_driver_version(self):
        self.assertEqual(bs.choose_backend("auto", _det(nvidia=self._nv("13.5")))[0], "cuda-13.5")
        self.assertEqual(bs.choose_backend("auto", _det(nvidia=self._nv("13.0")))[0], "cuda-12.8")
        self.assertEqual(bs.choose_backend("auto", _det(nvidia=self._nv("12.8")))[0], "cuda-12.8")

    def test_auto_falls_back_to_vulkan_then_cpu(self):
        old = _det(nvidia=self._nv("12.4"), vulkan_loader=True, gpu_names=["NVIDIA RTX"])
        self.assertEqual(bs.choose_backend("auto", old)[0], "vulkan")
        old_no_vulkan = _det(nvidia=self._nv("12.4"), vulkan_loader=False)
        backend, notes = bs.choose_backend("auto", old_no_vulkan)
        self.assertEqual(backend, "cpu")
        self.assertTrue(any("低于 12.8" in n for n in notes))

    def test_auto_amd_vulkan_and_cpu_only(self):
        amd = _det(vulkan_loader=True, gpu_names=["AMD Radeon"])
        self.assertEqual(bs.choose_backend("auto", amd)[0], "vulkan")
        self.assertEqual(bs.choose_backend("auto", _det())[0], "cpu")

    def test_explicit_backends_and_errors(self):
        nv13 = _det(nvidia=self._nv("13.0"))
        self.assertEqual(bs.choose_backend("cuda", nv13)[0], "cuda-12.8")
        self.assertEqual(bs.choose_backend("cuda-12.8", nv13)[0], "cuda-12.8")
        with self.assertRaises(bs.BootstrapError):
            bs.choose_backend("cuda-13.5", nv13)
        with self.assertRaises(bs.BootstrapError):
            bs.choose_backend("cuda", _det())
        with self.assertRaises(bs.BootstrapError):
            bs.choose_backend("rocm", _det())
        backend, notes = bs.choose_backend("vulkan", _det())
        self.assertEqual(backend, "vulkan")
        self.assertTrue(notes)
        self.assertEqual(bs.choose_backend("cpu", nv13)[0], "cpu")

    def test_asset_url_mirror(self):
        self.assertTrue(bs._asset_url("x.tar.gz", None).startswith("https://github.com/ggml-org/llama.cpp/"))
        self.assertEqual(bs._asset_url("x.tar.gz", "https://mirror.example/"),
                         "https://mirror.example/ggml-org/llama.cpp/releases/download/b12977/x.tar.gz")


class PythonPlanTests(unittest.TestCase):
    def test_skip_when_deps_ready(self):
        ready = {"fastapi": "0.168.1", "uvicorn": "0.57.0", "psutil": "7.2.2", "numpy": "2.5.5", "pydantic": "2.14.4"}
        det = _det(python={"base": "/usr/bin/python3", "probe": _probe(deps=ready), "venv": "/repo/.venv/bin/python",
                           "venv_exists": True, "target_probe": _probe(deps=ready), "deps_ready": True})
        plan = bs.build_python_plan(det, _args())
        self.assertEqual((plan["mode"], plan["install"]), ("venv", "skip"))

    def test_offline_requires_wheels_when_installing(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            with self.assertRaises(bs.BootstrapError):
                bs.build_python_plan(_det(), _args(offline=True, from_dir=bundle))
            wheels = _wheels(bundle / "wheels")
            plan = bs.build_python_plan(_det(), _args(offline=True, from_dir=bundle))
            self.assertEqual(plan["install"], "wheels")
            self.assertTrue(plan["create"])
            self.assertTrue(plan["need_pip_wheel"])
            self.assertEqual(plan["wheels"], str(wheels))

    def test_no_ensurepip_and_no_pip_wheel_needs_elevation(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            _wheels(bundle / "wheels", pip=False)
            with self.assertRaises(bs.BootstrapError):
                bs.build_python_plan(_det(), _args(offline=True, from_dir=bundle))
            det = _det(pkg_manager="apt-get", can_elevate=True)
            plan = bs.build_python_plan(det, _args(offline=True, from_dir=bundle))
            self.assertTrue(plan["need_venv_pkg"])

    def test_ensurepip_avoids_pip_wheel(self):
        det = _det(python={"base": "/usr/bin/python3", "probe": _probe(ensurepip=True), "venv": "/repo/.venv/bin/python",
                           "venv_exists": False, "target_probe": _probe(), "deps_ready": False})
        plan = bs.build_python_plan(det, _args(offline=False))
        self.assertFalse(plan["need_pip_wheel"])
        self.assertFalse(plan["need_venv_pkg"])
        self.assertEqual(plan["install"], "pip")


class ModelAndPlanTests(unittest.TestCase):
    def test_resolve_model_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "good.gguf"
            good.write_bytes(b"GGUF" + b"\x03\x00\x00\x00" + b"\x01\x00\x00\x00" + b"\x00" * 8)
            bad = root / "bad.gguf"
            bad.write_bytes(b"not a model")
            with patch.object(bs, "ROOT", root):
                info = bs.resolve_model(_args(model="good.gguf"), _det())
                self.assertEqual(info["name"], "good.gguf")
                with self.assertRaises(bs.BootstrapError):
                    bs.resolve_model(_args(model="missing.gguf"), _det())
                with self.assertRaises(bs.BootstrapError):
                    bs.resolve_model(_args(model="bad.gguf"), _det())

    def test_plan_bundle_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            bundle.mkdir()
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _wheels(bundle / "wheels")
            for item in bs.ASSETS["cpu"]["x86_64"]["files"]:
                (bundle / item["name"]).write_bytes(b"placeholder")
            model = bundle / "m.gguf"
            model.write_bytes(b"GGUF" + b"\x03\x00\x00\x00" + b"\x01\x00\x00\x00" + b"\x00" * 8)
            det = _det()
            with patch.object(bs, "ROOT", repo):
                plan = bs.build_plan(det, _args(offline=True, from_dir=bundle, model=str(model), backend="cpu"))
            self.assertEqual(plan["backend"], "cpu")
            self.assertEqual(plan["llama"]["action"], "bundle")
            self.assertEqual(plan["python"]["install"], "wheels")
            self.assertEqual(plan["system"]["packages"], [])
            self.assertEqual(plan["model"]["name"], "m.gguf")

    def test_plan_errors(self):
        with self.assertRaises(bs.BootstrapError):
            bs.build_plan(_det(linux=False), _args())
        with self.assertRaises(bs.BootstrapError):
            bs.build_plan(_det(platform={"arch": "aarch64"}), _args())
        with self.assertRaises(bs.BootstrapError):
            bs.build_plan(_det(), _args(smoke=True))
        with self.assertRaises(bs.BootstrapError):
            bs.build_plan(_det(), _args(backend="cuda"))

    def test_plan_warns_without_compiler(self):
        det = _det(compiler=None, python=_ready_python())
        plan = bs.build_plan(det, _args())
        self.assertTrue(any("g++" in w for w in plan["warnings"]))
        self.assertEqual(plan["system"]["packages"], [])

    def test_plan_installs_compiler_when_elevated(self):
        det = _det(compiler=None, pkg_manager="apt-get", can_elevate=True)
        plan = bs.build_plan(det, _args())
        self.assertIn("build-essential", plan["system"]["packages"])

    def test_env_bench_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            bench = Path(tmp) / "llama-bench"
            bench.write_bytes(b"#!/bin/sh\n")
            bench.chmod(0o755)
            det = _det(bench={"env": str(bench), "env_ok": True, "tools": None, "which": None},
                       python=_ready_python())
            plan = bs.build_plan(det, _args())
            self.assertEqual(plan["llama"]["action"], "existing-env")
            det["bench"] = {"env": str(Path(tmp) / "missing"), "env_ok": False, "tools": None, "which": None}
            with self.assertRaises(bs.BootstrapError):
                bs.build_plan(det, _args())

    def test_existing_target_skips_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = root / ".tools" / "b12977-ubuntu-cpu" / "llama-bench"
            bench.parent.mkdir(parents=True)
            bench.write_bytes(b"#!/bin/sh\n")
            bench.chmod(0o755)
            with patch.object(bs, "ROOT", root):
                plan = bs.build_plan(_det(python=_ready_python()), _args(backend="cpu"))
            self.assertEqual(plan["llama"]["action"], "existing")


class ArchiveTests(unittest.TestCase):
    def test_safe_extract_rejects_traversal_and_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "good.tar.gz"
            _write_tar(good, [("pkg/llama-bench", "#!/bin/sh\n"), ("pkg/lib.so", "x")])
            dest = root / "out"
            bs.safe_extract(good, dest)
            self.assertTrue((dest / "pkg" / "llama-bench").is_file())

            bad = root / "bad.tar.gz"
            _write_tar(bad, [("../evil.txt", "x")])
            with self.assertRaises(bs.BootstrapError):
                bs.safe_extract(bad, root / "out2")
            self.assertFalse((root / "evil.txt").exists())

            link = root / "link.tar.gz"
            _write_tar(link, [("pkg/link", {"link": "../../etc/passwd"})])
            with self.assertRaises(bs.BootstrapError):
                bs.safe_extract(link, root / "out3")

    def test_extract_llama_flattens_and_merges_cudart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main = root / "main.tar.gz"
            _write_tar(main, [("llama-b12977/llama-bench", "#!/bin/sh\n"),
                              ("llama-b12977/libggml.so", "lib")])
            cudart = root / "cudart.tar.gz"
            _write_tar(cudart, [("cudart-llama/libcudart.so.12", "cuda"),
                                ("cudart-llama/libcublas.so.12", "cublas")])
            dest = root / ".tools" / "b12977-ubuntu-cuda-12.8"
            bs.extract_llama_archives([main, cudart], dest)
            self.assertTrue((dest / "llama-bench").is_file())
            self.assertTrue(os.access(dest / "llama-bench", os.X_OK))
            self.assertTrue((dest / "libggml.so").is_file())
            self.assertTrue((dest / "libcudart.so.12").is_file())
            self.assertTrue((dest / "libcublas.so.12").is_file())

    def test_extract_llama_build_bin_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "build.tar.gz"
            _write_tar(archive, [("llama-b12977/build/bin/llama-bench", "#!/bin/sh\n"),
                                 ("llama-b12977/build/bin/libggml.so", "lib"),
                                 ("llama-b12977/build/lib/libextra.so", "extra")])
            dest = root / "out"
            bs.extract_llama_archives([archive], dest)
            self.assertTrue((dest / "llama-bench").is_file())
            self.assertTrue((dest / "libggml.so").is_file())
            self.assertTrue((dest / "libextra.so").is_file())


class ReportTests(unittest.TestCase):
    def test_render_plan_and_write_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            det = _det(platform={"arch": "x86_64", "pretty": "Ubuntu 24.04 LTS", "system": "Linux"})
            plan = {"mode": "bootstrap", "backend": "cpu", "python": {"install": "skip", "mode": "venv"},
                    "system": {"packages": []}, "llama": {"action": "existing", "dir": "/repo/.tools/x", "files": []},
                    "model": None, "warnings": []}
            text = bs.render_plan(det, plan)
            self.assertIn("Ubuntu 24.04 LTS", text)
            self.assertIn("llama.cpp", text)
            path = bs._write_report(Path(tmp), det, {"schema": 1, "status": "ready"})
            self.assertIsNotNone(path)
            self.assertTrue(path.is_file())
            self.assertTrue((Path(tmp) / "bootstrap" / "latest.json").is_file())
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["status"], "ready")


if __name__ == "__main__":
    unittest.main()
