"""One-command Linux server bootstrap for InferLab.

Runs on the system Python before third-party packages exist, so imports here stay
stdlib-only (plus stdlib-only project helpers imported lazily).  Typical use:

    ./inferlab.sh bootstrap                 # detect -> install deps, probe, llama-bench -> self-check
    ./inferlab.sh bootstrap --dry-run       # show the plan, change nothing
    ./inferlab.sh bootstrap --offline --from /path/to/bundle
    ./inferlab.sh bootstrap --deps-only     # only prepare .venv / Python dependencies
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLAMA_VERSION = "b12977"
GITHUB_REPO = "ggml-org/llama.cpp"
RELEASE_BASE = f"https://github.com/{GITHUB_REPO}/releases/download/{LLAMA_VERSION}/"
REQUIREMENTS = ROOT / "requirements.txt"
MIN_PYTHON = (3, 10)
MIN_DEPS = {"fastapi": "0.115", "uvicorn": "0.30", "psutil": "5.9", "numpy": "1.26", "pydantic": "2.0"}

# Pinned llama.cpp builds (official release assets) for x86_64 Linux.
ASSETS = {
    "cpu": {
        "x86_64": {
            "label": "b12977-ubuntu-cpu",
            "files": [
                {"name": "llama-b12977-bin-ubuntu-x64.tar.gz", "size": 23770604,
                 "sha256": "59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b"},
            ],
        },
    },
    "vulkan": {
        "x86_64": {
            "label": "b12977-ubuntu-vulkan",
            "files": [
                {"name": "llama-b12977-bin-ubuntu-vulkan-x64.tar.gz", "size": 36505403,
                 "sha256": "0c594d3959fc30b3bec61f7a6a488552bc78d97f3793ebd9e96400a4c168381a"},
            ],
        },
    },
    "cuda-12.8": {
        "x86_64": {
            "label": "b12977-ubuntu-cuda-12.8",
            "files": [
                {"name": "llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz", "size": 229754183,
                 "sha256": "894a5a682bf6dd95782b2f3225da8eb042ec99dc1d934b0d6d8ac1088a2b9ef9"},
                {"name": "cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz", "size": 594373580,
                 "sha256": "55bdcd57443b431f9397a7256dc9d292ceb9b001e452405be0d72662bc948964"},
            ],
        },
    },
    "cuda-13.5": {
        "x86_64": {
            "label": "b12977-ubuntu-cuda-13.5",
            "files": [
                {"name": "llama-b12977-bin-ubuntu-cuda-13.5-x64.tar.gz", "size": 233670050,
                 "sha256": "2681e4e0c6ce86cd6ff90130b830a8afbeeb8da66ecb31003c22fd9b3e12b043"},
                {"name": "cudart-llama-b12977-bin-ubuntu-cuda-13.5-x64.tar.gz", "size": 444080262,
                 "sha256": "3be25df1d65371c4d7bba014ed12b8c4f2fcc557c3df2202b781503b6b876ba2"},
            ],
        },
    },
}

SYSTEM_PACKAGES = {
    "apt-get": {"compiler": ["build-essential"], "venv": ["python3-venv"]},
    "dnf": {"compiler": ["gcc-c++", "make"], "venv": ["python3-pip"]},
    "yum": {"compiler": ["gcc-c++", "make"], "venv": ["python3-pip"]},
    "pacman": {"compiler": ["base-devel"], "venv": ["python"]},
    "apk": {"compiler": ["build-base"], "venv": ["py3-pip", "py3-virtualenv"]},
}


class BootstrapError(RuntimeError):
    """Expected failure with an actionable message."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def version_key(text):
    if text is None:
        return None
    nums = re.findall(r"\d+", str(text))
    return tuple(int(n) for n in nums[:3]) or None


def at_least(have, need) -> bool:
    a, b = version_key(have), version_key(need)
    if a is None or b is None:
        return False
    size = max(len(a), len(b))
    return a + (0,) * (size - len(a)) >= b + (0,) * (size - len(b))


def normalize_arch(name: str) -> str:
    low = (name or "").lower()
    if low in ("x86_64", "amd64", "x64"):
        return "x86_64"
    if low in ("aarch64", "arm64"):
        return "aarch64"
    return low or "unknown"


def parse_os_release(text: str) -> dict:
    data: dict[str, str] = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        data[key.strip()] = value.strip().strip('"').strip("'")
    return data


def _tail(text: str | None, limit: int = 800) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def _run(argv, timeout: float = 30, cwd=None, env=None):
    try:
        return subprocess.run(
            argv, cwd=str(cwd) if cwd else None, env=env, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

_PY_PROBE = r"""
import importlib.metadata as meta
import json
import platform

info = {"version": platform.python_version(), "venv": False, "ensurepip": False,
        "pip": False, "deps": {}}
for name in ("venv", "ensurepip"):
    try:
        __import__(name)
        info[name] = True
    except Exception:
        pass
try:
    __import__("pip")
    info["pip"] = True
except Exception:
    pass
for dist, mod in (("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("psutil", "psutil"),
                  ("numpy", "numpy"), ("pydantic", "pydantic")):
    try:
        __import__(mod)
        info["deps"][dist] = meta.version(dist)
    except Exception:
        info["deps"][dist] = None
print(json.dumps(info))
"""


def probe_python(python: str) -> dict:
    res = _run([python, "-c", _PY_PROBE], timeout=20)
    if res is not None and res.returncode == 0:
        try:
            data = json.loads(res.stdout.strip().splitlines()[-1])
            if isinstance(data, dict):
                return data
        except (ValueError, IndexError):
            pass
    return {"version": None, "venv": False, "ensurepip": False, "pip": False, "deps": {},
            "error": _tail(res.stderr if res is not None else "无法执行 Python")}


def deps_ready(probe: dict) -> bool:
    deps = probe.get("deps") or {}
    return all(at_least(deps.get(name), minimum) for name, minimum in MIN_DEPS.items())


def _pick_python() -> str:
    candidates = [sys.executable]
    for name in ("python3.13", "python3.12", "python3.11", "python3.10", "python3", "python"):
        path = shutil.which(name)
        if path and path not in candidates:
            candidates.append(path)
    fallback = sys.executable
    for cand in candidates:
        if not cand:
            continue
        probe = probe_python(cand)
        if at_least(probe.get("version"), f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}"):
            return cand
    return fallback


def parse_nvidia_info(text: str) -> dict:
    driver = re.search(r"Driver Version:\s*([\d.]+)", text or "")
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", text or "")
    return {"driver": driver.group(1) if driver else None,
            "cuda": cuda.group(1) if cuda else None}


def nvidia_info() -> dict | None:
    if not shutil.which("nvidia-smi"):
        return None
    res = _run(["nvidia-smi"], timeout=10)
    if res is None or res.returncode != 0:
        return None
    info = parse_nvidia_info(res.stdout)
    query = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        timeout=10,
    )
    gpus = []
    if query is not None and query.returncode == 0:
        for line in query.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[0]:
                gpus.append({
                    "name": parts[0],
                    "vram_mib": int(parts[1]) if parts[1].isdigit() else None,
                    "driver": parts[2] or None,
                })
    if info["driver"] is None and gpus:
        info["driver"] = gpus[0].get("driver")
    info["gpus"] = gpus
    return info if (info["cuda"] or info["driver"] or gpus) else None


def has_vulkan_loader() -> bool:
    if shutil.which("vulkaninfo"):
        return True
    for path in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
                 "/usr/lib64/libvulkan.so.1", "/usr/lib/libvulkan.so.1"):
        if Path(path).is_file():
            return True
    res = _run(["ldconfig", "-p"], timeout=8)
    return bool(res is not None and res.returncode == 0 and "libvulkan.so.1" in res.stdout)


def existing_bench() -> dict:
    env = os.environ.get("INFERLAB_BENCH")
    name = "llama-bench.exe" if os.name == "nt" else "llama-bench"
    local = sorted((ROOT / ".tools").glob(f"*/{name}"))
    which = shutil.which(name)
    return {
        "env": env,
        "env_ok": bool(env and _executable(Path(env).expanduser())),
        "tools": str(local[-1]) if local else None,
        "which": which,
    }


def detect(deps_only: bool = False) -> dict:
    linux = sys.platform.startswith("linux")
    os_release = {}
    if linux:
        try:
            os_release = parse_os_release(Path("/etc/os-release").read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass
    arch = normalize_arch(platform.machine())
    pkg_manager = next((p for p in ("apt-get", "dnf", "yum", "pacman", "apk") if shutil.which(p)), None)
    euid = os.geteuid() if hasattr(os, "geteuid") else None
    is_root = euid == 0
    sudo_ok = False
    if linux and not is_root and shutil.which("sudo"):
        res = _run(["sudo", "-n", "true"], timeout=5)
        sudo_ok = bool(res is not None and res.returncode == 0)
    base_python = _pick_python()
    base_probe = probe_python(base_python)
    venv_dir = ROOT / ".venv"
    venv_python = venv_dir / "bin" / "python"
    venv_exists = _executable(venv_python)
    target_probe = probe_python(str(venv_python)) if venv_exists else base_probe
    det = {
        "linux": linux,
        "hostname": socket.gethostname(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "arch": arch,
            "pretty": os_release.get("PRETTY_NAME") or platform.platform(),
            "os_release": os_release,
        },
        "pkg_manager": pkg_manager,
        "is_root": is_root,
        "sudo_ok": sudo_ok,
        "can_elevate": bool(is_root or sudo_ok),
        "compiler": shutil.which("g++") or shutil.which("clang++"),
        "python": {
            "base": base_python,
            "probe": base_probe,
            "venv": str(venv_python),
            "venv_dir": str(venv_dir),
            "venv_exists": venv_exists,
            "target_probe": target_probe,
            "deps_ready": deps_ready(target_probe),
        },
        "bench": existing_bench(),
        "paths": {"root": str(ROOT), "venv": str(venv_dir), "tools": str(ROOT / ".tools"),
                  "models": str(ROOT / "models"), "output": str(ROOT / "results")},
        "free_bytes": shutil.disk_usage(ROOT).free,
        "frontend_built": (ROOT / "frontend" / "dist" / "index.html").is_file(),
    }
    if deps_only:
        return det

    hw_ok = True
    try:
        from .hardware import snapshot as hardware_snapshot
        hw = hardware_snapshot()
    except Exception as exc:  # hardware detection must never block provisioning
        hw = {}
        hw_ok = False
        det["hardware_error"] = str(exc)
    det.update({
        "nvidia": nvidia_info(),
        "vulkan_loader": has_vulkan_loader() if linux else False,
        "hw": {
            "os": hw.get("os"),
            "cpu": hw.get("cpu"),
            "physical_cores": hw.get("physical_cores"),
            "logical_threads": hw.get("logical_threads"),
            "memory_bytes": hw.get("memory_bytes"),
            "available_bytes": hw.get("available_bytes"),
            "gpus": hw.get("gpus") or [],
            "memory_spec": hw.get("memory_spec"),
        },
        "gpu_names": [g.get("name") for g in (hw.get("gpus") or []) if g.get("name")],
        "models": [str(p) for p in sorted((ROOT / "models").rglob("*.gguf"))][:20],
        "hw_ok": hw_ok,
    })
    return det


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def choose_backend(requested: str, det: dict) -> tuple[str, list[str]]:
    req = (requested or "auto").strip().lower()
    allowed = {"auto", "cpu", "vulkan", "cuda", "cuda-12.8", "cuda-13.5"}
    if req not in allowed:
        raise BootstrapError(f"不支持的后端 {requested!r}；可选 auto/cpu/vulkan/cuda/cuda-12.8/cuda-13.5")
    nv = det.get("nvidia") or {}
    cuda = version_key(nv.get("cuda"))
    nv_present = bool(nv.get("gpus")) or bool(nv.get("driver")) or bool(cuda)
    notes: list[str] = []

    def pick_cuda():
        if cuda is None:
            return None
        if cuda >= (13, 5):
            return "cuda-13.5"
        if cuda >= (12, 8):
            return "cuda-12.8"
        return None

    if req == "auto":
        chosen = pick_cuda()
        if chosen:
            return chosen, [f"检测到 NVIDIA 驱动（CUDA {nv.get('cuda')}），选用 {chosen}"]
        if nv_present:
            notes.append(f"检测到 NVIDIA 驱动，但报告的 CUDA 版本 {nv.get('cuda') or '未知'} 低于 12.8，无法使用内置 CUDA 包")
        if det.get("vulkan_loader") and (det.get("gpu_names") or nv_present):
            notes.append("检测到 Vulkan loader 与 GPU，回退 Vulkan 构建")
            return "vulkan", notes
        notes.append("未检测到可用的 GPU 加速条件，选用 CPU 构建")
        return "cpu", notes
    if req == "cuda":
        chosen = pick_cuda()
        if not chosen:
            raise BootstrapError("指定了 --backend cuda，但未检测到 nvidia-smi 或驱动报告的 CUDA 版本低于 12.8；可改用 --backend cpu 或 --backend vulkan")
        return chosen, [f"使用 {chosen}"]
    if req.startswith("cuda-"):
        need = (13, 5) if req == "cuda-13.5" else (12, 8)
        if cuda is None:
            raise BootstrapError("指定了 CUDA 后端，但没有检测到 nvidia-smi 或 NVIDIA 驱动")
        if cuda < need:
            raise BootstrapError(f"驱动报告的 CUDA 版本为 {nv.get('cuda')}，低于 {req} 所需；请改用 --backend cuda 或 --backend cpu")
        return req, [f"使用 {req}"]
    if req == "vulkan":
        if not det.get("vulkan_loader"):
            notes.append("未检测到 Vulkan loader（libvulkan.so.1 / vulkaninfo）；Vulkan 构建可能无法找到设备，请确认已安装 libvulkan1 和显卡驱动")
        return "vulkan", notes
    return "cpu", notes


def _asset_url(name: str, mirror: str | None) -> str:
    if mirror:
        return mirror.rstrip("/") + f"/{GITHUB_REPO}/releases/download/{LLAMA_VERSION}/{name}"
    return RELEASE_BASE + name


def _find_wheels_dir(bundle) -> Path | None:
    if not bundle:
        return None
    base = Path(bundle)
    for cand in (base / "wheels", base):
        if cand.is_dir() and any(cand.glob("*.whl")):
            return cand
    return None


def _find_pip_wheel(wheels: Path | None) -> Path | None:
    if not wheels:
        return None
    matches = sorted(wheels.glob("pip-*.whl"))
    return matches[-1] if matches else None


def _wheels_ready(wheels: Path | None) -> bool:
    if not wheels:
        return False
    names = [p.name.lower() for p in wheels.glob("*.whl")]
    required = ("fastapi-", "uvicorn-", "psutil-", "numpy-", "pydantic-", "pydantic_core-",
                "starlette-", "httpx-")
    return all(any(n.startswith(prefix) for n in names) for prefix in required)


def build_python_plan(det: dict, args) -> dict:
    py = det["python"]
    base, base_probe = py["base"], py["probe"]
    venv_py, venv_exists = py["venv"], py["venv_exists"]
    target_probe = py["target_probe"]
    wheels = _find_wheels_dir(args.from_dir)
    pip_wheel = _find_pip_wheel(wheels)
    wheels_ok = _wheels_ready(wheels)
    offline = bool(args.offline)
    common = {"wheels": str(wheels) if wheels else None,
              "pip_wheel": str(pip_wheel) if pip_wheel else None,
              "offline": offline}

    if venv_exists and deps_ready(target_probe):
        return {**common, "mode": "venv", "target": venv_py, "create": False,
                "install": "skip", "need_pip_wheel": False, "need_venv_pkg": False}
    if not venv_exists and deps_ready(base_probe):
        return {**common, "mode": "system", "target": base, "create": False,
                "install": "skip", "need_pip_wheel": False, "need_venv_pkg": False}

    if offline and not wheels_ok:
        raise BootstrapError("离线模式需要 --from 目录包含可用的 wheels/（fastapi、uvicorn、psutil、numpy、pydantic、httpx 等 wheel）；当前没有找到。")

    create = not venv_exists
    ensurepip = bool(base_probe.get("ensurepip"))
    need_pip_wheel = False
    need_venv_pkg = False
    if create:
        if not ensurepip:
            if pip_wheel:
                need_pip_wheel = True
            else:
                need_venv_pkg = True
    elif not target_probe.get("pip"):
        if pip_wheel:
            need_pip_wheel = True
        else:
            need_venv_pkg = True

    if need_venv_pkg and not (det.get("pkg_manager") and det.get("can_elevate")):
        raise BootstrapError(
            "当前 Python 缺少 ensurepip/pip，无法创建可用的虚拟环境。\n"
            "  请安装系统包：Ubuntu/Debian 用 python3-venv，RHEL/Fedora 用 python3-pip；\n"
            "  或使用 --from 提供离线包（wheels/ 里需有 pip-*.whl）。"
        )
    install = "wheels" if wheels_ok else "pip"
    return {**common, "mode": "venv", "target": venv_py, "create": create,
            "install": install, "need_pip_wheel": need_pip_wheel, "need_venv_pkg": need_venv_pkg}


def resolve_llama(det: dict, assets: dict, args) -> dict:
    env_path = det["bench"].get("env")
    if env_path:
        path = Path(env_path).expanduser()
        if not _executable(path):
            raise BootstrapError(f"INFERLAB_BENCH 指向的文件不存在或不可执行：{env_path}")
        return {"action": "existing-env", "bench": str(path.resolve()),
                "dir": str(path.resolve().parent), "files": []}

    label = assets["label"]
    target_dir = ROOT / ".tools" / label
    target_bench = target_dir / "llama-bench"
    if _executable(target_bench):
        return {"action": "existing", "bench": str(target_bench), "dir": str(target_dir), "files": []}

    files = []
    for item in assets["files"]:
        bundle = Path(args.from_dir) / item["name"] if args.from_dir else None
        files.append({
            **item,
            "bundle": str(bundle) if bundle and bundle.is_file() else None,
            "url": _asset_url(item["name"], args.github_mirror),
        })
    missing = [item["name"] for item in files if not item["bundle"]]
    if args.offline and missing:
        raise BootstrapError(
            "离线模式缺少 llama.cpp 包：" + ", ".join(missing) +
            f"。请把它们放到 {args.from_dir or '--from 指定的目录'}。"
        )
    action = "bundle" if not missing else "download"
    return {"action": action, "bench": str(target_bench), "dir": str(target_dir), "files": files}


def resolve_model(args, det: dict) -> dict | None:
    raw = (args.model or "").strip().strip('"')
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise BootstrapError(f"找不到模型文件：{args.model}（bootstrap 只使用本地模型；远程下载请用 ./inferlab.sh download 或 autopilot）")
    try:
        with path.open("rb") as stream:
            header = stream.read(16)
    except OSError as exc:
        raise BootstrapError(f"无法读取模型文件：{path}：{exc}") from exc
    if len(header) < 16 or header[:4] != b"GGUF":
        raise BootstrapError(f"不是有效的 GGUF 文件：{path}")
    return {"path": str(path), "name": path.name, "bytes": path.stat().st_size}


def build_plan(det: dict, args) -> dict:
    warnings: list[str] = []
    if args.deps_only:
        py = build_python_plan(det, args)
        return {"mode": "deps-only", "python": py, "warnings": warnings}
    if not det["linux"]:
        raise BootstrapError("bootstrap 只支持 Linux 服务器；Windows 本机请用 Start-InferLab.cmd，macOS 可先用 ./inferlab.sh（bootstrap --deps-only 仅准备依赖）。")
    if not at_least(det["python"]["probe"].get("version"), f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}"):
        raise BootstrapError(f"需要 Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+，当前系统 Python 是 {det['python']['probe'].get('version') or '未知'}。请先安装较新的 Python 3。")
    if args.llama_version != LLAMA_VERSION:
        raise BootstrapError(f"当前内置清单只包含 llama.cpp {LLAMA_VERSION}；其他版本请手动放置 .tools/<目录>/llama-bench 并设置 INFERLAB_BENCH。")

    backend, notes = choose_backend(args.backend, det)
    warnings.extend(notes)
    assets = ASSETS.get(backend, {}).get(det["platform"]["arch"])
    if not assets:
        raise BootstrapError(
            f"当前内置的 llama.cpp 预编译包只覆盖 x86_64；检测到架构 {det['platform']['arch']}。\n"
            "  可手动放置 llama-bench（并设置 INFERLAB_BENCH）后再运行 bootstrap。"
        )
    py_plan = build_python_plan(det, args)
    llama_plan = resolve_llama(det, assets, args)
    model = resolve_model(args, det)
    if args.smoke and not model:
        raise BootstrapError("--smoke 需要 --model 指定一个本地 GGUF 文件（远程下载请用 ./inferlab.sh download 或 autopilot）。")

    packages: list[str] = []
    if py_plan.get("need_venv_pkg"):
        packages += SYSTEM_PACKAGES.get(det.get("pkg_manager") or "", {}).get("venv", [])
    if not det.get("compiler"):
        if det.get("pkg_manager") and det.get("can_elevate"):
            packages += SYSTEM_PACKAGES.get(det["pkg_manager"], {}).get("compiler", [])
        else:
            warnings.append("未检测到 g++/clang++，跳过原生探针编译（将使用 NumPy 回退探针）。")
    packages = list(dict.fromkeys(packages))

    return {
        "mode": "bootstrap",
        "backend": backend,
        "llama": llama_plan,
        "python": py_plan,
        "system": {"packages": packages, "manager": det.get("pkg_manager")},
        "model": model,
        "smoke": bool(args.smoke),
        "profile": bool(args.profile),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def _elevated_cmd(det: dict, argv: list[str]) -> list[str]:
    if det.get("is_root"):
        return argv
    if det.get("sudo_ok"):
        return ["sudo", "-n", *argv]
    raise BootstrapError("需要 root 或免密 sudo 才能安装系统依赖；请手动安装或用 --from 提供离线包。")


def install_system(det: dict, plan: dict, log) -> list[dict]:
    info = plan.get("system") or {}
    packages = info.get("packages") or []
    if not packages:
        return []
    manager = info.get("manager")
    if not manager:
        raise BootstrapError("缺少依赖但未找到可用的包管理器（apt-get/dnf/yum/pacman/apk）。请手动安装：" + ", ".join(packages))
    steps: list[dict] = []
    env = None
    if manager == "apt-get":
        env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
        update = _elevated_cmd(det, ["apt-get", "update", "-qq"])
        res = _run(update, timeout=300, env=env)
        if res is None or res.returncode != 0:
            log(f"警告：apt-get update 失败，继续尝试安装：{_tail(res.stderr if res else '')}")
        cmd = _elevated_cmd(det, ["apt-get", "install", "-y", *packages])
    elif manager in ("dnf", "yum"):
        cmd = _elevated_cmd(det, [manager, "install", "-y", *packages])
    elif manager == "pacman":
        cmd = _elevated_cmd(det, ["pacman", "-Sy", "--noconfirm", *packages])
    elif manager == "apk":
        cmd = _elevated_cmd(det, ["apk", "add", "--no-cache", *packages])
    else:
        raise BootstrapError(f"不支持的包管理器 {manager}；请手动安装：{', '.join(packages)}")
    log(f"安装系统依赖：{' '.join(packages)}（{manager}）")
    res = _run(cmd, timeout=900, env=env)
    if res is None or res.returncode != 0:
        raise BootstrapError(f"系统依赖安装失败：{' '.join(cmd)}\n{_tail((res.stderr or res.stdout) if res else '')}")
    steps.append({"step": "system", "packages": packages, "status": "done"})
    return steps


def _pip_works(python: str) -> bool:
    res = _run([python, "-m", "pip", "--version"], timeout=30)
    return bool(res is not None and res.returncode == 0)


def _create_venv(base: str, venv: Path, log) -> None:
    log(f"创建虚拟环境 {venv} ...")
    res = _run([base, "-m", "venv", str(venv)], timeout=180)
    if res is not None and res.returncode == 0 and _executable(venv / "bin" / "python"):
        return
    # Debian/Ubuntu without ensurepip: create the venv without pip and add pip later.
    res = _run([base, "-m", "venv", "--without-pip", str(venv)], timeout=180)
    if res is None or res.returncode != 0 or not _executable(venv / "bin" / "python"):
        raise BootstrapError(f"创建虚拟环境失败：{_tail((res.stderr or res.stdout) if res else '')}\n请安装 python3-venv（Ubuntu/Debian）后重试。")


def _install_pip(venv_py: str, plan: dict, base: str, log) -> None:
    if _pip_works(venv_py):
        return
    pip_wheel = plan.get("pip_wheel")
    wheels = plan.get("wheels")
    if pip_wheel:
        log("使用离线 pip wheel 安装 pip ...")
        res = _run([venv_py, f"{pip_wheel}/pip", "install", "--no-index", "--find-links", wheels, "pip"], timeout=300)
        if res is None or res.returncode != 0:
            raise BootstrapError(f"安装 pip 失败：{_tail((res.stderr or res.stdout) if res else '')}")
        return
    log("尝试用 ensurepip 安装 pip ...")
    res = _run([venv_py, "-m", "ensurepip", "--upgrade"], timeout=180)
    if res is not None and res.returncode == 0 and _pip_works(venv_py):
        return
    # A normal recreate picks up pip when the base Python finally has ensurepip.
    if probe_python(base).get("ensurepip"):
        log("重新创建虚拟环境以启用 pip ...")
        res = _run([base, "-m", "venv", "--clear", str(Path(venv_py).parent.parent)], timeout=180)
        if res is not None and res.returncode == 0 and _pip_works(venv_py):
            return
    raise BootstrapError("虚拟环境缺少 pip：请安装 python3-venv / python3-pip，或用 --from 提供含 pip-*.whl 的离线包。")


def ensure_python(plan: dict, det: dict, args, log) -> str:
    py_plan = plan["python"]
    if py_plan["install"] == "skip":
        target = py_plan["target"]
        if not _executable(Path(target)) and shutil.which(target) is None:
            raise BootstrapError(f"目标 Python 不可用：{target}")
        return target
    base = det["python"]["base"]
    venv = Path(det["python"]["venv_dir"])
    if py_plan["create"]:
        _create_venv(base, venv, log)
    venv_py = str(venv / "bin" / "python")
    if not _executable(Path(venv_py)):
        raise BootstrapError(f"虚拟环境 Python 不存在：{venv_py}")
    _install_pip(venv_py, py_plan, base, log)

    install = py_plan["install"]
    if install == "wheels":
        cmd = [venv_py, "-m", "pip", "install", "--disable-pip-version-check",
               "--no-index", "--find-links", py_plan["wheels"], "-r", str(REQUIREMENTS)]
        log("从离线 wheels 安装 Python 依赖 ...")
    else:
        cmd = [venv_py, "-m", "pip", "install", "--disable-pip-version-check", "-r", str(REQUIREMENTS)]
        log("安装 Python 依赖（pip）...")
    res = _run(cmd, timeout=1200)
    if res is None or res.returncode != 0:
        raise BootstrapError(
            "Python 依赖安装失败：\n" + _tail((res.stderr or res.stdout) if res else "") +
            "\n如服务器无法访问 PyPI，可用 --offline --from <含 wheels/ 的离线包> 重试。"
        )
    probe = probe_python(venv_py)
    if not deps_ready(probe):
        missing = [k for k, v in (probe.get("deps") or {}).items() if not at_least(v, MIN_DEPS.get(k, "0"))]
        raise BootstrapError("依赖安装后仍缺少或版本过低：" + ", ".join(missing))
    return venv_py


def extract_llama_archives(archives: list[Path], dest: Path) -> None:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="inferlab-llama-") as tmp:
        tmp_path = Path(tmp)
        for index, archive in enumerate(archives):
            stage = tmp_path / f"a{index}"
            stage.mkdir()
            safe_extract(archive, stage)
            entries = list(stage.iterdir())
            root = entries[0] if len(entries) == 1 and entries[0].is_dir() else stage
            build = root / "build"
            if (build / "bin").is_dir():
                for part in ("bin", "lib", "share"):
                    folder = build / part
                    if folder.is_dir():
                        for child in list(folder.iterdir()):
                            _merge_move(child, dest / child.name)
            else:
                for child in list(root.iterdir()):
                    _merge_move(child, dest / child.name)
    bench = dest / "llama-bench"
    if not bench.is_file():
        raise BootstrapError(f"解压后没有找到 llama-bench：{bench}")
    bench.chmod(bench.stat().st_mode | 0o111)


def _merge_move(src: Path, dst: Path) -> None:
    if dst.exists():
        if dst.is_dir() and src.is_dir():
            for child in list(src.iterdir()):
                _merge_move(child, dst / child.name)
            shutil.rmtree(src, ignore_errors=True)
            return
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    shutil.move(str(src), str(dst))


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract a tar archive after rejecting absolute paths, traversal and escaping links."""
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        for member in members:
            target = Path(member.name)
            if target.is_absolute() or ".." in target.parts:
                raise BootstrapError(f"压缩包包含不安全路径：{member.name}")
            if member.issym() or member.islnk():
                link = Path(member.linkname)
                combined = (target.parent if member.issym() else Path(".")) / link
                if link.is_absolute() or ".." in combined.parts:
                    raise BootstrapError(f"压缩包包含指向外部的链接：{member.name} -> {member.linkname}")
            elif not (member.isfile() or member.isdir()):
                raise BootstrapError(f"压缩包包含不支持的条目类型：{member.name}")
        dest.mkdir(parents=True, exist_ok=True)
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, members=members, filter="data")
        else:
            tar.extractall(dest, members=members)


def download_file(url: str, dest: Path, *, expected_size: int | None, expected_sha: str | None, log) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "InferLab/1.0"})
    log(f"下载 {dest.name} ...")
    try:
        with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as stream:
            total = int(response.headers.get("Content-Length") or expected_size or 0)
            digest = hashlib.sha256()
            done = 0
            next_report = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                stream.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if total and done >= next_report:
                    log(f"  {done / total * 100:5.1f}%  {done / 2**20:.1f}/{total / 2**20:.1f} MiB")
                    next_report = done + max(32 * 2**20, total // 10)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        try:
            part.unlink()
        except OSError:
            pass
        raise BootstrapError(f"下载失败：{url}\n{exc}\n可检查网络，或用 --github-mirror 指定镜像，或 --offline --from 使用离线包。") from exc
    if expected_size is not None and part.stat().st_size != expected_size:
        size = part.stat().st_size
        part.unlink(missing_ok=True)
        raise BootstrapError(f"下载大小不符：{dest.name} 期望 {expected_size} 字节，实际 {size} 字节")
    if expected_sha is not None and digest.hexdigest() != expected_sha:
        actual = digest.hexdigest()
        part.unlink(missing_ok=True)
        raise BootstrapError(f"SHA-256 校验失败：{dest.name}\n  期望 {expected_sha}\n  实际 {actual}")
    part.replace(dest)
    log(f"  已校验 {dest.name}（SHA-256 {digest.hexdigest()[:16]}…）")
    return dest


def ensure_llama(plan: dict, args, log) -> str:
    info = plan["llama"]
    if info["action"] in ("existing", "existing-env"):
        bench = Path(info["bench"])
        if not _executable(bench):
            raise BootstrapError(f"已有 llama-bench 不可执行：{bench}")
        log(f"复用已有 llama-bench：{bench}")
        return str(bench)
    dest = Path(info["dir"])
    sources: list[Path] = []
    cache_dir = ROOT / ".tools" / "downloads"
    for item in info["files"]:
        bundle = item.get("bundle")
        if bundle and Path(bundle).is_file():
            path = Path(bundle)
            log(f"使用离线包 {path.name}")
        else:
            path = cache_dir / item["name"]
            if path.is_file() and _sha256_file(path) == item["sha256"]:
                log(f"复用已下载的 {path.name}")
            else:
                if args.offline:
                    raise BootstrapError(f"离线模式缺少 {item['name']}")
                path = download_file(item["url"], path, expected_size=item["size"],
                                     expected_sha=item["sha256"], log=log)
        if path.stat().st_size != item["size"]:
            raise BootstrapError(f"{path.name} 大小不符：期望 {item['size']}，实际 {path.stat().st_size}")
        if _sha256_file(path) != item["sha256"]:
            raise BootstrapError(f"{path.name} 的 SHA-256 与内置清单不符；请重新下载或检查 --from 目录。")
        sources.append(path)
    log(f"解压 llama.cpp {LLAMA_VERSION} 到 {dest} ...")
    extract_llama_archives(sources, dest)
    bench = dest / "llama-bench"
    check = _run([str(bench), "--version"], timeout=20)
    if check is None or check.returncode != 0:
        raise BootstrapError(
            f"llama-bench 无法启动：{_tail((check.stderr or check.stdout) if check else '')}\n"
            "请确认 CPU 架构与系统库兼容（当前只内置 x86_64 Ubuntu 构建）。"
        )
    version_line = next((line.strip() for line in (check.stdout + "\n" + check.stderr).splitlines()
                         if line.strip().startswith("version:")), "")
    log(f"llama-bench 就绪：{bench}（{version_line or '版本检查通过'}）")
    return str(bench)


def ensure_probe(plan: dict, det: dict, log) -> str:
    try:
        from .capabilities import ensure_probe_binary, probe_binary
    except Exception as exc:  # pragma: no cover - defensive
        log(f"警告：无法加载探针模块：{exc}")
        return "unavailable"
    probe = ensure_probe_binary(ROOT)
    if probe is not None and _executable(probe):
        log(f"原生探针可用：{probe}")
        return "native-c++"
    log("警告：未能构建原生探针（缺少编译器？），profiler 将使用 NumPy 回退。")
    return "numpy-fallback"


def run_cli(python: str, output: Path, cli_args: list[str], *, timeout: float = 240,
            bench: str | None = None) -> dict:
    cmd = [python, "-m", "backend.cli", "--json", "--output", str(output)]
    if bench:
        cmd += ["--bench", str(bench)]
    cmd += list(cli_args)
    try:
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise BootstrapError(f"自检命令超时（{timeout:.0f}s）：{' '.join(cli_args)}") from exc
    except OSError as exc:
        raise BootstrapError(f"无法运行自检命令：{exc}") from exc
    if res.returncode != 0:
        raise BootstrapError(f"自检命令失败（{' '.join(cli_args)}）：\n{_tail(res.stderr or res.stdout)}")
    try:
        return json.loads(res.stdout)
    except ValueError as exc:
        raise BootstrapError(f"自检输出不是 JSON（{' '.join(cli_args)}）：\n{_tail(res.stdout)}") from exc


def verify(plan: dict, det: dict, python: str, args, output: Path, log, bench: str | None = None) -> dict:
    checks: dict = {}
    log("自检：doctor ...")
    doctor = run_cli(python, output, ["doctor"], timeout=180, bench=bench)
    caps = doctor.get("capabilities") or {}
    if not caps.get("exists") or not caps.get("bench_path"):
        raise BootstrapError("doctor 未找到可用的 llama-bench；请检查 .tools/ 或 INFERLAB_BENCH。")
    if bench and Path(caps["bench_path"]).resolve() != Path(bench).resolve():
        raise BootstrapError(
            f"自检用到了另一个 llama-bench：{caps['bench_path']}（本次安装的是 {bench}）。"
            "请检查 INFERLAB_BENCH 或 .tools/ 中的旧构建后重试。"
        )
    checks["doctor"] = {
        "bench": caps.get("bench_path"),
        "gpu_devices": caps.get("gpu_devices") or [],
        "native_probe": (caps.get("native_probe") or {}).get("engine"),
    }
    backend = plan["backend"]
    if backend != "cpu" and not checks["doctor"]["gpu_devices"]:
        raise BootstrapError(
            f"已安装 {backend} 版 llama-bench，但 --list-devices 没有列出 GPU 设备。\n"
            "请检查显卡驱动 / Vulkan loader，或改用 --backend cpu 后重跑。"
        )

    log("自检：recommend ...")
    rec = run_cli(python, output, ["recommend", "--device", "cpu" if backend == "cpu" else "auto"],
                  timeout=180, bench=bench)
    hp = rec.get("hardware_profile") or {}
    if not hp.get("backend_ready"):
        raise BootstrapError(hp.get("backend_action") or "推荐模块报告推理后端未就绪。")
    workload = rec.get("recommended_workload") or {}
    device = workload.get("device") or "cpu"
    if backend != "cpu" and hp.get("mode") != "gpu":
        log(f"提示：已安装 {backend} 版后端，但推荐器选择了 CPU 设备（{hp.get('device_name')}）。")
    checks["recommend"] = {
        "tier": hp.get("tier_label"), "mode": hp.get("mode"),
        "device": device, "primary": (rec.get("primary") or {}).get("id"),
        "smoke": (rec.get("smoke") or {}).get("id"),
    }

    log("自检：fit 预览 ...")
    preview_args = ["fit", "--preview"]
    if plan.get("model"):
        preview_args += ["--models", plan["model"]["path"]]
    if device != "cpu":
        preview_args += ["--device", device]
    preview = run_cli(python, output, preview_args, timeout=180, bench=bench)
    candidates = preview.get("candidates") or []
    if not candidates:
        raise BootstrapError("fit --preview 没有返回候选结果。")
    if plan.get("model"):
        row = next((c for c in candidates if c.get("path") == plan["model"]["path"]), None)
        if row is None:
            raise BootstrapError("fit --preview 结果里没有刚指定的模型。")
        if row.get("error"):
            raise BootstrapError(f"模型预览失败：{row['error']}")
    checks["fit_preview"] = {"candidates": len(candidates), "status": "ok"}

    if plan.get("profile"):
        log("自检：硬件微基准（quick）...")
        profile = run_cli(python, output, ["profile", "--mode", "quick"], timeout=600, bench=bench)
        checks["profile"] = {"id": profile.get("id"), "engine": profile.get("engine"),
                             "summary": profile.get("summary")}

    if plan.get("smoke"):
        model = plan["model"]["path"]
        log("自检：模型快速实测（32/8 tokens，1 次）...")
        smoke_args = ["fit", "--models", model, "--device", device, "--prompt", "32", "--generation", "8",
                      "--repeats", "1", "--timeout", "300"]
        report = run_cli(python, output, smoke_args, timeout=600, bench=bench)
        rows = report.get("rows") or []
        bad = [r for r in rows if r.get("status") != "completed"]
        if report.get("status") != "completed" or bad:
            detail = bad[0].get("error") if bad else report.get("error")
            raise BootstrapError(f"冒烟实测未通过：{detail}")
        row = rows[0]
        checks["smoke"] = {
            "status": "ok", "id": report.get("id"), "device": row.get("actual_device"),
            "prefill_tps": (row.get("prefill") or {}).get("median"),
            "decode_tps": (row.get("decode") or {}).get("median"),
            "verified": row.get("verified"),
        }
    return checks


# ---------------------------------------------------------------------------
# Report / CLI
# ---------------------------------------------------------------------------

def _next_steps(plan: dict, det: dict, output: Path, device: str | None = None) -> list[str]:
    model = (plan.get("model") or {}).get("path")
    steps = ["./inferlab.sh doctor", "./inferlab.sh recommend"]
    if model:
        preview = f"./inferlab.sh fit --preview --models {model}"
        if device and device != "cpu":
            preview += f" --device {device}"
        steps.append(preview)
    else:
        steps.append("./inferlab.sh fit --preview")
    steps.append("./inferlab.sh autopilot --include-smoke --publish")
    if det.get("frontend_built"):
        steps.append("./start-server.sh --port 8765")
    else:
        steps.append("# 网页界面：npm --prefix frontend ci && npm run build，然后 ./start-server.sh --port 8765")
    steps.append("# 远程访问优先用 SSH 隧道：ssh -L 8765:127.0.0.1:8765 user@host；"
                 "仅可信网络才用 ./start-server.sh --host 0.0.0.0 --allow-remote")
    return steps


def _machine_summary(det: dict, plan: dict, bench: str | None) -> dict:
    hw = det.get("hw") or {}
    return {
        "hostname": det.get("hostname"),
        "platform": det.get("platform"),
        "cpu": hw.get("cpu"),
        "physical_cores": hw.get("physical_cores"),
        "logical_threads": hw.get("logical_threads"),
        "memory_bytes": hw.get("memory_bytes"),
        "gpus": hw.get("gpus"),
        "nvidia": det.get("nvidia"),
        "vulkan_loader": det.get("vulkan_loader"),
        "backend": plan.get("backend") if plan else None,
        "llama_version": LLAMA_VERSION,
        "bench": bench,
        "python": (plan.get("python") or {}).get("target") if plan else None,
    }


def render_plan(det: dict, plan: dict) -> str:
    lines = ["=== InferLab Bootstrap 计划 ==="]
    plat = det.get("platform") or {}
    hw = det.get("hw") or {}
    lines.append(f"系统    : {plat.get('pretty')} / {plat.get('arch')}")
    if hw:
        lines.append(f"CPU     : {hw.get('cpu') or '未知'}（{hw.get('physical_cores') or '?'} 核 / {hw.get('logical_threads') or '?'} 线程）")
        gpus = hw.get("gpus") or []
        lines.append("GPU     : " + ("、".join(g.get("name", "?") for g in gpus) if gpus else "未检测到"))
    nv = det.get("nvidia") or {}
    if nv:
        lines.append(f"NVIDIA  : 驱动 {nv.get('driver') or '未知'}，CUDA {nv.get('cuda') or '未知'}")
    lines.append(f"后端    : {plan.get('backend') or '仅 Python 依赖'}")
    py = plan.get("python") or {}
    if py:
        if py.get("install") == "skip":
            lines.append(f"Python  : 复用 {py.get('mode')}（依赖已满足）")
        else:
            src = "离线 wheels" if py.get("install") == "wheels" else "pip（在线）"
            lines.append(f"Python  : 创建 .venv 并用 {src} 安装依赖")
    sysinfo = plan.get("system") or {}
    if sysinfo.get("packages"):
        lines.append(f"系统包  : {', '.join(sysinfo['packages'])}（{sysinfo.get('manager')}）")
    llama = plan.get("llama") or {}
    if llama:
        action = {"existing": "复用已有安装", "existing-env": "使用 INFERLAB_BENCH",
                  "bundle": "使用离线包", "download": "在线下载"}.get(llama.get("action"), llama.get("action"))
        lines.append(f"llama.cpp: {action} -> {llama.get('dir')}")
        for item in llama.get("files") or []:
            lines.append(f"           {item['name']}（{item['size'] / 2**20:.1f} MiB）")
    model = plan.get("model")
    lines.append(f"模型    : {model['path'] if model else '不指定（稍后用 autopilot/download 拉取）'}")
    lines.append(f"自检    : doctor / recommend / fit preview" + (" / profile" if plan.get("profile") else "") + (" / 冒烟实测" if plan.get("smoke") else ""))
    for warning in plan.get("warnings") or []:
        lines.append(f"提示    : {warning}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inferlab bootstrap", description="InferLab Linux 服务器一键部署与自检")
    parser.add_argument("--backend", choices=("auto", "cpu", "vulkan", "cuda", "cuda-12.8", "cuda-13.5"),
                        default="auto", help="llama.cpp 后端，默认 auto（按 NVIDIA 驱动/Vulkan 自动选择）")
    parser.add_argument("--dry-run", action="store_true", help="只输出探测结果与安装计划，不改动文件")
    parser.add_argument("--json", action="store_true", help="输出 JSON（进度信息走 stderr）")
    parser.add_argument("--offline", action="store_true", help="禁止网络访问，只使用 --from 离线包或已有安装")
    parser.add_argument("--from", dest="from_dir", type=Path, default=None, metavar="DIR",
                        help="离线包目录：含 wheels/（Python wheel）和 llama.cpp tar.gz 包")
    parser.add_argument("--github-mirror", default=os.environ.get("INFERLAB_GITHUB_MIRROR"),
                        help="GitHub 下载镜像前缀（替换 https://github.com），默认读 INFERLAB_GITHUB_MIRROR")
    parser.add_argument("--model", default=None, help="本地 GGUF 路径，用于预览与 --smoke 实测")
    parser.add_argument("--smoke", action="store_true", help="用 --model 跑一次 32/8 token 快速实测")
    parser.add_argument("--profile", action="store_true", help="自检时同时运行硬件微基准（quick）")
    parser.add_argument("--deps-only", action="store_true", help="只准备 .venv / Python 依赖（供 inferlab.sh 自动调用）")
    parser.add_argument("--quiet", action="store_true", help="安静模式，只输出错误")
    parser.add_argument("--llama-version", default=LLAMA_VERSION, help=f"llama.cpp 版本，当前内置清单为 {LLAMA_VERSION}")
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="结果根目录，默认 results")
    return parser


def _make_logger(args):
    def log(message: str) -> None:
        if args.quiet or (args.json and not message.lower().startswith(("错误", "error"))):
            return
        print(message, file=sys.stderr if args.json else sys.stdout, flush=True)
    return log


def _write_report(output: Path, det: dict, payload: dict) -> Path | None:
    try:
        folder = output / "bootstrap"
        folder.mkdir(parents=True, exist_ok=True)
        host = re.sub(r"[^A-Za-z0-9_.-]+", "-", det.get("hostname") or "host")
        path = folder / f"{host}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        try:
            (folder / "latest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
        return path
    except OSError:
        return None


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    log = _make_logger(args)
    output = Path(args.output).expanduser().resolve()
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    det: dict | None = None
    plan: dict | None = None
    steps: list[dict] = []
    try:
        det = detect(deps_only=args.deps_only)
        plan = build_plan(det, args)
        if args.dry_run:
            if args.json:
                print(json.dumps({"schema": 1, "status": "dry-run", "started": started,
                                  "detected": det, "plan": plan}, indent=2, ensure_ascii=False))
            else:
                print(render_plan(det, plan))
            return 0

        if args.deps_only:
            log("准备 Python 环境 ...")
            target = ensure_python(plan, det, args, log)
            if args.json:
                print(json.dumps({"status": "ok", "python": target}, ensure_ascii=False))
            return 0

        log(render_plan(det, plan))
        steps += install_system(det, plan, log)
        log("准备 Python 环境 ...")
        python = ensure_python(plan, det, args, log)
        if python:
            steps.append({"step": "python", "status": "done", "target": python,
                          "source": plan["python"].get("install")})
        probe_engine = ensure_probe(plan, det, log)
        steps.append({"step": "probe", "status": "done", "engine": probe_engine})
        bench = ensure_llama(plan, args, log)
        steps.append({"step": "llama", "status": "done", "bench": bench})
        checks = verify(plan, det, python, args, output, log, bench)
        steps.append({"step": "verify", "status": "done"})
        status = "ready"
        error = None
        device = (checks.get("recommend") or {}).get("device")
        result = {
            "schema": 1,
            "status": status,
            "started": started,
            "ended": datetime.now().astimezone().isoformat(timespec="seconds"),
            "machine": _machine_summary(det, plan, bench),
            "plan": {"backend": plan.get("backend"), "llama_version": LLAMA_VERSION,
                     "model": plan.get("model"), "warnings": plan.get("warnings")},
            "steps": steps,
            "checks": checks,
            "error": error,
            "next": _next_steps(plan, det, output, device),
        }
        report_path = _write_report(output, det, result)
        result["report"] = str(report_path) if report_path else None
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print("\n=== 就绪 ===")
            print(f"后端        : {plan.get('backend')}（llama.cpp {LLAMA_VERSION}）")
            print(f"llama-bench : {bench}")
            print(f"Python      : {python}")
            print(f"探针        : {probe_engine}")
            for warning in plan.get("warnings") or []:
                print(f"提示        : {warning}")
            print("自检        : doctor ✓  recommend ✓  fit 预览 ✓" +
                  ("  profile ✓" if checks.get("profile") else "") +
                  ("  冒烟 ✓" if checks.get("smoke") else ""))
            if checks.get("smoke"):
                smoke = checks["smoke"]
                print(f"实测        : prefill {smoke['prefill_tps']:.1f} t/s · decode {smoke['decode_tps']:.2f} t/s（{smoke['device']}）")
            for step in result["next"]:
                print(f"下一步      : {step}")
            if report_path:
                print(f"报告        : {report_path}")
        return 0
    except BootstrapError as exc:
        return _fail(args, det, plan, steps, output, started, str(exc), log)
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        return 130
    except Exception as exc:  # keep unexpected failures actionable
        return _fail(args, det, plan, steps, output, started, f"{type(exc).__name__}: {exc}", log)


def _fail(args, det, plan, steps, output, started, message, log) -> int:
    if args.json:
        payload = {"schema": 1, "status": "failed", "started": started,
                   "ended": datetime.now().astimezone().isoformat(timespec="seconds"),
                   "machine": _machine_summary(det or {}, plan or {}, None),
                   "steps": steps, "error": message}
        path = _write_report(output, det or {}, payload) if det else None
        if path:
            payload["report"] = str(path)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if det and plan and plan.get("mode") == "bootstrap" and not args.quiet:
            log(render_plan(det, plan))
        print(f"错误：{message}", file=sys.stderr)
        if det:
            path = _write_report(output, det, {"schema": 1, "status": "failed", "started": started,
                                               "ended": datetime.now().astimezone().isoformat(timespec="seconds"),
                                               "machine": _machine_summary(det, plan or {}, None),
                                               "steps": steps, "error": message})
            if path:
                print(f"失败报告：{path}", file=sys.stderr)
    return 1 if message else 0


if __name__ == "__main__":
    raise SystemExit(main())
