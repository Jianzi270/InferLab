"""Auto-detect llama.cpp backend capabilities (CPU ISA DLLs, CUDA/Vulkan GPU offload)."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _is_windows() -> bool:
    """True on Windows; both checks agree on real systems and keep Linux mocks working."""
    return os.name == "nt" and platform.system() == "Windows"


def probe_binary(root: Path = ROOT) -> Path | None:
    name = "inferlab_probe.exe" if os.name == "nt" else "inferlab_probe"
    candidate = root / "core" / "bin" / name
    return candidate if candidate.is_file() else None


def ensure_probe_binary(root: Path = ROOT) -> Path | None:
    """Return compiled native probe binary, building it on-demand if a C++ compiler exists."""
    src = root / "core" / "inferlab_probe.cpp"
    name = "inferlab_probe.exe" if os.name == "nt" else "inferlab_probe"
    out = root / "core" / "bin" / name
    if out.is_file() and (not src.is_file() or out.stat().st_mtime >= src.stat().st_mtime):
        return out
    if not src.is_file():
        return out if out.is_file() else None
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        return out if out.is_file() else None
    out.parent.mkdir(parents=True, exist_ok=True)
    flags = [compiler, "-O3", "-std=c++17", "-fopenmp"]
    if os.name == "nt":
        flags.extend(["-static", str(src), "-ladvapi32", "-o", str(out)])
    else:
        flags.extend([str(src), "-o", str(out)])
    try:
        res = subprocess.run(
            flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=60, creationflags=_NO_WINDOW,
        )
        if res.returncode == 0 and out.is_file():
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return out if out.is_file() else None


def discover_bench_builds(root: Path = ROOT) -> list[dict]:
    """Find all llama-bench builds under .tools/ and classify CPU vs GPU backends."""
    name = "llama-bench.exe" if os.name == "nt" else "llama-bench"
    tools_dir = root / ".tools"
    if not tools_dir.is_dir():
        return []
    builds = []
    for exe in sorted(tools_dir.glob(f"*/{name}")):
        folder = exe.parent
        sibling_names = {p.name.lower() for p in folder.iterdir() if p.is_file()}
        has_cuda = any("ggml-cuda" in s or "cublas" in s for s in sibling_names)
        has_vulkan = any("ggml-vulkan" in s for s in sibling_names)
        has_sycl = any("ggml-sycl" in s for s in sibling_names)
        has_hip = any("ggml-hip" in s for s in sibling_names)
        kind = []
        if has_cuda:
            kind.append("CUDA")
        if has_vulkan:
            kind.append("Vulkan")
        if has_sycl:
            kind.append("SYCL")
        if has_hip:
            kind.append("ROCm")
        kind.append("CPU")
        builds.append({
            "label": folder.name,
            "path": str(exe.resolve()),
            "backends": kind,
            "gpu_capable": has_cuda or has_vulkan or has_sycl or has_hip,
        })
    return builds


def _run_quick(argv: list[str], timeout: float = 6.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            argv, stdin=subprocess.DEVNULL, capture_output=True,
            timeout=timeout, creationflags=_NO_WINDOW,
        )
        return (
            proc.returncode,
            proc.stdout.decode("utf-8", errors="replace"),
            proc.stderr.decode("utf-8", errors="replace"),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, "", str(exc)


def inspect_bench_capabilities(bench: Path | None, root: Path = ROOT, gpus: list[dict] | None = None) -> dict:
    """Inspect active llama-bench binary for CPU ISA backend, GPU devices, and flags."""
    builds = discover_bench_builds(root)
    native_probe = probe_binary(root)
    result = {
        "bench_path": str(bench) if bench and bench.is_file() else None,
        "exists": bool(bench and bench.is_file()),
        "loaded_backends": [],
        "active_cpu_dll": None,
        "gpu_devices": [],
        "gpu_offload_supported": False,
        "supported_flags": {},
        "available_builds": builds,
        "native_probe": {
            "available": native_probe is not None,
            "engine": "native-c++" if native_probe else "numpy-fallback",
        },
        "gpu_hint": None,
    }
    if not bench or not bench.is_file():
        return result

    # 1. Probe --list-devices
    code, out_dev, err_dev = _run_quick([str(bench), "--list-devices"])
    combined = out_dev + "\n" + err_dev
    loaded = []
    for match in re.finditer(r"load_backend:\s+loaded\s+(\S+)\s+backend\s+from\s+(.+)", combined):
        bname = match.group(1).strip()
        bpath = match.group(2).strip()
        dll_name = Path(bpath).name
        if bname not in loaded:
            loaded.append(bname)
        if bname.upper() == "CPU":
            result["active_cpu_dll"] = dll_name
    result["loaded_backends"] = loaded

    devices = []
    in_devices = False
    for line in (err_dev + "\n" + out_dev).splitlines():
        s = line.strip()
        if s.lower().startswith("available devices:"):
            in_devices = True
            continue
        if in_devices:
            if not s or s.lower() == "(none)" or s.startswith("load_backend:"):
                continue
            if code == 0 and re.match(r"^[\w.-]+:\s+.+", s) and not s.startswith("ggml_"):
                devices.append(s)
    result["gpu_devices"] = devices

    result["gpu_offload_supported"] = bool(devices)

    # 2. Probe --help flags
    _, out_help, err_help = _run_quick([str(bench), "--help"])
    help_text = out_help + "\n" + err_help
    flags = set(re.findall(r"(?<!\S)-[\w-]+(?=[,\s]|$)", help_text))
    result["supported_flags"] = {
        "ngl": "-ngl" in flags,
        "batch": "-b" in flags,
        "ubatch": "-ub" in flags,
        "depth": "-d" in flags,
        "cache_type_k": "-ctk" in flags,
        "cache_type_v": "-ctv" in flags,
        "flash_attn": "-fa" in flags,
        "device": "-dev" in flags,
        "combined": "-pg" in flags,
        "verbose": "-v" in flags,
        "no_warmup": "--no-warmup" in flags,
        "json_output": bool(re.search(r"(?m)(?<!\S)-o[,\s][^\n]*\bjson\b", help_text)),
    }

    # 3. Actionable GPU hint when hardware has a discrete GPU but llama-bench is CPU-only
    discrete = [g for g in (gpus or []) if g.get("vram_bytes") and g["vram_bytes"] >= 2 * 2**30]
    if discrete and not result["gpu_offload_supported"]:
        g = discrete[0]
        vram_gib = g["vram_bytes"] / 2**30
        windows = _is_windows()
        package_os = "Windows" if windows else "Linux"
        bench_name = "llama-bench.exe" if windows else "llama-bench"
        result["gpu_hint"] = (
            f"检测到独立显卡 {g['name']}（{vram_gib:.1f} GiB 显存），当前 llama-bench 为 CPU 版。"
            f"如需测试 GPU 卸载（-ngl），将 llama.cpp 的 {package_os} CUDA 或 Vulkan 发布包解压到 .tools/ "
            f"并通过 INFERLAB_BENCH 指向对应 {bench_name} 后重启即可自动解锁。"
        )
    elif result["gpu_offload_supported"]:
        result["gpu_hint"] = (
            f"已检测到 GPU 加速后端（{', '.join(devices or loaded)}），支持 GPU 卸载层数（-ngl）调优。"
        )
    return result
