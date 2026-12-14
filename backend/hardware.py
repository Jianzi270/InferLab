"""Local hardware inventory. GPU presence does not change the CPU benchmark."""

import ctypes as ct
import os
import platform
import subprocess
from uuid import UUID

from .runtime import environment


class _AdapterDesc(ct.Structure):
    """DXGI_ADAPTER_DESC1 from the Windows SDK (dxgi.h)."""

    _fields_ = [
        ("description", ct.c_wchar * 128),
        ("pci_ids", ct.c_uint * 4),
        ("dedicated_video", ct.c_size_t),
        ("dedicated_system", ct.c_size_t),
        ("shared_system", ct.c_size_t),
        ("luid", ct.c_uint * 2),
        ("flags", ct.c_uint),
    ]


def _adapter_info(desc):
    if desc.flags & 2 or not desc.description.strip():  # DXGI_ADAPTER_FLAG_SOFTWARE
        return None
    # A shared system memory budget is not dedicated VRAM, especially on iGPUs.
    return {"name": desc.description.strip(), "vram_bytes": desc.dedicated_video or None,
            "source": "DXGI"}


def _dxgi():
    """Enumerate all hardware adapters, including those without a display."""
    if os.name != "nt":
        return []

    factory = ct.c_void_p()
    iid = UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le  # IDXGIFactory1
    dxgi = ct.WinDLL("dxgi.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    create = dxgi.CreateDXGIFactory1
    create.argtypes = (ct.c_void_p, ct.POINTER(ct.c_void_p))
    create.restype = ct.c_long
    if create(iid, ct.byref(factory)) < 0:
        return []

    # COM method slots in IDXGIFactory1Vtbl / IDXGIAdapter1Vtbl from dxgi.h.
    release = ct.WINFUNCTYPE(ct.c_ulong)(2, "Release")
    enum = ct.WINFUNCTYPE(ct.c_long, ct.c_uint, ct.POINTER(ct.c_void_p))(12, "EnumAdapters1")
    describe = ct.WINFUNCTYPE(ct.c_long, ct.POINTER(_AdapterDesc))(10, "GetDesc1")
    gpus = []
    try:
        index = 0
        adapter = ct.c_void_p()
        while enum(factory, index, ct.byref(adapter)) >= 0:
            try:
                desc = _AdapterDesc()
                if describe(adapter, ct.byref(desc)) >= 0:
                    gpu = _adapter_info(desc)
                    if gpu:
                        gpus.append(gpu)
            finally:
                release(adapter)
            index += 1
    finally:
        release(factory)
    return gpus


def _nvidia():
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        stderr=subprocess.DEVNULL, timeout=3, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    devices = []
    for line in raw.splitlines():
        name, _, mib = line.rpartition(",")
        if name.strip():
            size = int(mib) * 2**20 if mib.strip().isdigit() else None
            devices.append({"name": name.strip(), "vram_bytes": size or None, "source": "nvidia-smi"})
    return devices


def _gpus():
    try:
        adapters = _dxgi()
    except (OSError, AttributeError):
        adapters = []
    if adapters and not any("nvidia" in gpu["name"].casefold() for gpu in adapters):
        return adapters

    # DXGI may exclude a driver reservation. Prefer the driver's total for
    # matching NVIDIA devices without dropping Intel/AMD devices on hybrid PCs.
    try:
        driver = _nvidia()
    except (OSError, subprocess.SubprocessError):
        return adapters
    if not adapters:
        return driver
    for gpu in adapters:
        matches = [d for d in driver if d["name"].casefold() == gpu["name"].casefold()]
        sizes = {d["vram_bytes"] for d in matches}
        if len(sizes) == 1 and None not in sizes:
            gpu.update(matches[0])
    return adapters


def snapshot() -> dict:
    return {**environment(), "machine": platform.machine(), "gpus": _gpus()}
