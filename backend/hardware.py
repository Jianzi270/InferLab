"""Local hardware inventory. GPU presence does not change the CPU benchmark."""

import ctypes as ct
import json
import os
import platform
import re
import subprocess
from pathlib import Path
from uuid import UUID

from .capabilities import probe_binary
from .runtime import environment

_SMBIOS_MEM_TYPE = {
    20: "DDR",
    21: "DDR2",
    24: "DDR3",
    26: "DDR4",
    27: "LPDDR",
    28: "LPDDR2",
    29: "LPDDR3",
    30: "LPDDR4",
    34: "DDR5",
    35: "LPDDR5",
}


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


def _memory_modules() -> list[dict]:
    """Query physical DRAM DIMM speed, type, and width via Windows CIM (no serials)."""
    if os.name != "nt":
        return []
    ps = (
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
        "Get-CimInstance Win32_PhysicalMemory | "
        "Select-Object Manufacturer,Capacity,Speed,ConfiguredClockSpeed,"
        "SMBIOSMemoryType,DataWidth,DeviceLocator | ConvertTo-Json -Compress"
    )
    try:
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            stderr=subprocess.DEVNULL, timeout=5, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return []
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except ValueError:
        return []
    rows = parsed if isinstance(parsed, list) else [parsed]
    modules = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        cap = row.get("Capacity")
        speed = next((v for v in (row.get("ConfiguredClockSpeed"), row.get("Speed"))
                      if type(v) is int and 0 < v < 65535), None)
        smbios_type = row.get("SMBIOSMemoryType")
        width = row.get("DataWidth")
        modules.append({
            "manufacturer": str(row.get("Manufacturer") or "").strip() or None,
            "capacity_bytes": cap if type(cap) is int and cap > 0 else None,
            "speed_mts": speed,
            "type": _SMBIOS_MEM_TYPE.get(smbios_type) if isinstance(smbios_type, int) else None,
            "data_width_bits": width if width in (8, 16, 32, 64, 128) else None,
            "locator": str(row.get("DeviceLocator") or "").strip() or None,
        })
    return modules


def summarize_memory_spec(modules: list[dict]) -> dict | None:
    """Estimate a bus ceiling. SMBIOS does not report active interleaving."""
    if not modules or any(type(m.get("speed_mts")) is not int or not 0 < m["speed_mts"] < 65535
                          for m in modules):
        return None
    widths = {m.get("data_width_bits") for m in modules}
    if len(widths) != 1 or not widths.issubset({8, 16, 32, 64, 128}):
        return None
    bus_bits = widths.pop()
    speed_mts = min(m["speed_mts"] for m in modules)
    mem_type = next((m["type"] for m in modules if m.get("type")), "DRAM")
    # Multiple DIMMs per channel share a data bus. Include controller number
    # because firmware can call the first channel of *each* controller "A".
    buses = []
    for module in modules:
        locator = (module.get("locator") or "").upper()
        channel = re.search(r"CHANNEL[\s_-]*([A-Z0-9]+(?:/[A-Z0-9]+)*)", locator)
        controller = re.search(r"CONTROLLER[\s_-]*(\d+)", locator)
        if not channel:
            break
        buses.append((controller[1] if controller else "", channel[1]))
    if len(buses) == len(modules):
        channels = len(set(buses))
        basis = "按插槽通道标识估算"
    elif len(modules) <= 2 or bus_bits < 64:
        channels = len(modules)
        basis = "假设各模块独占总线"
    else:
        # Quad-channel and two DIMMs per channel cannot be distinguished.
        return None
    theoretical_gbs = round(speed_mts * (bus_bits // 8) * channels / 1000.0, 2)
    formula = f"{speed_mts} MT/s × {bus_bits // 8} B × {channels} 通道 ≈ {theoretical_gbs} GB/s（{basis}）"
    return {
        "type": mem_type,
        "speed_mts": speed_mts,
        "dimm_count": len(modules),
        "channels": channels,
        "channels_estimated": True,
        "data_width_bits": bus_bits,
        "theoretical_bandwidth_gbs": theoretical_gbs,
        "formula": formula,
        "modules": modules,
    }


def _probe_static_info(root: Path | None = None) -> dict:
    """Query fast CPUID SIMD flags, cache hierarchy, and hybrid topology from native probe."""
    exe = probe_binary(root) if root else probe_binary()
    if not exe:
        return {}
    try:
        raw = subprocess.check_output(
            [str(exe), "--info"],
            stderr=subprocess.DEVNULL, timeout=4, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        data = json.loads(raw)
        if isinstance(data, dict):
            return {
                "simd": data.get("simd"),
                "topology": data.get("topology"),
            }
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return {}


def snapshot() -> dict:
    base = {**environment(), "machine": platform.machine(), "gpus": _gpus()}
    mem_spec = summarize_memory_spec(_memory_modules())
    if mem_spec:
        base["memory_spec"] = mem_spec
    probe = _probe_static_info()
    if probe.get("simd"):
        base["simd"] = probe["simd"]
    if probe.get("topology"):
        base["topology"] = probe["topology"]
    return base
