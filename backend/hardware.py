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
_MEMORY_TYPE_NAMES = frozenset(_SMBIOS_MEM_TYPE.values())
_MEMORY_SIZE_UNITS = {"KB": 2**10, "MB": 2**20, "GB": 2**30, "TB": 2**40}
_LSPCI_GPU_CLASSES = ("VGA compatible controller", "3D controller", "Display controller")
_LSPCI_GPU_PATTERN = re.compile(
    r"^(?:\S+\s+)?(?:" + "|".join(map(re.escape, _LSPCI_GPU_CLASSES)) +
    r")(?:\s*\[[0-9a-fA-F]{4}\])?\s*:\s*(.+)$",
    re.IGNORECASE,
)


def _is_windows() -> bool:
    """True on Windows; both checks agree on real systems and keep Linux mocks working."""
    return os.name == "nt" and platform.system() == "Windows"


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
    if not _is_windows():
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


def _parse_lspci_gpus(text) -> list[dict]:
    """Extract VGA/3D/display controllers from plain ``lspci`` output."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if not isinstance(text, str):
        return []
    gpus = []
    for raw_line in text.splitlines():
        match = _LSPCI_GPU_PATTERN.match(raw_line.strip())
        if not match:
            continue
        # PCI revisions such as "(rev a1)" are noise for a device display name.
        name = re.sub(r"\s*\(rev [0-9a-fA-F]+\)\s*$", "", match.group(1)).strip()
        if name:
            gpus.append({"name": name, "vram_bytes": None, "source": "lspci"})
    return gpus


def _lspci() -> list[dict]:
    """Linux fallback for AMD/Intel GPUs when neither DXGI nor nvidia-smi answered."""
    if _is_windows():
        return []
    try:
        raw = subprocess.check_output(
            ["lspci"], stderr=subprocess.DEVNULL, timeout=3,
            encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return _parse_lspci_gpus(raw)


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
        driver = []
    if not adapters:
        if driver:
            return driver
        # Neither DXGI nor nvidia-smi answered; lspci still sees AMD/Intel cards.
        return _lspci()
    if not driver:
        return adapters
    for gpu in adapters:
        matches = [d for d in driver if d["name"].casefold() == gpu["name"].casefold()]
        sizes = {d["vram_bytes"] for d in matches}
        if len(sizes) == 1 and None not in sizes:
            gpu.update(matches[0])
    return adapters


def _memory_capacity_bytes(value: str) -> int | None:
    """Parse a dmidecode ``Size`` value: "16 GB", "16384 MB", "No Module Installed"."""
    match = re.match(r"(\d+(?:\.\d+)?)\s*(KB|MB|GB|TB)\b", (value or "").strip(), re.IGNORECASE)
    if not match:
        return None
    size = round(float(match.group(1)) * _MEMORY_SIZE_UNITS[match.group(2).upper()])
    return int(size) if size > 0 else None


def _memory_speed_mts(value: str) -> int | None:
    """Parse a dmidecode speed value such as "4800 MT/s"; "Unknown" yields None."""
    match = re.search(r"(\d+)\s*(?:MT/s|MHz)", value or "", re.IGNORECASE)
    if not match:
        return None
    speed = int(match.group(1))
    return speed if 0 < speed < 65535 else None


def _memory_data_width_bits(value: str) -> int | None:
    """Parse a dmidecode ``Data Width`` value such as "64 bits"."""
    match = re.search(r"(\d+)\s*bits?\b", value or "", re.IGNORECASE)
    if not match:
        return None
    width = int(match.group(1))
    return width if width in (8, 16, 32, 64, 128) else None


def _memory_type_name(value: str) -> str | None:
    """Normalize a dmidecode ``Type`` value; unknown/other types yield None."""
    parts = (value or "").split()
    if not parts:
        return None
    name = parts[0].upper()
    return name if name in _MEMORY_TYPE_NAMES else None


def _dmidecode_module(fields: dict[str, str]) -> dict | None:
    capacity = _memory_capacity_bytes(fields.get("size", ""))
    if not capacity:
        return None  # "No Module Installed", "0 MB", or an unreadable size
    speed = (
        _memory_speed_mts(fields.get("configured memory speed", ""))
        or _memory_speed_mts(fields.get("configured clock speed", ""))
        or _memory_speed_mts(fields.get("speed", ""))
    )
    return {
        "manufacturer": (fields.get("manufacturer") or "").strip() or None,
        "capacity_bytes": capacity,
        "speed_mts": speed,
        "type": _memory_type_name(fields.get("type", "")),
        "data_width_bits": _memory_data_width_bits(fields.get("data width", "")),
        "locator": (fields.get("locator") or "").strip() or None,
    }


def _parse_dmidecode_memory(text) -> list[dict]:
    """Parse type-17 ``Memory Device`` records from ``dmidecode -t memory`` output."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if not isinstance(text, str):
        return []
    modules = []
    fields = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("Handle "):
            if fields is not None:
                module = _dmidecode_module(fields)
                if module:
                    modules.append(module)
                fields = None
            continue
        if line == "Memory Device":
            if fields is not None:
                module = _dmidecode_module(fields)
                if module:
                    modules.append(module)
            fields = {}
            continue
        if fields is None or ":" not in line:
            continue
        key, _, value = line.partition(":")
        fields[key.strip().lower()] = value.strip()
    if fields is not None:
        module = _dmidecode_module(fields)
        if module:
            modules.append(module)
    return modules


def _linux_memory_modules() -> list[dict]:
    """Read DIMM inventory from dmidecode. Requires root; silently returns [] otherwise."""
    try:
        raw = subprocess.check_output(
            ["dmidecode", "-t", "memory"],
            stderr=subprocess.DEVNULL, timeout=5, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return _parse_dmidecode_memory(raw)


def _memory_modules() -> list[dict]:
    """Query physical DRAM DIMM speed, type, and width (Windows CIM, Linux dmidecode)."""
    if not _is_windows():
        return _linux_memory_modules()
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
