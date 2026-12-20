"""Read-only NVIDIA monitoring. Device identity is a UUID, never a CUDA ordinal."""

from __future__ import annotations

import atexit
import csv
import ctypes as ct
import functools
import math
import os
import subprocess
import threading
import time
from copy import deepcopy
from pathlib import Path

_MIB = 2**20
_ARCH = {2: "Kepler", 3: "Maxwell", 4: "Pascal", 5: "Volta", 6: "Turing",
         7: "Ampere", 8: "Ada", 9: "Hopper", 10: "Blackwell"}
_EVENTS = {
    0x02: "应用时钟限制", 0x04: "功耗限制", 0x08: "硬件降频", 0x10: "同步加速限制",
    0x20: "软件温度限制", 0x40: "硬件温度限制", 0x80: "外部供电限制", 0x100: "显示时钟限制",
}


def _clocks(mask: int | None) -> dict:
    # NVML's idle bit (0x01) is normal power management, not a bottleneck.
    if mask is None:
        return {"throttled": None, "throttle_reasons": None}
    reasons = [label for bit, label in _EVENTS.items() if mask & bit]
    if mask & ~0x1ff:
        reasons.append("其他时钟限制")
    return {"throttled": bool(reasons), "throttle_reasons": reasons}


class _Pci(ct.Structure):
    _fields_ = [("legacy", ct.c_char * 16), ("ids", ct.c_uint * 5), ("bus_id", ct.c_char * 32)]


class _Memory(ct.Structure):
    _fields_ = [("total", ct.c_uint64), ("free", ct.c_uint64), ("used", ct.c_uint64)]


class _MemoryV2(ct.Structure):
    _fields_ = [("version", ct.c_uint), ("total", ct.c_uint64), ("reserved", ct.c_uint64),
                ("free", ct.c_uint64), ("used", ct.c_uint64)]


class _Util(ct.Structure):
    _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]


@functools.lru_cache(maxsize=1)
def _library():
    if os.name == "nt":
        try:
            lib = ct.CDLL("nvml.dll", winmode=0x800)  # System32
        except OSError:
            lib = ct.CDLL(str(Path(os.getenv("ProgramFiles", "C:/Program Files")) / "NVIDIA Corporation/NVSMI/nvml.dll"))
    else:
        lib = ct.CDLL("libnvidia-ml.so.1")
    rc = lib.nvmlInit_v2()
    if rc:
        raise OSError(f"NVML 初始化错误 {rc}")
    atexit.register(lib.nvmlShutdown)
    return lib


def _nvml() -> tuple[list[dict], list[dict]]:
    """Read physical devices. An unsupported metric is null, not a zero reading."""
    lib = _library()
    count, driver = ct.c_uint(), ct.create_string_buffer(96)
    if lib.nvmlDeviceGetCount_v2(ct.byref(count)):
        raise OSError("无法枚举 NVIDIA 设备")
    lib.nvmlSystemGetDriverVersion(driver, len(driver))
    specs, points = [], []
    for index in range(count.value):
        handle = ct.c_void_p()
        if lib.nvmlDeviceGetHandleByIndex_v2(index, ct.byref(handle)):
            continue

        def get(metric, *args, output=ct.c_uint):
            fn = getattr(lib, "nvmlDeviceGet" + metric, None)
            value = output()
            if fn is not None and fn(handle, *args, ct.byref(value)) == 0:
                return value if isinstance(value, ct.Structure) else value.value
            return None

        uuid, name = ct.create_string_buffer(96), ct.create_string_buffer(128)
        if lib.nvmlDeviceGetUUID(handle, uuid, len(uuid)) or not uuid.value:
            continue
        lib.nvmlDeviceGetName(handle, name, len(name))
        pci = get("PciInfo_v3", output=_Pci)
        mem = _MemoryV2(version=ct.sizeof(_MemoryV2) | (2 << 24))
        if not hasattr(lib, "nvmlDeviceGetMemoryInfo_v2") or lib.nvmlDeviceGetMemoryInfo_v2(handle, ct.byref(mem)):
            mem = get("MemoryInfo", output=_Memory)
        limit = get("EnforcedPowerLimit") or get("PowerManagementLimit")
        base = {
            "source": "nvml", "index": index, "uuid": uuid.value.decode("ascii"),
            "name": name.value.decode("utf-8", "replace") or f"NVIDIA GPU {index}",
            "pci_bus_id": pci.bus_id.decode("ascii") if pci else None,
            "memory_total_mib": mem.total // _MIB if mem else None,
            "power_limit_w": limit / 1000 if limit else None,
        }
        major = ct.c_int()
        minor = get("CudaComputeCapability", ct.byref(major), output=ct.c_int)
        bits, mhz = get("MemoryBusWidth"), get("MaxClockInfo", 2)
        specs.append({
            **base, "driver_version": driver.value.decode("ascii") or None,
            "compute_capability": f"{major.value}.{minor}" if minor is not None else None,
            "architecture": _ARCH.get(get("Architecture")), "cuda_cores": get("NumGpuCores"),
            "memory_bus_width_bits": bits, "max_memory_mhz": mhz, "max_core_mhz": get("MaxClockInfo", 1),
            # DDR clock reference. This is not a measurement of usable bandwidth.
            "theoretical_bw_gbs": round(mhz * 2 * bits / 8000, 2) if bits and mhz else None,
            "pcie_max_gen": get("MaxPcieLinkGeneration"), "pcie_max_width": get("MaxPcieLinkWidth"),
        })
        util = get("UtilizationRates", output=_Util)
        power = get("PowerUsage")
        mask = get("CurrentClocksEventReasons", output=ct.c_uint64)
        if mask is None:
            mask = get("CurrentClocksThrottleReasons", output=ct.c_uint64)
        points.append({
            **base, **_clocks(mask), "timestamp": time.time(),
            "memory_used_mib": round(mem.used / _MIB, 2) if mem else None,
            "memory_free_mib": round(mem.free / _MIB, 2) if mem else None,
            "util_pct": util.gpu if util else None, "memory_util_pct": util.memory if util else None,
            "power_w": power / 1000 if power is not None else None, "temperature_c": get("Temperature", 0),
            "core_mhz": get("ClockInfo", 1), "memory_mhz": get("ClockInfo", 2),
            "pcie_gen": get("CurrPcieLinkGeneration"), "pcie_width": get("CurrPcieLinkWidth"),
            "energy_mj": get("TotalEnergyConsumption", output=ct.c_uint64),
        })
    return specs, points


_FIELDS = (
    "index,uuid,name,pci.bus_id,driver_version,memory.total,memory.free,memory.used,"
    "utilization.gpu,utilization.memory,power.draw,power.limit,temperature.gpu,clocks.sm,"
    "clocks.mem,clocks.max.sm,clocks.max.mem,pcie.link.gen.current,pcie.link.gen.max,"
    "pcie.link.width.current,pcie.link.width.max"
)


def _smi() -> tuple[list[dict], list[dict]]:
    """Fallback for hosts where only the driver utility is accessible."""
    fields = _FIELDS + ",compute_cap,clocks_event_reasons.active"

    def query():
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=2, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    try:
        raw = query()
    except subprocess.CalledProcessError:
        fields = _FIELDS
        raw = query()
    specs, points = [], []
    keys = fields.split(",")
    for line in csv.reader(raw.splitlines(), skipinitialspace=True):
        if len(line) != len(keys):
            continue
        row = dict(zip(keys, (s.strip() for s in line)))
        if not row["index"].isdigit() or not row["uuid"].startswith("GPU-"):
            continue

        def num(key):
            try:
                n = float(row.get(key, ""))
                return n if math.isfinite(n) and n >= 0 else None
            except ValueError:
                return None

        base = {
            "source": "nvidia-smi", "index": int(row["index"]), "uuid": row["uuid"], "name": row["name"],
            "pci_bus_id": row["pci.bus_id"] if ":" in row["pci.bus_id"] else None,
            "memory_total_mib": num("memory.total"), "power_limit_w": num("power.limit"),
        }
        specs.append({
            **base, "driver_version": row["driver_version"],
            "compute_capability": row.get("compute_cap") if num("compute_cap") is not None else None,
            "architecture": None, "cuda_cores": None, "memory_bus_width_bits": None, "theoretical_bw_gbs": None,
            "max_memory_mhz": num("clocks.max.mem"), "max_core_mhz": num("clocks.max.sm"),
            "pcie_max_gen": num("pcie.link.gen.max"), "pcie_max_width": num("pcie.link.width.max"),
        })
        try:
            mask = int(row.get("clocks_event_reasons.active", ""), 0)
        except ValueError:
            mask = None
        points.append({
            **base, **_clocks(mask), "timestamp": time.time(),
            "memory_used_mib": num("memory.used"), "memory_free_mib": num("memory.free"),
            "util_pct": num("utilization.gpu"), "memory_util_pct": num("utilization.memory"),
            "power_w": num("power.draw"), "temperature_c": num("temperature.gpu"),
            "core_mhz": num("clocks.sm"), "memory_mhz": num("clocks.mem"),
            "pcie_gen": num("pcie.link.gen.current"), "pcie_width": num("pcie.link.width.current"),
            "energy_mj": None,
        })
    return specs, points


_lock = threading.Lock()
_expiry = 0.0
_snapshot = ([], [], None)


def _read():
    global _expiry, _snapshot
    with _lock:
        if time.monotonic() < _expiry:
            return _snapshot
        for reader, ttl in ((_nvml, 0.08), (_smi, 0.5)):
            try:
                specs, points = reader()
            except (AttributeError, OSError, ValueError, subprocess.SubprocessError):
                continue
            if specs:
                _snapshot = (specs, points, None)
                _expiry = time.monotonic() + ttl
                return _snapshot
        _snapshot = ([], [], "未检测到可读取的 NVIDIA GPU，请检查驱动、设备权限和 nvidia-smi。")
        _expiry = time.monotonic() + 5
        return _snapshot


def devices() -> list[dict]:
    return deepcopy(_read()[0])


def sample() -> list[dict]:
    """Whole-device counters, including other processes. Deduplicate by UUID and timestamp."""
    return deepcopy(_read()[1])


def error() -> str | None:
    return _read()[2]
