"""Model fit estimates for a single CPU or GPU, independent of speed tests."""

from __future__ import annotations

import json
import math
import os
import re
import struct
from pathlib import Path

from .gguf import inspect_gguf
from .runtime import psutil

_MIB = 2**20
_RAM_OVERHEAD = 512
_RAM_RESERVE = 1024
_VRAM_OVERHEAD = 512
_VRAM_RESERVE = 512


def _devices(lines: list[str]) -> list[dict]:
    """Use the active llama-bench device IDs and budgets, never the adapter list."""
    devices = {}
    for line in lines:
        match = re.fullmatch(r"([\w.-]+):\s*(.+)", line.strip())
        if not match or match[1].lower() == "cpu":
            continue
        key, name = match.groups()
        memory = re.search(r"\s+\((\d+) MiB(?:,\s*(\d+) MiB free)?\)$", name, re.I)
        total = free = None
        if memory:
            name = name[:memory.start()]
            total = int(memory[1]) or None
            if total and memory[2] and int(memory[2]) <= total:
                free = int(memory[2])
        devices[key] = dict(id=key, name=name, total_mib=total, free_mib=free)
    return list(devices.values())


def resources(hw: dict, caps: dict) -> dict:
    """Refresh available RAM even when the hardware inventory is cached."""
    available, total = hw.get("available_bytes"), hw.get("memory_bytes")
    if psutil:
        try:
            memory = psutil.virtual_memory()
            available, total = memory.available, memory.total
        except (OSError, RuntimeError, psutil.Error):
            pass
    return {
        "cpu": hw.get("cpu") or "未知",
        "gpus": [g["name"] for g in hw.get("gpus") or [] if g.get("name")],
        "available_mib": available // _MIB if available is not None else None,
        "total_mib": total // _MIB if total else None,
        "devices": _devices(caps.get("gpu_devices") or []),
        "bench_path": caps.get("bench_path"),
        "logical_threads": hw.get("logical_threads") or os.cpu_count() or 1,
    }


def _positive_int(value) -> bool:
    return type(value) is int and 0 < value < 2**63


def _estimate(info: dict, machine: dict, config: dict, notes: list[str]) -> dict:
    """Compare rounded-up allocations plus headroom against available budgets."""
    result = dict(status="unknown", reason="", ram_mib=None, vram_mib=None,
                  weights_mib=None, kv_mib=None, notes=notes)
    tokens = config["prompt"] + config["generation"]
    limit = info.get("context_length")
    if _positive_int(limit) and tokens > limit:
        result.update(status="tight", reason=f"输入 + 生成共 {tokens} token，超出上下文上限 {limit}")
    elif not _positive_int(limit):
        notes.append("上下文上限未知。")

    if (info.get("split_count") or 1) > 1:
        result["reason"] = result["reason"] or "分片 GGUF 需要完整权重信息"
        return result
    if _positive_int(info.get("weight_bytes")):
        result["weights_mib"] = math.ceil(info["weight_bytes"] / _MIB)
    layers, heads = info.get("n_layers"), info.get("head_count_kv")
    key = info.get("head_dim")
    value = info.get("value_dim", key)
    if all(map(_positive_int, (layers, heads, key, value))):
        # Allow for allocation padding without changing the requested workload.
        padded = (tokens + 255) // 256 * 256
        result["kv_mib"] = math.ceil(padded * layers * heads * (key + value) * 2 / _MIB)
        notes.append(f"FP16 KV 缓存：{padded} token · {layers} 层 × {heads} KV 头（dim {key}/{value}）。")
    weights, kv = result["weights_mib"], result["kv_mib"]
    if weights is None or kv is None:
        result["reason"] = result["reason"] or "缺少权重大小或 KV 缓存参数"
        return result

    device = config["device"]
    gpu = device != "cpu"
    if gpu:
        notes.append(f"单卡全层卸载：显存 = 权重 + KV + {_VRAM_OVERHEAD + _VRAM_RESERVE} MiB 开销与预留；内存暂存 20% 权重。")
        result["vram_mib"] = weights + kv + _VRAM_OVERHEAD + _VRAM_RESERVE
        host = math.ceil(weights / 5)
    else:
        host = weights + kv
        result["vram_mib"] = 0
        notes.append(f"纯 CPU 推理：内存 = 权重 + KV + {_RAM_OVERHEAD + _RAM_RESERVE} MiB 开销与预留。")
    result["ram_mib"] = host + _RAM_OVERHEAD + _RAM_RESERVE
    if result["status"] == "tight":
        return result

    budgets = [("内存", result["ram_mib"], machine.get("available_mib"))]
    if gpu:
        selected = next((d for d in machine.get("devices", []) if d["id"] == device), None)
        if not selected:
            result["reason"] = f"后端未识别设备 {device}"
            return result
        budgets.append(("显存", result["vram_mib"], selected.get("free_mib")))
    short = [f"{label}需 {need} MiB，当前可用 {free} MiB"
             for label, need, free in budgets if free is not None and need > free]
    missing = [label for label, _, free in budgets if free is None]
    if short:
        result.update(status="tight", reason="，".join(short))
    elif missing:
        result["reason"] = f"可用{'、'.join(missing)}未知"
    else:
        result.update(status="likely", reason="内存与显存充足，可直接实测" if gpu else "可用内存充足，可直接实测")
    return result


def _catalog(path: Path) -> list[dict]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list):
            raise ValueError("清单应为 JSON 数组")
    except FileNotFoundError:
        return []
    except (OSError, ValueError, RecursionError) as exc:
        return [dict(name="候选清单", warning=f"清单读取失败，{exc}")]
    entries = []
    for idx, row in enumerate(rows, 1):
        row = row if isinstance(row, dict) else {}
        params, bits = row.get("params_b"), row.get("bits_per_weight")
        name, quant = row.get("name"), row.get("quant")
        info = dict(name=name if isinstance(name, str) and name else f"候选项 {idx}",
                    quant_type=quant if isinstance(quant, str) else None,
                    n_layers=row.get("n_layers"), head_count_kv=row.get("head_count_kv"),
                    head_dim=row.get("head_dim"), context_length=row.get("context_limit"))
        if (type(params) in (float, int) and 0 < params < 1e9
                and type(bits) in (float, int) and 0 < bits <= 64):
            info.update(weight_bytes=math.ceil(params * 1e9 * bits / 8),
                        assumption=f"参考规格：{params}B 参数 · 平均 {bits} bpw。")
        entries.append(info)
    return entries


def candidates(paths: list[Path], resources: dict, config: dict,
               catalog_path: Path | None = None) -> list[dict]:
    """Keep input order and isolate malformed files from the rest of a batch."""
    rows = []

    def add(info: dict, path: Path | None, note: str, error: str | None = None):
        estimate = _estimate(info, resources, config, [note])
        if error or info.get("warning"):
            estimate["reason"] = error or info["warning"]
        limit = info.get("context_length")
        rows.append(dict(name=info["name"], path=str(path) if path else None,
                         quant=info.get("quant_type"), context_limit=limit if _positive_int(limit) else None,
                         estimate=estimate, error=error))

    for path in paths:
        try:
            info = inspect_gguf(path)
        except (OSError, ValueError, OverflowError, struct.error) as exc:
            add(dict(name=path.name), path, "无法读取本地 GGUF 文件。", str(exc))
            continue
        note = ("按 GGUF 偏移量估算张量大小。" if info.get("estimated_tensor_sizes")
                else "按本地 GGUF 实际权重计算。")
        add(info, path, note)
    if catalog_path is not None:
        for info in _catalog(catalog_path):
            add(info, None, info.get("assumption", "参考规格。"))
    return rows
