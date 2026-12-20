"""Device-pinned llama.cpp experiments, separate from the CPU-only E001 schema."""

import ctypes
import os
import re
import subprocess
from concurrent.futures import CancelledError
from pathlib import Path
from statistics import median
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .bench import DECODE, PREFILL, check_model
from .gguf import KV_TYPES, GGML_TYPES, safe_inspect_gguf, workload_cost
from .gpu_energy import Measurement
from .runtime import execute
from .trials import _rates

STANDARD_REPEATS = 5
STANDARD_BATCH = 512


class ProbeRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    uuid: str = Field(min_length=1, max_length=96)
    mode: Literal["quick", "full"] = "full"


class RunRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    kind: Literal["standard", "single", "hybrid", "multi", "load", "context"]
    model: str = Field(min_length=1, max_length=4096)
    uuids: list[str] = Field(max_length=16)
    threads: int = Field(ge=1, le=512)
    batch: int = Field(default=STANDARD_BATCH, ge=32, le=8192)
    ubatch: int | None = Field(default=None, ge=1, le=8192)
    prompt: int | None = Field(default=None, ge=1, le=131072)
    generation: int = Field(default=DECODE, ge=1, le=32768)
    depth: int = Field(default=0, ge=0, le=131072)
    context: int | None = Field(default=None, ge=64, le=131072)
    repeats: int = Field(default=1, ge=1, le=20)
    kv_cache: Literal["f16", "q8_0", "q4_0"] = "f16"
    levels: list[int] = Field(default_factory=list, max_length=12)

    @model_validator(mode="before")
    @classmethod
    def workload_defaults(cls, data):
        if not isinstance(data, dict):
            return data
        kind = data.get("kind")
        if kind == "load":
            return {"generation": 32, "context": 512, "repeats": 3, **data}
        if kind == "context":
            return data
        return {"prompt": PREFILL, "repeats": STANDARD_REPEATS if kind == "standard" else 1, **data}

    @model_validator(mode="after")
    def validate_plan(self):
        if not self.uuids and self.kind != "context":
            raise ValueError("请选择 GPU")
        if len(set(self.uuids)) != len(self.uuids) or (self.kind == "multi") != (len(self.uuids) > 1):
            raise ValueError("仅多卡测试允许选择多张不同的 GPU")
        if self.kind == "load":
            if self.context is None or self.context < (self.prompt or 32) + self.generation:
                raise ValueError("每路上下文需容纳输入和输出，默认短文本预留 32 个 token")
        elif self.context is not None:
            raise ValueError("仅并发测试使用每路上下文窗口，其他测试请设置预填深度")
        if self.kind in ("load", "context") and self.depth:
            raise ValueError("该项目不接受额外的预填深度")
        if (self.kind == "context" and self.prompt is not None
                or self.kind not in ("context", "load") and self.prompt is None):
            raise ValueError("E005 仅按预填档位生成，其他推理测试需指定输入长度")
        if self.kind not in ("standard", "load") and self.repeats != 1:
            raise ValueError("扫描项目每档测量一次")
        if self.kind == "single" and self.batch != STANDARD_BATCH:
            raise ValueError("Batch 扫描请在档位中指定批大小")
        minimum_batch = min(self.levels, default=self.batch) if self.kind == "single" else self.batch
        if self.ubatch is not None and self.ubatch > minimum_batch:
            raise ValueError("微批不能超过最小的 Batch")
        if self.kind in ("standard", "multi"):
            if self.levels:
                raise ValueError("单卡独立测量和多卡测试不接受扫描档位")
            return self
        low, high = {"single": (32, 8192), "hybrid": (0, 999), "load": (1, 32),
                     "context": (32, 131072)}[self.kind]
        if (not self.levels or any(n < low or n > high for n in self.levels)
                or len(set(self.levels)) != len(self.levels)):
            raise ValueError(f"请填写不重复的整数，范围 {low}–{high}")
        if self.kind == "hybrid" and not any(self.levels):
            raise ValueError("请至少选择一组 GPU 卸载层数")
        return self

    def measurement(self, layers: int, batch: int) -> dict:
        return dict(model=self.model, threads=self.threads, kv_cache=self.kv_cache,
                    gpu_layers=layers, batch=batch, ubatch=self.ubatch or min(batch, 512),
                    prompt=self.prompt, generation=self.generation, depth=self.depth,
                    standard=self.kind == "standard")


def _visible_cuda():
    """Resolve an inherited CUDA mask in the driver's own ordinal order."""
    lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    if lib.cuInit(0) or lib.cuDeviceGetCount(ctypes.byref(count)):
        raise RuntimeError("无法确认 CUDA 可见设备")
    result = set()
    for i in range(count.value):
        raw = ctypes.create_string_buffer(16)
        if not lib.cuDeviceGetUuid(raw, i):
            result.add("GPU-" + str(UUID(bytes=raw.raw)))
    return result


def _resolve_devices(bench, devices, all_devices):
    uuids = [d["uuid"] for d in devices]
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        if not set(uuids).issubset(_visible_cuda()):
            raise ValueError("所选设备不在 CUDA_VISIBLE_DEVICES 范围内")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids))
    p = subprocess.run([str(bench), "--list-devices"], capture_output=True, env=env, timeout=30)
    text = (p.stdout + b"\n" + p.stderr).decode(errors="replace")
    found = dict(re.findall(r"(?m)^\s*((?:CUDA|Vulkan)\d+):\s*(.+?)\s+\(\d+ MiB", text))
    if p.returncode or not found:
        raise ValueError("llama-bench 未列出 NVIDIA 设备，请检查 CUDA 或 Vulkan 后端和驱动。")
    cuda = [f"CUDA{i}" for i in range(len(devices))]
    if all(found.get(k) == d["name"] for k, d in zip(cuda, devices)):
        return cuda, env
    names = []
    for device in devices:
        matches = [k for k, v in found.items() if k.startswith("Vulkan") and v == device["name"]]
        if len(matches) != 1 or sum(d["name"] == device["name"] for d in all_devices) != 1:
            raise ValueError("无法唯一绑定 GPU，请使用能按 UUID 选择设备的 CUDA 版 llama-bench。")
        names.append(matches[0])
    return names, env


def _measure(folder, bench, config, names, uuids, env, index, cancel):
    layers, batch = config["gpu_layers"], config["batch"]
    prompt, generation = config["prompt"], config["generation"]
    target = "/".join(names) if layers else "none"
    record = dict(id=f"case-{index}", argv=[
        str(bench), "-m", config["model"], "-t", str(config["threads"]), "-dev", target,
        "-ngl", str(layers), "-b", str(batch), "-ub", str(config["ubatch"]),
        "-p", str(prompt), "-n", str(generation), "-r", "1", "-o", "json", "-v"])
    if config["depth"]:
        record["argv"].extend(["-d", str(config["depth"])])
    if config["kv_cache"] != "f16":
        kv = config["kv_cache"]
        record["argv"].extend(["-ctk", kv, "-ctv", kv, "-fa", "on"])
    if len(names) > 1:
        record["argv"].extend(["-sm", "layer", "-ts", "/".join("1" for _ in names)])
    row = dict(layers=layers, batch=batch, devices=uuids, error=None, decode=None, prefill=None,
               peak_mib=None, avg_power_w=None, peak_power_w=None, tokens_per_j=None,
               per_gpu=[], duration_s=0)
    try:
        with Measurement(uuids) as meter:
            execute(folder, record, cancel, timeout=900, env=env)
        row.update(meter.summary(prompt + generation if layers else 0))
        raw = (folder / record["stdout"]).read_bytes()
        metrics = _rates(raw, config, not layers)
        backend = metrics["backend"]
        log = (folder / record["stderr"]).read_text(encoding="utf-8", errors="replace")
        if layers:
            if backend["devices"] != target:
                raise ValueError("llama-bench 返回的设备与指定设备不一致")
            offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
            if not offload or not int(offload[1]):
                raise ValueError("未确认模型层实际卸载到 GPU，请检查 llama-bench 的详细日志。")
            off, total = map(int, offload.groups())
            if off != min(layers, total):
                raise ValueError(f"实际卸载 {off}/{total} 层，未达到指定层数")
            row.update(offloaded=off, total_layers=total)
        else:
            row.update(offloaded=0)
        buffers = dict(re.findall(r"(?m)\b(CUDA\d+|Vulkan\d+|CPU(?:_Mapped)?) model buffer size\s*=\s*([\d.]+) MiB", log))
        if len(names) > 1 and not all(float(buffers.get(n, 0)) > 0 for n in names):
            raise ValueError("未确认每张卡都分配了模型权重，不能计算多卡加速比。")
        row.update(buffers_mib={k: float(v) for k, v in buffers.items()},
                   decode=metrics["decode"], prefill=metrics["prefill"], backend=backend)
    except (ValueError, OSError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        row["error"] = str(exc)[:600]
    if config.get("standard"):
        row["raw"] = record
    return row


def _standard_summary(samples, tokens):
    """Combine independent per-phase medians with whole-run telemetry."""
    first = samples[0]
    info = {k: first[k] for k in ("layers", "batch", "devices", "backend", "offloaded", "total_layers",
                                   "buffers_mib")}
    for phase in ("prefill", "decode"):
        values = [s[phase] for s in samples]
        info.update({phase: median(values), phase + "_min": min(values), phase + "_max": max(values)})
    duration = sum(s["duration_s"] for s in samples)

    def weighted(field, rows):
        if duration and all(row.get(field) is not None for row in rows):
            return sum(s["duration_s"] * row[field] for s, row in zip(samples, rows)) / duration
        return None

    def peak(field, rows):
        return max((row[field] for row in rows if row.get(field) is not None), default=None)

    devices = []
    if all(s["per_gpu"] for s in samples):
        gpu = [s["per_gpu"][0] for s in samples]
        stats = dict(uuid=first["devices"][0],
                     throttle_reasons=sorted({r for g in gpu for r in g.get("throttle_reasons") or []}))
        for field in ("avg_power_w", "util_pct", "mem_util_pct", "avg_core_mhz"):
            stats[field] = weighted(field, gpu)
        for field in ("peak_mib", "peak_power_w", "power_limit_w", "peak_util_pct", "peak_temp_c"):
            stats[field] = peak(field, gpu)
        devices.append(stats)
    avg = weighted("avg_power_w", samples)
    # Include process startup and warmup energy, just as for a single measurement.
    efficiency = len(samples) * tokens / (avg * duration) if avg and duration else None
    return dict(**info, duration_s=duration, per_gpu=devices, error=None, avg_power_w=avg,
                peak_mib=peak("peak_mib", samples), peak_power_w=peak("peak_power_w", samples),
                tokens_per_j=efficiency)


def _standard(req, bench, folder, names, env, cancel, progress, on_row):
    model = Path(req.model)
    original = model.stat()
    config = req.measurement(999, req.batch)
    samples = []
    for i in range(1, req.repeats + 1):
        if cancel.is_set():
            raise CancelledError
        progress(f"GPU 单卡推理 {i} / {req.repeats}")
        row = _measure(folder, bench, config, names, req.uuids, env, i, cancel)
        row["sample"] = i
        if not row["error"]:
            current = model.stat()
            if (current.st_size, current.st_mtime_ns) != (original.st_size, original.st_mtime_ns):
                row["error"] = "标准测试期间模型文件发生变化"
            elif row["offloaded"] != row["total_layers"]:
                row["error"] = "模型未完整卸载到 GPU"
            elif samples and any(row[k] != samples[0][k] for k in ("backend", "total_layers")):
                row["error"] = "标准测试期间后端或模型层数发生变化"
        if on_row:
            on_row(row)
        if row["error"]:
            raise ValueError(f"E002 第 {i} 次测量失败：{row['error']}")
        samples.append(row)
    return samples


def experiment(req, bench, folder, all_devices, cancel, progress, on_row=None):
    """Notify on_row for each finished level, or each independent E002 sample."""
    if cancel.is_set():
        raise CancelledError
    model = Path(req.model)
    check_model(model)
    if not bench.is_file():
        raise ValueError("未找到 llama-bench，请先配置 GPU 推理后端。")
    available = {d["uuid"]: d for d in all_devices}
    if any(u not in available for u in req.uuids):
        raise ValueError("所选 GPU 已离线，请重新选择设备。")
    devices = [available[u] for u in req.uuids]
    names, env = _resolve_devices(bench, devices, all_devices) if devices else (["none"], None)
    info = safe_inspect_gguf(model)
    result = dict(kind=req.kind, uuid=req.uuids[0] if devices else "", device_name=devices[0]["name"] if devices else "CPU",
                  model=str(model), model_bytes=model.stat().st_size, threads=req.threads,
                  backend="/".join(names) if devices else "CPU", devices=devices, rows=[],
                  config=req.model_dump())
    rows = result["rows"]
    if req.kind == "context":
        from .context_bench import run_context
        rows.extend(run_context(bench, model, names[0], req.threads, req.batch, req.levels, cancel,
                                progress, result["uuid"] or None, folder, on_row=on_row,
                                generation=req.generation, ubatch=req.ubatch, kv_cache=req.kv_cache))
    elif req.kind == "load":
        from .gpu_load import run_load
        for level in req.levels:
            measured = run_load(bench, model, names[0], req.threads, req.batch, [level], cancel, progress,
                                req.uuids[0], prompt=req.prompt, generation=req.generation, context=req.context,
                                repeats=req.repeats, ubatch=req.ubatch, kv_cache=req.kv_cache)
            for row in measured:
                rows.append(row)
                if on_row:
                    on_row(row)
    elif req.kind == "standard":
        (folder / "raw").mkdir(parents=True, exist_ok=True)
        samples = _standard(req, bench, folder, names, env, cancel, progress, on_row)
        result.update(repeats=req.repeats, samples=samples, prompt_tokens=req.prompt, generated_tokens=req.generation)
        rows.append(_standard_summary(samples, req.prompt + req.generation))
    else:
        (folder / "raw").mkdir(parents=True, exist_ok=True)
        levels = range(1, len(names)+1) if req.kind == "multi" else req.levels
        for i, level in enumerate(levels, 1):
            if cancel.is_set():
                raise CancelledError
            progress(f"推理测试 {i} / {len(levels)}")
            count = level if req.kind == "multi" else 1
            config = req.measurement(level if req.kind == "hybrid" else 999,
                                     level if req.kind == "single" else req.batch)
            rows.append(_measure(folder, bench, config, names[:count], req.uuids[:count], env, i, cancel))
            if on_row:
                on_row(rows[-1])
    if cancel.is_set():
        raise CancelledError
    if not any(row.get("decode") and not row.get("error") for row in rows):
        raise ValueError((rows and rows[-1].get("error")) or "没有有效的测量结果")
    if req.kind in ("standard", "single"):
        _, block, nbytes = GGML_TYPES[KV_TYPES[req.kv_cache]]
        for row in rows:
            if not row.get("error") and row.get("decode") and row.get("prefill"):
                ub = (row.get("backend") or {}).get("n_ubatch") or req.ubatch or min(row["batch"], 512)
                row["costs"] = {
                    phase: workload_cost(info, result["model_bytes"], phase,
                                         n_prompt=req.prompt, n_gen=req.generation, n_ubatch=ub,
                                         n_depth=req.depth, kv_bytes_per_elem=nbytes / block)
                    for phase in ("decode", "prefill")
                }
        best = max((row for row in rows if row.get("costs")), key=lambda r: r["decode"])
        result["costs"] = list(best["costs"].values())
    if info:
        result["model_info"] = {
            k: info.get(k)
            for k in ("name", "quant_type", "n_layers", "total_params", "bits_per_weight", "weight_bytes")
            if info.get(k) is not None
        }
    return result
