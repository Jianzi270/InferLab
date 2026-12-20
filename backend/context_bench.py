"""E005: time generation on a KV cache already filled to each requested depth."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import CancelledError
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from typing import Callable

from .bench import DECODE, check_model
from .fit_measure import _check_memory
from .gpu_energy import Measurement
from .runtime import execute


def _verified_result(raw, log, model, device, threads, batch, depth, *,
                     generation=DECODE, ubatch=None, kv_cache="f16"):
    """A pp/tg pair, or a single combined pp+tg rate, cannot measure this quantity."""
    records = json.loads(raw)
    if not isinstance(records, list) or len(records) != 1 or not isinstance(records[0], dict):
        raise ValueError("需要一条带预填深度的独立生成测速记录")
    item = records[0]
    if Path(item.get("model_filename", "")) != model:
        raise ValueError("返回模型与所选文件不符")
    gpu = device != "none"
    expected = dict(n_depth=depth, n_prompt=0, n_gen=generation, n_batch=batch,
                    n_gpu_layers=999 if gpu else 0, n_threads=threads, devices=device)
    # Older builds may omit default values. A custom setting needs explicit evidence.
    if ubatch is not None or "n_ubatch" in item:
        expected["n_ubatch"] = min(batch, 512) if ubatch is None else ubatch
    for field in ("type_k", "type_v"):
        if kv_cache != "f16" or field in item:
            expected[field] = kv_cache
    for field, value in expected.items():
        if type(item.get(field)) is not type(value) or item[field] != value:
            raise ValueError(f"llama-bench 返回的 {field} 缺失或与请求不符")
    if kv_cache != "f16" and item.get("flash_attn") not in (1, "on"):
        raise ValueError("量化 V 缓存未启用 Flash Attention")
    # The detailed log records executed prompt tokens; n_depth alone is the
    # requested configuration. One backend warmup decode is outside samples_ns.
    prompt = re.search(r"prompt eval time\s*=.*?/\s*(\d+)\s+tokens", log)
    if not prompt or int(prompt[1]) != depth:
        raise ValueError(f"日志未证实已在生成前预填 {depth} 个 Token")
    offloaded = 0
    if gpu:
        layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
        buffer = re.search(rf"\b{re.escape(device)}\s+model buffer size\s*=\s*([\d.]+) MiB", log)
        if (item.get("backends") == "CPU" or not layers or not int(layers[1]) or layers[1] != layers[2]
                or not buffer or not float(buffer[1])):
            raise ValueError(f"未确认模型完整卸载到 {device}")
        offloaded = int(layers[1])

    rates, times = item.get("samples_ts"), item.get("samples_ns")
    if (not isinstance(rates, list) or len(rates) != 1 or type(rates[0]) not in (int, float)
            or not 0 < rates[0] < math.inf or not isinstance(times, list) or len(times) != 1
            or type(times[0]) is not int or times[0] <= 0
            or not math.isclose(rates[0], generation * 1e9 / times[0], rel_tol=1e-4)):
        raise ValueError("生成吞吐量与单次生成计时不符")
    backend = {key: item.get(key) for key in (
        "build_number", "build_commit", "backends", "devices", "n_threads", "n_gpu_layers",
        "n_batch", "n_ubatch", "type_k", "type_v", "flash_attn", "n_depth", "n_prompt", "n_gen")}
    return dict(verified=True, generated_tokens=generation, decode=rates[0], decode_ms=times[0] / 1e6,
                offloaded=offloaded, total_layers=offloaded or None, backend=backend)


def run_context(bench: Path, model: Path, device: str, threads: int, batch: int, levels: list[int],
                cancel: Event, progress: Callable[[str], None], uuid: str | None, folder: Path,
                on_row: Callable[[dict], None] | None = None, *, generation: int = DECODE,
                ubatch: int | None = None, kv_cache: str = "f16") -> list[dict]:
    """Use one process per depth so KV allocation and memory peaks are independent."""
    if cancel.is_set():
        raise CancelledError
    check_model(model)
    if bool(uuid) != (device != "none"):
        raise ValueError("上下文测试的设备与 UUID 不符")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid) if uuid else None
    (folder / "raw").mkdir(parents=True, exist_ok=True)
    rows = []
    for index, depth in enumerate(levels, 1):
        if cancel.is_set():
            raise CancelledError
        progress(f"上下文 {index} / {len(levels)} · 预填 {depth} 后生成 {generation} Token")
        row = dict(context_tokens=depth, verified=False, generated_tokens=None,
                   batch=batch, layers=999 if uuid else 0, devices=[uuid] if uuid else [],
                   prefill=None, decode=None, error=None, process_peak_mib=None,
                   per_gpu=[], peak_mib=None, avg_power_w=None, peak_power_w=None,
                   tokens_per_j=None, duration_s=0)
        run = dict(id=f"context-{index}", argv=[
            str(bench), "-m", str(model), "-dev", device, "-ngl", str(row["layers"]),
            "-t", str(threads), "-b", str(batch), "-ub", str(ubatch or min(batch, 512)),
            "-d", str(depth), "-p", "0", "-n", str(generation), "-r", "1", "-o", "json", "-v"])
        if kv_cache != "f16":
            run["argv"].extend(["-ctk", kv_cache, "-ctv", kv_cache, "-fa", "on"])
        start = time.monotonic()
        try:
            _check_memory()
            with (Measurement([uuid]) if uuid else nullcontext()) as meter:
                execute(folder, run, cancel, env=env, timeout=900, sample_process=lambda _: _check_memory())
            raw = (folder / run["stdout"]).read_bytes()
            log = (folder / run["stderr"]).read_text(encoding="utf-8", errors="replace")
            result = _verified_result(raw, log, model, device, threads, batch, depth,
                                      generation=generation, ubatch=ubatch, kv_cache=kv_cache)
            if meter:
                row.update(meter.summary(depth + generation))
            row.update(result)
        except subprocess.TimeoutExpired:
            row["error"] = "该长度未验证，单档已超时（900 秒）"
        except (ValueError, OSError, MemoryError, TypeError, OverflowError, subprocess.SubprocessError) as exc:
            hint = ""
            if run.get("exit_code") and run.get("stderr"):
                try:
                    log = (folder / run["stderr"]).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    log = ""
                if re.search(r"(?:invalid|unknown|unrecognized).*?\s-d\b", log, re.I):
                    hint = "请使用支持 -d / --n-depth 的 llama-bench。"
                elif re.search(r"out of (?:device |host )?memory|failed to allocate|std::bad_alloc", log, re.I):
                    hint = "内存或显存分配失败，请缩短上下文或换用更小的模型。"
            row["error"] = f"该长度未验证。{hint}{exc}"[:600]
        if cancel.is_set():
            raise CancelledError
        if run.get("peak_rss_bytes"):
            row["process_peak_mib"] = run["peak_rss_bytes"] / 2**20
        row["duration_s"] = row["duration_s"] or time.monotonic() - start
        row["run"] = run
        rows.append(row)
        if on_row:
            on_row(row)
    return rows
