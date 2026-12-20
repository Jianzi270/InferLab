"""Validate a model at the requested context, then time separate pp/tg runs."""

import ctypes as ct
import json
import math
import os
import re
import shutil
import subprocess
from concurrent.futures import CancelledError
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from typing import Callable

from .bench import check_model
from .runtime import INTERVAL_MS, execute, psutil

BATCH = 512
ALL_LAYERS = 999
MIN_FREE_MIB = 512


class _CounterValue(ct.Structure):
    _fields_ = [("status", ct.c_uint32), ("value", ct.c_int64)]


class _CounterItem(ct.Structure):
    # PDH_FMT_COUNTERVALUE_ITEM_W with a PDH_FMT_LARGE value.
    _fields_ = [("name", ct.c_wchar_p), ("data", _CounterValue)]


def _linux_nvidia_vram_sampler():
    """Return a per-PID VRAM sampler (bytes) using nvidia-smi on Linux/POSIX."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None

    def sample(pid):
        try:
            proc = subprocess.run(
                [smi, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None
        total_mib = 0
        found = False
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                try:
                    total_mib += int(float(parts[1]))
                    found = True
                except ValueError:
                    continue
        return total_mib * 2**20 if found and total_mib > 0 else None

    return sample


@contextmanager
def _vram_counter(enabled):
    """Sample dedicated bytes by PID (Windows PDH WDDM or Linux nvidia-smi)."""
    if not enabled:
        yield None
        return
    if os.name != "nt":
        yield _linux_nvidia_vram_sampler()
        return
    query, counter = ct.c_void_p(), ct.c_void_p()
    try:
        pdh = ct.WinDLL("pdh.dll", winmode=0x800)
        path = r"\GPU Process Memory(*)\Dedicated Usage"
        ok = (pdh.PdhOpenQueryW(None, 0, ct.byref(query)) == 0 and
              pdh.PdhAddEnglishCounterW(query, path, 0, ct.byref(counter)) == 0)
    except (AttributeError, OSError):
        ok = False

    def sample(pid):
        if pdh.PdhCollectQueryData(query):
            return None
        size, count = ct.c_uint32(), ct.c_uint32()
        args = counter, 0x400, ct.byref(size), ct.byref(count)  # PDH_FMT_LARGE
        pdh.PdhGetFormattedCounterArrayW(*args, None)
        if not size.value:
            return None
        buffer = ct.create_string_buffer(size.value)
        if pdh.PdhGetFormattedCounterArrayW(*args, buffer):
            return None
        items = ct.cast(buffer, ct.POINTER(_CounterItem))[:count.value]
        prefix = f"pid_{pid}_"
        values = [i.data.value for i in items if i.data.status in (0, 1) and (i.name or "").startswith(prefix)]
        return sum(values) if values else None

    try:
        yield sample if ok else None
    finally:
        if query:
            pdh.PdhCloseQuery(query)


def _check_memory():
    if psutil is not None and psutil.virtual_memory().available < MIN_FREE_MIB * 2**20:
        raise MemoryError(f"系统可用内存不足 {MIN_FREE_MIB} MiB，已停止当前模型")


def _read_result(folder, run, model, config, flags, expected):
    try:
        rows = json.loads((folder / run["stdout"]).read_bytes())
    except ValueError as exc:
        raise ValueError(f"后端返回的 JSON 无效，详见 {run['stdout']}") from exc
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("未返回所需的测试结果")
    gpu = config["device"] != "cpu"
    batch = config.get("batch", BATCH)
    ubatch = config.get("ubatch")
    kv_cache = config.get("kv_cache", "f16")
    required = dict(n_threads=config["threads"], n_gpu_layers=ALL_LAYERS if gpu else 0,
                    n_batch=batch)
    if ubatch is not None:
        required["n_ubatch"] = ubatch
    if flags.get("device"):
        required["devices"] = config["device"] if gpu else "none"
    rates, backend = {}, None
    for row in rows:
        if not isinstance(row, dict) or Path(row.get("model_filename", "")) != model:
            raise ValueError("返回的模型路径与请求不符")
        for k, v in required.items():
            if type(row.get(k)) is not type(v) or row[k] != v:
                raise ValueError(f"后端参数 {k} 与请求不符")
        if kv_cache == "f16":
            if any(row.get(k, "f16") != "f16" for k in ("type_k", "type_v")):
                raise ValueError("后端没有使用预期的 F16 缓存")
        else:
            if any(row.get(k) != kv_cache for k in ("type_k", "type_v")):
                raise ValueError(f"后端没有使用预期的 {kv_cache.upper()} KV 缓存")
            if row.get("flash_attn") not in (1, "on"):
                raise ValueError("量化 V 缓存未启用 Flash Attention")
        if gpu and row.get("backends") == "CPU":
            raise ValueError("请求 GPU 卸载，但后端返回了纯 CPU 结果")
        key = (row.get("n_prompt"), row.get("n_gen"))
        if (any(type(v) is not int for v in key) or key not in expected or
                expected[key] in rates or row.get("n_depth", 0) != 0):
            raise ValueError("返回的输入、生成长度或上下文深度与测试要求不符")
        values = row.get("samples_ts", [row.get("avg_ts")])
        if (not isinstance(values, list) or len(values) != 1 or
                type(values[0]) not in (int, float) or not 0 < values[0] < math.inf):
            raise ValueError("每阶段应返回单次有效吞吐量")
        if "samples_ns" in row and (not isinstance(row["samples_ns"], list) or len(row["samples_ns"]) != 1):
            raise ValueError("单次测试的耗时样本数不符")
        rates[expected[key]] = values[0]
        info = {k: row.get(k) for k in (
            "build_commit", "build_number", "cpu_info", "gpu_info", "backends", "model_type",
            "model_size", "devices", "n_gpu_layers", "n_threads", "n_batch", "n_ubatch",
            "type_k", "type_v", "flash_attn")}
        if backend and info != backend:
            raise ValueError("输入和生成阶段的后端或模型参数不一致")
        backend = info

    # A Vulkan build also reports backends=Vulkan when -dev none is selected.
    if gpu:
        log = (folder / run["stderr"]).read_text(encoding="utf8", errors="replace")
        match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
        if match and (int(match[1]) == 0 or match[1] != match[2]):
            raise ValueError("日志未确认全部模型层已卸载到 GPU，请检查设备和显存")
        backend["offloaded_layers"] = int(match[1]) if match else None
    return rates, backend


def measure_model(folder: Path, bench: Path, model: Path, config: dict, flags: dict,
                  cancel: Event, progress: Callable[[str, int], None]) -> dict:
    """One preflight followed by independent -r 1 samples. Never score the preflight."""
    gpu = config["device"] != "cpu"
    result = dict(status="failed", stage="检查环境", error=None, verified=False,
                  actual_device=None, backend=None, samples=[], runs=[],
                  peak_mib=None, vram_peak_mib=None, sample_interval_ms=INTERVAL_MS,
                  vram_note="无法采集进程专用显存" if gpu else "CPU 测试不采集显存")
    try:
        if cancel.is_set():
            raise CancelledError
        check_model(model)
        if not bench.is_file():
            raise ValueError("未找到 llama-bench，请检查后端路径")
        if not all(flags.get(k) for k in ("ngl", "batch", "json_output")):
            raise ValueError("当前 llama-bench 缺少 GPU 层数、批大小或 JSON 输出选项")
        if gpu and not flags.get("device"):
            raise ValueError("当前后端不支持指定 GPU 设备")
        batch = config.get("batch", BATCH)
        ubatch = config.get("ubatch")
        kv_cache = config.get("kv_cache", "f16")
        if ubatch is not None:
            if ubatch > batch:
                raise ValueError("微批大小不能超过 Batch 大小")
            if not flags.get("ubatch"):
                raise ValueError("当前后端不支持设置微批大小 (-ub)")
        if kv_cache != "f16" and not all(flags.get(k) for k in ("cache_type_k", "cache_type_v", "flash_attn")):
            raise ValueError("量化 KV 缓存需要后端支持 -ctk / -ctv / -fa")
        (folder / "raw").mkdir(exist_ok=True)
        base = [str(bench), "-m", str(model), "-t", str(config["threads"]),
                "-ngl", str(ALL_LAYERS if gpu else 0), "-b", str(batch), "-r", "1", "-o", "json"]
        if ubatch is not None:
            base += ["-ub", str(ubatch)]
        if kv_cache != "f16":
            base += ["-ctk", kv_cache, "-ctv", kv_cache, "-fa", "on"]
        if flags.get("device"):
            base += ["-dev", config["device"] if gpu else "none"]
        if gpu and flags.get("verbose"):
            base.append("-v")
        combined = bool(flags.get("combined"))
        prompt, generation = config["prompt"], config["generation"]
        with _vram_counter(gpu) as read_vram:
            def sample(pid):
                _check_memory()
                if read_vram:
                    try:
                        used = read_vram(pid)
                    except (AttributeError, OSError):
                        return
                    if used:
                        run["peak_vram_bytes"] = max(run.get("peak_vram_bytes", 0), used)

            for i in range(config["repeats"] + 1):
                if cancel.is_set():
                    raise CancelledError
                if i == 0 and combined:
                    stage = "加载与联合验证"
                    args = ["-p", "0", "-n", "0", "-pg", f"{prompt},{generation}"]
                    expected = {(prompt, generation): "combined"}
                else:
                    stage = "独立测速" if i else "加载与短测"
                    p, n = (prompt, generation) if i else (min(8, prompt), min(4, generation))
                    args = ["-p", str(p), "-n", str(n)]
                    expected = {(p, 0): "prefill", (0, n): "decode"}
                result["stage"] = stage
                progress(stage, len(result["samples"]))
                _check_memory()
                run = dict(id=f"run-{i}" if i else "check", argv=base + args)
                result["runs"].append(run)
                try:
                    execute(folder, run, cancel, timeout=config["timeout"], sample_process=sample)
                finally:
                    if run.get("peak_rss_bytes"):
                        result["peak_mib"] = max(result["peak_mib"] or 0, run["peak_rss_bytes"] / 2**20)
                    if "peak_vram_bytes" in run:
                        result["vram_peak_mib"] = max(result["vram_peak_mib"] or 0, run["peak_vram_bytes"] / 2**20)
                        result["vram_note"] = (
                            "Windows 进程专用显存采样峰值" if os.name == "nt" else "Linux nvidia-smi 进程显存采样峰值"
                        )
                rates, backend = _read_result(folder, run, model, config, flags, expected)
                if result["backend"] and result["backend"] != backend:
                    raise ValueError("后端或模型参数在测试过程中发生变化")
                actual = config["device"] if not gpu or backend["offloaded_layers"] else None
                result.update(backend=backend, actual_device=actual, verified=combined)
                if i:
                    result["samples"].append(rates)
        result.update(status="completed", stage="已完成" if combined else "该长度未验证")
        progress(result["stage"], len(result["samples"]))
    except (CancelledError, KeyboardInterrupt):
        cancel.set()
        result.update(status="cancelled", error="用户已取消")
    except subprocess.TimeoutExpired:
        result["error"] = f"单次测试超过 {config['timeout']} 秒，已停止当前模型"
    except (ValueError, OSError, KeyError, TypeError, OverflowError, MemoryError, subprocess.SubprocessError) as exc:
        result["error"] = str(exc)
        if result["runs"] and result["runs"][-1].get("exit_code"):
            log = folder / result["runs"][-1]["stderr"]
            if log.is_file() and re.search(r"out of (?:device |host )?memory|failed to allocate|std::bad_alloc",
                                           log.read_text(encoding="utf8", errors="replace"), re.I):
                result["error"] = f"内存或显存分配失败。{exc}"
    return result
