"""Execute one optimizer candidate with one independent pp/tg sample."""

import json
import math
import re
import subprocess
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event

from .bench import DECODE, PHASES, PREFILL, check_model
from .runtime import execute


def _command(bench, config, flags):
    model = Path(config["model"])
    check_model(model)
    kv = config["kv_cache"]
    if kv not in ("f16", "q8_0", "q4_0"):
        raise ValueError("不支持的 KV 缓存类型")
    for field in ("threads", "batch", "gpu_layers"):
        if type(config[field]) is not int or config[field] < (0 if field == "gpu_layers" else 1):
            raise ValueError(f"无效参数 {field}")
    required = ["ngl", "batch", "json_output"]
    if kv != "f16":
        required.extend(["cache_type_k", "cache_type_v", "flash_attn"])
    missing = [key for key in required if not flags.get(key)]
    if missing:
        raise ValueError("llama-bench 缺少所需选项 " + ", ".join(missing))
    argv = [str(bench), "-m", str(model), "-t", str(config["threads"]),
            "-ngl", str(config["gpu_layers"]), "-b", str(config["batch"]),
            "-p", str(PREFILL), "-n", str(DECODE), "-r", "1", "-o", "json"]
    if config["gpu_layers"] == 0 and flags.get("device"):
        argv.extend(["-dev", "none"])
    if flags.get("cache_type_k"):
        argv.extend(["-ctk", kv])
    if flags.get("cache_type_v"):
        argv.extend(["-ctv", kv])
    if kv != "f16":
        argv.extend(["-fa", "on"])
    return argv


def _rates(raw, config, device_requested):
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("每次测试必须分别返回输入和生成结果")
    expected = dict(n_threads=config["threads"], n_batch=config["batch"],
                    n_gpu_layers=config["gpu_layers"], type_k=config["kv_cache"],
                    type_v=config["kv_cache"])
    rates = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("测试记录应为 JSON 对象")
        for key, value in expected.items():
            if type(row.get(key)) is not type(value) or row[key] != value:
                raise ValueError(f"返回的 {key} 与请求配置不一致")
        if Path(row.get("model_filename", "")) != Path(config["model"]):
            raise ValueError("返回的模型路径与请求不一致")
        if config["kv_cache"] != "f16" and row.get("flash_attn") not in (1, "on"):
            raise ValueError("量化 V 缓存未启用 Flash Attention")
        if config["gpu_layers"] and (row.get("devices") == "none" or row.get("backends") == "CPU"):
            raise ValueError("GPU 卸载配置返回了纯 CPU 结果")
        if device_requested and row.get("devices") != "none":
            raise ValueError("CPU 测试没有按要求禁用 GPU 设备")
        if any(type(row.get(key)) is not int for key in ("n_prompt", "n_gen")):
            raise ValueError("缺少 n_prompt 或 n_gen")
        phase = PHASES.get((row.get("n_prompt"), row.get("n_gen")))
        if not phase or phase in rates or row.get("n_depth", 0) != 0:
            raise ValueError(f"需要独立的 pp{PREFILL} 和 tg{DECODE} 结果")
        values = row.get("samples_ts", [row.get("avg_ts")])
        if not isinstance(values, list) or len(values) != 1:
            raise ValueError("每阶段应仅有一次测量")
        if "samples_ns" in row and (not isinstance(row["samples_ns"], list) or len(row["samples_ns"]) != 1):
            raise ValueError("samples_ns 与单次测量不符")
        rate = values[0]
        if type(rate) not in (int, float) or not 0 < rate < math.inf:
            raise ValueError(f"{phase} 缺少有效吞吐量")
        rates[phase] = float(rate)
    keys = ("build_commit", "build_number", "backends", "model_type", "cpu_info", "gpu_info",
            "devices", "type_k", "type_v", "flash_attn", "n_ubatch")
    backend = {key: rows[0].get(key) for key in keys}
    if any(rows[1].get(key) != value for key, value in backend.items()):
        raise ValueError("两阶段的后端或模型参数不一致")
    return {**rates, "backend": backend, "kv_cache": backend["type_k"]}


def measure(folder: Path, bench: Path, config: dict, name: str, cancel: Event, flags: dict) -> dict:
    """Keep raw stdout/stderr for failures and cancellations, never score partial results."""
    result = dict(id=name, status="failed", error=None, prefill=None, decode=None, backend=None, kv_cache=None,
                  peak_mib=None, argv=[], stdout=None, stderr=None, exit_code=None)
    try:
        if cancel.is_set():
            raise CancelledError
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError("无效测量文件名")
        result["argv"] = _command(bench, config, flags)
        execute(folder, result, cancel)
        raw = (folder / result["stdout"]).read_bytes()
        result.update(status="completed", **_rates(raw, config, "-dev" in result["argv"]))
    except (CancelledError, KeyboardInterrupt):
        result["status"] = "cancelled"
    except (ValueError, KeyError, TypeError, OSError, OverflowError, subprocess.SubprocessError) as exc:
        result["error"] = str(exc)
    if result.get("peak_rss_bytes"):
        result["peak_mib"] = result["peak_rss_bytes"] / 2**20
    return result
