"""Phase 4: Opt-in anonymized benchmark database, sanitizer, and leaderboard analytics."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path, PureWindowsPath
from urllib.error import URLError
from urllib.request import Request as UrlRequest, urlopen

from .bench import BATCH as E001_BATCH, DECODE as E001_DECODE, PREFILL as E001_PREFILL
from .gguf import safe_inspect_gguf
from .profiler import _atomic_write_json
from .runtime import now

SCHEMA = 1

# Standard llama.cpp quantization reference metadata (WikiText-2 relative perplexity increase & bits/weight).
QUANT_META: dict[str, dict] = {
    "Q2_K": {"bpw": 3.00, "ppl_delta_pct": 18.5, "quality_score": 74.0, "tier": "极限压缩"},
    "IQ3_XS": {"bpw": 3.30, "ppl_delta_pct": 9.2, "quality_score": 83.5, "tier": "低比特"},
    "Q3_K_S": {"bpw": 3.50, "ppl_delta_pct": 8.6, "quality_score": 84.2, "tier": "低比特"},
    "Q3_K_M": {"bpw": 3.89, "ppl_delta_pct": 4.4, "quality_score": 89.5, "tier": "低比特均衡"},
    "Q3_K_L": {"bpw": 4.27, "ppl_delta_pct": 3.1, "quality_score": 91.5, "tier": "低比特高质"},
    "Q4_0": {"bpw": 4.50, "ppl_delta_pct": 3.6, "quality_score": 90.8, "tier": "经典 4-bit"},
    "IQ4_XS": {"bpw": 4.25, "ppl_delta_pct": 2.4, "quality_score": 93.0, "tier": "紧凑 4-bit"},
    "Q4_K_S": {"bpw": 4.58, "ppl_delta_pct": 2.1, "quality_score": 93.6, "tier": "均衡 4-bit"},
    "Q4_K_M": {"bpw": 4.85, "ppl_delta_pct": 1.1, "quality_score": 95.8, "tier": "甜点推荐"},
    "Q5_0": {"bpw": 5.50, "ppl_delta_pct": 1.3, "quality_score": 95.5, "tier": "经典 5-bit"},
    "Q5_K_S": {"bpw": 5.54, "ppl_delta_pct": 0.85, "quality_score": 96.8, "tier": "高质 5-bit"},
    "Q5_K_M": {"bpw": 5.69, "ppl_delta_pct": 0.55, "quality_score": 97.6, "tier": "高精度推荐"},
    "Q6_K": {"bpw": 6.56, "ppl_delta_pct": 0.18, "quality_score": 99.1, "tier": "近无损"},
    "Q8_0": {"bpw": 8.50, "ppl_delta_pct": 0.04, "quality_score": 99.8, "tier": "几乎无损"},
    "FP16": {"bpw": 16.0, "ppl_delta_pct": 0.0, "quality_score": 100.0, "tier": "原生精度"},
    "F16": {"bpw": 16.0, "ppl_delta_pct": 0.0, "quality_score": 100.0, "tier": "原生精度"},
    "BF16": {"bpw": 16.0, "ppl_delta_pct": 0.0, "quality_score": 100.0, "tier": "原生精度"},
    "AWQ": {"bpw": 4.25, "ppl_delta_pct": 1.3, "quality_score": 95.4, "tier": "GPU 4-bit"},
    "GPTQ": {"bpw": 4.25, "ppl_delta_pct": 1.6, "quality_score": 94.8, "tier": "GPU 4-bit"},
    "MLX-4bit": {"bpw": 4.50, "ppl_delta_pct": 1.2, "quality_score": 95.6, "tier": "Apple 4-bit"},
}

# Reference street prices (CNY) for cost-performance calculations (tokens/s per 1000 CNY).
# Users can override any device price live in the UI or via CLI --price-cny.
DEFAULT_PRICES_CNY: dict[str, float] = {
    "12th Gen Intel(R) Core(TM) i5-12500H": 1200,
    "Intel Core i7-14700K": 2600,
    "Intel(R) Xeon(R) Platinum 8369B CPU @ 2.90GHz": 4200,
    "AMD Ryzen 7 7840HS": 1600,
    "AMD Ryzen 7 7800X3D": 2700,
    "AMD Ryzen 9 7950X": 3600,
    "Apple M3 Pro (12-Core)": 14500,
    "Apple M4 Max (16-Core)": 26000,
    "NVIDIA GeForce RTX 3060 Laptop GPU": 4800,
    "NVIDIA GeForce RTX 3060 12GB": 1900,
    "NVIDIA GeForce RTX 4060": 2300,
    "NVIDIA GeForce RTX 4060 Ti 16GB": 3400,
    "NVIDIA GeForce RTX 4070 Super": 4600,
    "NVIDIA GeForce RTX 3090": 5500,
    "NVIDIA GeForce RTX 4090": 13500,
    "NVIDIA T4": 4800,
    "NVIDIA L4": 17500,
    "NVIDIA A10": 16500,
    "NVIDIA L40S": 62000,
    "NVIDIA A100 40GB": 48000,
    "NVIDIA A100 80GB": 88000,
    "NVIDIA A100": 68000,
    "NVIDIA H100 80GB": 195000,
    "NVIDIA H100": 195000,
    "AMD Radeon RX 7800 XT": 3600,
    "Apple M4 Max GPU (40-Core)": 26000,
}

_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|[\\/]Users[\\/]|[\\/]home[\\/]|[\\/]root[\\/]|\\\\)")


def _clean_str(value, *, max_len: int = 120, fallback: str = "未知") -> str:
    if not isinstance(value, str):
        return fallback
    text = " ".join(value.strip().split())
    if not text or _PATH_RE.search(text) or "/" in text or "\\" in text:
        return fallback
    return text[:max_len]


def _clean_opt_str(value, *, max_len: int = 120) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.strip().split())
    if not text or _PATH_RE.search(text) or "/" in text or "\\" in text:
        return None
    return text[:max_len]


def _positive(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        return float(value)
    return None


def _nonneg(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def _os_family(raw: str | None) -> str:
    low = (raw or "").lower()
    if "win" in low:
        return "Windows"
    if "darwin" in low or "mac" in low:
        return "macOS"
    if "linux" in low:
        return "Linux"
    return "Other"


def _normalize_quant(raw: str | None, filename: str = "") -> str:
    for src in (raw or "", filename):
        m = re.search(
            r"\b(IQ[1-4]_[A-Z0-9]+|Q[2-8]_K_[SML]|Q[2-8]_[01K]|FP16|BF16|F16|F32|AWQ|GPTQ|MLX-4bit)\b",
            src,
            re.I,
        )
        if m:
            q = m.group(1).upper()
            return "MLX-4bit" if q == "MLX-4BIT" else q
    cleaned = _clean_opt_str(raw, max_len=32)
    return cleaned or "GGUF"


def _normalize_model_name(raw_name: str | None, quant: str = "") -> str:
    """Turn a local GGUF filename or metadata name into a clean, path-free model title."""
    base = PureWindowsPath(raw_name or "Unknown-Model").name
    base = re.sub(r"\.gguf$", "", base, flags=re.I)
    if quant:
        base = re.sub(rf"[-_. ]*{re.escape(quant)}$", "", base, flags=re.I)
    base = re.sub(r"[-_. ]*(?:iq[1-4]_[a-z0-9]+|q[2-8](?:_k(?:_[sml])?|_[01k])|f16|fp16|bf16)$", "", base, flags=re.I)
    base = re.sub(r"\s+", "-", base.strip())
    base = re.sub(r"-{2,}", "-", base).strip("-")
    base = re.sub(r"^qwen(\d)", r"Qwen\1", base, flags=re.I)
    base = re.sub(r"^llama[-_]?(\d)", r"Llama-\1", base, flags=re.I)
    base = re.sub(r"^deepseek", "DeepSeek", base, flags=re.I)
    base = re.sub(r"^gemma", "Gemma", base, flags=re.I)
    base = re.sub(r"^mistral", "Mistral", base, flags=re.I)
    base = re.sub(r"^phi[-_]?(\d)", r"Phi-\1", base, flags=re.I)
    base = re.sub(r"-instruct\b", "-Instruct", base, flags=re.I)
    base = re.sub(r"(\d+(?:\.\d+)?)b(?=-|$)", r"\1B", base, flags=re.I)
    return _clean_str(base, max_len=96, fallback="Unknown-Model")


def _infer_params_b(name: str, total_params: int | None = None) -> float | None:
    if isinstance(total_params, (int, float)) and total_params > 0:
        return round(total_params / 1e9, 2)
    m = re.search(r"(\d+(?:\.\d+)?)\s*B\b", name, re.I)
    if m:
        return round(float(m.group(1)), 2)
    return None


def _backend_from_device(actual_device: str | None, backend_str: str | None, gpu_layers: int) -> tuple[str, str]:
    """Return (device_type, backend_name) without misclassifying CPU runs on GPU builds."""
    dev = (actual_device or "").strip()
    if gpu_layers <= 0 or dev.lower() in ("", "cpu", "none"):
        return "cpu", "CPU"
    low = dev.lower()
    if low.startswith("vulkan"):
        return "gpu", "Vulkan"
    if low.startswith("cuda"):
        return "gpu", "CUDA"
    if low.startswith("metal") or low.startswith("mtl"):
        return "gpu", "Metal"
    if low.startswith("rocm") or low.startswith("hip"):
        return "gpu", "ROCm"
    if low.startswith("sycl"):
        return "gpu", "SYCL"
    b = (backend_str or "").strip()
    for token in ("CUDA", "Vulkan", "Metal", "ROCm", "SYCL"):
        if token.lower() in b.lower():
            return "gpu", token
    return "gpu", _clean_str(b, max_len=24, fallback="GPU")


def _lookup_price(device_name: str, explicit: float | None = None) -> float | None:
    if explicit is not None and _positive(explicit):
        return round(float(explicit), 2)
    if device_name in DEFAULT_PRICES_CNY:
        return DEFAULT_PRICES_CNY[device_name]
    low = device_name.strip().lower()
    if not low:
        return None
    for key, val in DEFAULT_PRICES_CNY.items():
        if key.lower() == low:
            return val
    # Pick the highest-overlap alphanumeric-boundary match in either direction
    # (prevents A10 matching A100, and lets "RTX 4060 Ti" prefer "RTX 4060 Ti 16GB" over "RTX 4060").
    best: tuple[tuple[int, int], float] | None = None
    for key, val in DEFAULT_PRICES_CNY.items():
        k_low = key.lower()
        if re.search(rf"(?<![a-z0-9]){re.escape(k_low)}(?![a-z0-9])", low):
            rank = (len(k_low), -abs(len(k_low) - len(low)))
        elif re.search(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])", k_low):
            rank = (len(low), -abs(len(k_low) - len(low)))
        else:
            continue
        if best is None or rank > best[0]:
            best = (rank, val)
    return best[1] if best is not None else None


def _fingerprint(entry: dict) -> str:
    hw = entry["hardware"]
    bk = entry["backend"]
    md = entry["model"]
    wl = entry["workload"]
    payload = [
        entry.get("source"),
        entry.get("source_type"),
        entry.get("source_id"),
        hw.get("device_type"),
        hw.get("device_name"),
        bk.get("framework"),
        bk.get("backend_name"),
        md.get("name"),
        md.get("quant"),
        wl.get("prompt"),
        wl.get("generation"),
        wl.get("threads"),
        wl.get("gpu_layers"),
        wl.get("kv_cache"),
    ]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return f"LB-{digest[:12]}"


def sanitize_entry(raw: dict, *, force_source: str | None = None) -> dict:
    """Validate and strictly strip any path/user/host sensitive info from an entry."""
    if not isinstance(raw, dict):
        raise ValueError("条目格式无效")
    hw_in = raw.get("hardware") if isinstance(raw.get("hardware"), dict) else {}
    bk_in = raw.get("backend") if isinstance(raw.get("backend"), dict) else {}
    md_in = raw.get("model") if isinstance(raw.get("model"), dict) else {}
    wl_in = raw.get("workload") if isinstance(raw.get("workload"), dict) else {}
    mt_in = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}

    decode_tps = _positive(mt_in.get("decode_tps"))
    if decode_tps is None:
        raise ValueError("缺少有效的 decode_tps 指标")
    prefill_tps = _positive(mt_in.get("prefill_tps"))

    device_type = "gpu" if hw_in.get("device_type") == "gpu" else "cpu"
    cpu = _clean_str(hw_in.get("cpu"), fallback="未知 CPU")
    gpu = _clean_opt_str(hw_in.get("gpu"))
    device_name = _clean_str(
        hw_in.get("device_name") or (gpu if device_type == "gpu" else cpu),
        fallback=gpu or cpu,
    )

    quant = _normalize_quant(md_in.get("quant"), md_in.get("name") or "")
    model_name = _normalize_model_name(md_in.get("name"), quant)
    qmeta = QUANT_META.get(quant) or {}
    bpw = _positive(md_in.get("bits_per_weight")) or qmeta.get("bpw")

    source = force_source or raw.get("source")
    if source not in ("local", "imported", "reference"):
        source = "imported"

    source_type = raw.get("source_type")
    if source_type not in ("fit", "e001", "tuning", "gpu", "external"):
        source_type = "external"

    source_id = _clean_opt_str(raw.get("source_id"), max_len=64) or ""
    sha_prefix = _clean_opt_str(md_in.get("sha256_prefix"), max_len=16)
    if sha_prefix and not re.fullmatch(r"[0-9a-fA-F]{6,16}", sha_prefix):
        sha_prefix = None

    price_cny = _lookup_price(device_name, _positive(raw.get("price_cny")))

    entry = {
        "schema": SCHEMA,
        "source": source,
        "published_at": _clean_str(raw.get("published_at") or now(), max_len=40, fallback=now()),
        "source_type": source_type,
        "source_id": source_id,
        "hardware": {
            "device_type": device_type,
            "device_name": device_name,
            "cpu": cpu,
            "cpu_cores": int(hw_in["cpu_cores"]) if _positive(hw_in.get("cpu_cores")) else None,
            "cpu_threads": int(hw_in["cpu_threads"]) if _positive(hw_in.get("cpu_threads")) else None,
            "gpu": gpu,
            "vram_gib": round(float(hw_in["vram_gib"]), 1) if _positive(hw_in.get("vram_gib")) else None,
            "ram_gib": round(float(hw_in["ram_gib"]), 1) if _positive(hw_in.get("ram_gib")) else None,
            "memory_bw_gbs": round(float(hw_in["memory_bw_gbs"]), 1) if _positive(hw_in.get("memory_bw_gbs")) else None,
            "os_family": _os_family(hw_in.get("os_family")),
        },
        "backend": {
            "framework": _clean_str(bk_in.get("framework"), max_len=32, fallback="llama.cpp"),
            "backend_name": _clean_str(bk_in.get("backend_name"), max_len=32, fallback="CPU" if device_type == "cpu" else "GPU"),
            "engine_version": _clean_opt_str(bk_in.get("engine_version"), max_len=32),
        },
        "model": {
            "name": model_name,
            "quant": quant,
            "bits_per_weight": round(float(bpw), 2) if bpw else None,
            "params_b": round(float(md_in["params_b"]), 2) if _positive(md_in.get("params_b")) else _infer_params_b(model_name),
            "weight_mib": round(float(md_in["weight_mib"]), 1) if _positive(md_in.get("weight_mib")) else None,
            "sha256_prefix": sha_prefix.lower() if sha_prefix else None,
        },
        "workload": {
            "prompt": int(wl_in["prompt"]) if _positive(wl_in.get("prompt")) else 512,
            "generation": int(wl_in["generation"]) if _positive(wl_in.get("generation")) else 128,
            "threads": int(wl_in["threads"]) if _positive(wl_in.get("threads")) else None,
            "batch": int(wl_in["batch"]) if _positive(wl_in.get("batch")) else None,
            "ubatch": int(wl_in["ubatch"]) if _positive(wl_in.get("ubatch")) else None,
            "depth": int(wl_in["depth"]) if _positive(wl_in.get("depth")) else 0,
            "kv_cache": _clean_str(wl_in.get("kv_cache") or "f16", max_len=16, fallback="f16").lower(),
            "gpu_layers": int(wl_in["gpu_layers"]) if _nonneg(wl_in.get("gpu_layers")) is not None else (0 if device_type == "cpu" else 999),
        },
        "metrics": {
            "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
            "decode_tps": round(decode_tps, 2),
            "peak_ram_mib": round(float(mt_in["peak_ram_mib"]), 1) if _positive(mt_in.get("peak_ram_mib")) else None,
            "peak_vram_mib": round(float(mt_in["peak_vram_mib"]), 1) if _positive(mt_in.get("peak_vram_mib")) else None,
            "repeats": int(mt_in["repeats"]) if _positive(mt_in.get("repeats")) else 1,
        },
        "price_cny": price_cny,
    }
    entry["id"] = _fingerprint(entry)
    return entry


def extract_from_fit(
    report: dict,
    *,
    profile: dict | None = None,
    price_cny: float | None = None,
) -> list[dict]:
    """Extract sanitized leaderboard entries from every completed row in a Fit (F-*) report."""
    if not isinstance(report, dict) or not report.get("rows"):
        return []
    res = report.get("resources") or {}
    cfg = report.get("config") or {}
    cpu_name = res.get("cpu") or "未知 CPU"
    ram_gib = round(res["total_mib"] / 1024.0, 1) if _positive(res.get("total_mib")) else None
    bw_gbs = ((profile or {}).get("summary") or {}).get("measured_read_gbs")
    devices_map = {d.get("id"): d for d in (res.get("devices") or []) if isinstance(d, dict)}
    first_gpu = (res.get("gpus") or [None])[0]

    entries: list[dict] = []
    for row in report["rows"]:
        if not isinstance(row, dict) or row.get("status") != "completed":
            continue
        dec = (row.get("decode") or {}).get("median")
        pre = (row.get("prefill") or {}).get("median")
        if not _positive(dec):
            continue
        bk = row.get("backend") or {}
        actual_dev = row.get("actual_device") or cfg.get("device") or "cpu"
        offloaded = bk.get("offloaded_layers")
        gpu_layers = int(offloaded) if _nonneg(offloaded) is not None else int(bk.get("n_gpu_layers") or 0)
        dev_type, backend_name = _backend_from_device(actual_dev, bk.get("backends"), gpu_layers)

        dev_meta = devices_map.get(actual_dev) or {}
        gpu_name = dev_meta.get("name") or bk.get("gpu_info") or first_gpu
        vram_gib = round(dev_meta["total_mib"] / 1024.0, 1) if _positive(dev_meta.get("total_mib")) else None

        weight_mib = (row.get("estimate") or {}).get("weights_mib")
        if not _positive(weight_mib) and _positive(bk.get("model_size")):
            weight_mib = bk["model_size"] / 2**20

        build_num = bk.get("build_number")
        engine_ver = f"b{build_num}" if build_num else None
        quant = _normalize_quant(row.get("quant"), PureWindowsPath(row.get("path") or row.get("name") or "").name)
        sha = row.get("sha256")

        raw_entry = {
            "source": "local",
            "source_type": "fit",
            "source_id": report.get("id") or "",
            "published_at": now(),
            "hardware": {
                "device_type": dev_type,
                "device_name": gpu_name if dev_type == "gpu" else cpu_name,
                "cpu": cpu_name,
                "cpu_threads": res.get("logical_threads"),
                "gpu": gpu_name,
                "vram_gib": vram_gib,
                "ram_gib": ram_gib,
                "memory_bw_gbs": bw_gbs,
                "os_family": report.get("os"),
            },
            "backend": {
                "framework": "llama.cpp",
                "backend_name": backend_name,
                "engine_version": engine_ver,
            },
            "model": {
                "name": row.get("name") or PureWindowsPath(row.get("path") or "").name,
                "quant": quant,
                "weight_mib": weight_mib,
                "sha256_prefix": sha[:12] if isinstance(sha, str) and len(sha) >= 12 else None,
            },
            "workload": {
                "prompt": cfg.get("prompt", 512),
                "generation": cfg.get("generation", 128),
                "threads": bk.get("n_threads") or cfg.get("threads"),
                "batch": bk.get("n_batch") or cfg.get("batch") or 512,
                "ubatch": bk.get("n_ubatch") or cfg.get("ubatch"),
                "kv_cache": bk.get("type_k") or cfg.get("kv_cache") or "f16",
                "gpu_layers": 0 if dev_type == "cpu" else gpu_layers,
            },
            "metrics": {
                "prefill_tps": pre,
                "decode_tps": dec,
                "peak_ram_mib": row.get("peak_mib"),
                "peak_vram_mib": row.get("vram_peak_mib"),
                "repeats": row.get("done") or cfg.get("repeats") or 1,
            },
            "price_cny": price_cny,
        }
        entries.append(sanitize_entry(raw_entry, force_source="local"))
    return entries


def extract_from_e001(
    detail: dict,
    *,
    profile: dict | None = None,
    price_cny: float | None = None,
) -> list[dict]:
    """Extract the best completed thread point from an E001 benchmark record."""
    if not isinstance(detail, dict) or detail.get("status") != "completed":
        return []
    summary = [r for r in (detail.get("summary") or []) if r.get("complete") is True]
    dec_rows = [r for r in summary if r.get("phase") == "decode" and _positive(r.get("median_tokens_per_s"))]
    if not dec_rows:
        return []
    best_dec = max(dec_rows, key=lambda r: r["median_tokens_per_s"])
    threads = best_dec["threads"]
    pre_row = next((r for r in summary if r.get("phase") == "prefill" and r.get("threads") == threads), None)
    if not pre_row:
        pre_rows = [r for r in summary if r.get("phase") == "prefill" and _positive(r.get("median_tokens_per_s"))]
        pre_row = max(pre_rows, key=lambda r: r["median_tokens_per_s"], default=None)

    env = detail.get("environment") or {}
    bk = detail.get("backend") or {}
    model_path_str = detail.get("model") or ""
    model_path = Path(model_path_str) if model_path_str else None
    gguf = safe_inspect_gguf(model_path) if (model_path and model_path.is_file()) else None
    filename = PureWindowsPath(model_path_str).name

    ram_bytes = env.get("memory_bytes")
    bw_gbs = ((profile or {}).get("summary") or {}).get("measured_read_gbs")
    gpus = env.get("gpus") or []
    first_gpu = gpus[0].get("name") if (gpus and isinstance(gpus[0], dict)) else None
    vram_bytes = gpus[0].get("vram_bytes") if (gpus and isinstance(gpus[0], dict)) else None
    build_num = bk.get("build_number")
    weight_bytes = (gguf or {}).get("weight_bytes") or detail.get("model_bytes")
    workload = detail.get("workload") or {}

    raw_entry = {
        "source": "local",
        "source_type": "e001",
        "source_id": detail.get("id") or "",
        "published_at": now(),
        "hardware": {
            "device_type": "cpu",
            "device_name": env.get("cpu") or bk.get("cpu_info") or "未知 CPU",
            "cpu": env.get("cpu") or bk.get("cpu_info") or "未知 CPU",
            "cpu_cores": env.get("physical_cores"),
            "cpu_threads": env.get("logical_threads"),
            "gpu": first_gpu,
            "vram_gib": round(vram_bytes / 2**30, 1) if _positive(vram_bytes) else None,
            "ram_gib": round(ram_bytes / 2**30, 1) if _positive(ram_bytes) else None,
            "memory_bw_gbs": bw_gbs,
            "os_family": env.get("os"),
        },
        "backend": {
            "framework": "llama.cpp",
            "backend_name": "CPU",
            "engine_version": f"b{build_num}" if build_num else None,
        },
        "model": {
            "name": (gguf or {}).get("name") or filename,
            "quant": _normalize_quant((gguf or {}).get("quant_type") or bk.get("model_type"), filename),
            "bits_per_weight": (gguf or {}).get("bits_per_weight"),
            "params_b": _infer_params_b(filename, (gguf or {}).get("total_params")),
            "weight_mib": round(weight_bytes / 2**20, 1) if _positive(weight_bytes) else None,
        },
        "workload": {
            "prompt": workload.get("prompt", E001_PREFILL),
            "generation": workload.get("generation", E001_DECODE),
            "depth": workload.get("depth", 0),
            "threads": threads,
            "batch": workload.get("batch", E001_BATCH),
            "ubatch": bk.get("n_ubatch") or workload.get("ubatch"),
            "kv_cache": "f16",
            "gpu_layers": 0,
        },
        "metrics": {
            "prefill_tps": pre_row["median_tokens_per_s"] if pre_row else None,
            "decode_tps": best_dec["median_tokens_per_s"],
            "peak_ram_mib": detail.get("peak_mib"),
            "peak_vram_mib": None,
            "repeats": best_dec.get("count") or detail.get("repeats") or 1,
        },
        "price_cny": price_cny,
    }
    return [sanitize_entry(raw_entry, force_source="local")]


def extract_from_tuning(
    record: dict,
    *,
    profile: dict | None = None,
    price_cny: float | None = None,
) -> list[dict]:
    """Extract the verified winning configuration from a Phase 3 Tuning (T-*) run."""
    if not isinstance(record, dict) or record.get("status") != "completed":
        return []
    result = record.get("result") or {}
    winner_id = result.get("winner")
    cands = record.get("candidates") or []
    winner = next((c for c in cands if c.get("id") == winner_id), None)
    if not winner or not isinstance(winner.get("validation"), dict):
        return []
    val = winner["validation"]
    if not val.get("eligible") or not _positive(val.get("decode")):
        return []

    cfg = winner["config"]
    env = record.get("environment") or {}
    models = record.get("models") or {}
    minfo = models.get(cfg["model"]) or {}
    filename = PureWindowsPath(cfg["model"]).name
    gpu_layers = int(cfg.get("gpu_layers") or 0)

    # Check sample backend metadata if recorded
    sample_bk = {}
    for s in winner.get("samples") or []:
        if isinstance(s.get("backend"), dict) and s["backend"]:
            sample_bk = s["backend"]
            break

    caps_gpu = (env.get("gpus") or [None])[0]
    first_gpu = caps_gpu.get("name") if isinstance(caps_gpu, dict) else None
    vram_bytes = caps_gpu.get("vram_bytes") if isinstance(caps_gpu, dict) else None
    ram_bytes = env.get("memory_bytes")
    bw_gbs = ((profile or {}).get("summary") or {}).get("measured_read_gbs")

    dev_str = sample_bk.get("devices") or ("GPU" if gpu_layers > 0 else "cpu")
    dev_type, backend_name = _backend_from_device(dev_str, sample_bk.get("backends"), gpu_layers)
    gpu_name = sample_bk.get("gpu_info") or first_gpu
    build_num = sample_bk.get("build_number")
    weight_bytes = minfo.get("weight_bytes") or minfo.get("file_bytes")

    settings = record.get("settings") or {}
    raw_entry = {
        "source": "local",
        "source_type": "tuning",
        "source_id": record.get("id") or "",
        "published_at": now(),
        "hardware": {
            "device_type": dev_type,
            "device_name": (gpu_name if dev_type == "gpu" and gpu_name else env.get("cpu") or "未知 CPU"),
            "cpu": env.get("cpu") or "未知 CPU",
            "cpu_cores": env.get("physical_cores"),
            "cpu_threads": env.get("logical_threads"),
            "gpu": gpu_name,
            "vram_gib": round(vram_bytes / 2**30, 1) if _positive(vram_bytes) else None,
            "ram_gib": round(ram_bytes / 2**30, 1) if _positive(ram_bytes) else None,
            "memory_bw_gbs": bw_gbs,
            "os_family": env.get("os"),
        },
        "backend": {
            "framework": "llama.cpp",
            "backend_name": backend_name,
            "engine_version": f"b{build_num}" if build_num else None,
        },
        "model": {
            "name": minfo.get("name") or filename,
            "quant": _normalize_quant(minfo.get("quant_type"), filename),
            "bits_per_weight": minfo.get("bits_per_weight"),
            "params_b": _infer_params_b(filename, minfo.get("total_params")),
            "weight_mib": round(weight_bytes / 2**20, 1) if _positive(weight_bytes) else None,
        },
        "workload": {
            "prompt": settings.get("prompt", E001_PREFILL),
            "generation": settings.get("generation", E001_DECODE),
            "depth": settings.get("depth", 0),
            "threads": cfg.get("threads"),
            "batch": cfg.get("batch"),
            "ubatch": sample_bk.get("n_ubatch") or settings.get("ubatch"),
            "kv_cache": cfg.get("kv_cache") or "f16",
            "gpu_layers": gpu_layers,
        },
        "metrics": {
            "prefill_tps": val.get("prefill"),
            "decode_tps": val.get("decode"),
            "peak_ram_mib": val.get("peak_mib"),
            "peak_vram_mib": None,
            "repeats": (record.get("settings") or {}).get("repeats") or 1,
        },
        "price_cny": price_cny,
    }
    return [sanitize_entry(raw_entry, force_source="local")]


def extract_from_gpu_run(
    run: dict,
    *,
    gpu_profile: dict | None = None,
    price_cny: float | None = None,
) -> list[dict]:
    """Extract the fastest completed single-GPU row from a GR-* GPU experiment record."""
    if not isinstance(run, dict) or run.get("kind") not in ("single", "standard"):
        return []
    valid = [r for r in (run.get("rows") or []) if isinstance(r, dict) and not r.get("error") and _positive(r.get("decode"))]
    if not valid:
        return []
    best = max(valid, key=lambda r: r["decode"])
    bk = best.get("backend") or {}
    config = run.get("config") or {}
    devs = run.get("devices") or [{}]
    dev0 = devs[0] if devs else {}
    gpu_name = run.get("device_name") or dev0.get("name") or "NVIDIA GPU"
    vram_mib = dev0.get("memory_total_mib")
    bw_gbs = ((gpu_profile or {}).get("summary") or {}).get("measured_read_gbs")
    offloaded = best.get("offloaded")
    gpu_layers = int(offloaded) if _nonneg(offloaded) is not None else int(best.get("layers") or 999)
    _, backend_name = _backend_from_device(run.get("backend"), bk.get("backends"), gpu_layers)

    model_str = run.get("model") or ""
    filename = PureWindowsPath(model_str).name
    minfo = run.get("model_info") or {}
    if not minfo and model_str and Path(model_str).is_file():
        minfo = safe_inspect_gguf(Path(model_str)) or {}
    weight_bytes = minfo.get("weight_bytes") or run.get("model_bytes")
    build_num = bk.get("build_number")
    os_name = "Windows" if os.name == "nt" else "Linux"

    raw_entry = {
        "source": "local",
        "source_type": "gpu",
        "source_id": run.get("id") or "",
        "published_at": now(),
        "hardware": {
            "device_type": "gpu",
            "device_name": gpu_name,
            "cpu": "NVIDIA GPU Host",
            "gpu": gpu_name,
            "vram_gib": round(vram_mib / 1024.0, 1) if _positive(vram_mib) else None,
            "memory_bw_gbs": bw_gbs,
            "os_family": os_name,
        },
        "backend": {
            "framework": "llama.cpp",
            "backend_name": backend_name,
            "engine_version": f"b{build_num}" if build_num else None,
        },
        "model": {
            "name": minfo.get("name") or filename,
            "quant": _normalize_quant(minfo.get("quant_type") or bk.get("model_type"), filename),
            "bits_per_weight": minfo.get("bits_per_weight"),
            "params_b": _infer_params_b(filename, minfo.get("total_params")),
            "weight_mib": round(weight_bytes / 2**20, 1) if _positive(weight_bytes) else None,
        },
        "workload": {
            "prompt": config.get("prompt") or run.get("prompt_tokens") or E001_PREFILL,
            "generation": config.get("generation") or run.get("generated_tokens") or E001_DECODE,
            "depth": config.get("depth", 0),
            "threads": run.get("threads"),
            "batch": best.get("batch"),
            "ubatch": bk.get("n_ubatch") or config.get("ubatch"),
            "kv_cache": bk.get("type_k") or config.get("kv_cache") or "f16",
            "gpu_layers": gpu_layers,
        },
        "metrics": {
            "prefill_tps": best.get("prefill"),
            "decode_tps": best.get("decode"),
            "peak_ram_mib": None,
            "peak_vram_mib": best.get("peak_mib"),
            "repeats": run.get("repeats") or config.get("repeats") or 1,
        },
        "price_cny": price_cny,
    }
    return [sanitize_entry(raw_entry, force_source="local")]


def submit_remote(entries: list[dict], url: str, timeout: float = 8.0) -> dict:
    """Optionally push sanitized entries to a community leaderboard endpoint."""
    payload = json.dumps({"schema": SCHEMA, "app": "InferLab", "entries": entries}, ensure_ascii=False).encode("utf-8")
    req = UrlRequest(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "InferLab/1.0"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            return {"ok": 200 <= resp.status < 300, "status": resp.status}
    except (OSError, URLError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}


class LeaderboardStore:
    """Local + imported + reference anonymized benchmark database."""

    def __init__(self, output: Path, seed_path: Path | None = None):
        self.folder = output / "leaderboard"
        self.file = self.folder / "entries.json"
        self.seed_path = seed_path

    def _load_seed(self) -> list[dict]:
        if not self.seed_path or not self.seed_path.is_file():
            return []
        try:
            raw = json.loads(self.seed_path.read_text(encoding="utf-8-sig"))
            items = raw.get("entries", raw) if isinstance(raw, dict) else raw
            if not isinstance(items, list):
                return []
            out = []
            for item in items:
                try:
                    out.append(sanitize_entry(item, force_source="reference"))
                except ValueError:
                    continue
            return out
        except (OSError, ValueError):
            return []

    def _load_user(self) -> list[dict]:
        if not self.file.is_file():
            return []
        try:
            raw = json.loads(self.file.read_text(encoding="utf-8"))
            items = raw.get("entries", raw) if isinstance(raw, dict) else raw
            if not isinstance(items, list):
                return []
            out = []
            for item in items:
                try:
                    src = item.get("source") if isinstance(item, dict) else "local"
                    if src not in ("local", "imported"):
                        src = "local"
                    out.append(sanitize_entry(item, force_source=src))
                except ValueError:
                    continue
            return out
        except (OSError, ValueError):
            return []

    def _save_user(self, entries: list[dict]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self.file, {"schema": SCHEMA, "updated_at": now(), "entries": entries})

    def list(self, *, include_reference: bool = True) -> list[dict]:
        user = self._load_user()
        seen = {e["id"] for e in user}
        combined = list(user)
        if include_reference:
            for ref in self._load_seed():
                if ref["id"] not in seen:
                    combined.append(ref)
                    seen.add(ref["id"])
        combined.sort(key=lambda e: (e["source"] != "local", -(e["metrics"]["decode_tps"] or 0)))
        return combined

    def publish(self, entries: list[dict], *, push_remote: bool = False) -> dict:
        if not entries:
            raise ValueError("没有可发布的完整实测记录")
        sanitized = [sanitize_entry(e, force_source="local") for e in entries]
        existing = self._load_user()
        by_id = {e["id"]: e for e in existing}
        added = 0
        updated = 0
        for item in sanitized:
            if item["id"] in by_id:
                updated += 1
            else:
                added += 1
            by_id[item["id"]] = item
        self._save_user(list(by_id.values()))
        remote_result = None
        remote_url = os.environ.get("INFERLAB_LEADERBOARD_URL", "").strip()
        if push_remote and remote_url:
            remote_result = submit_remote(sanitized, remote_url)
        return {
            "added": added,
            "updated": updated,
            "entries": sanitized,
            "remote": remote_result,
        }

    def delete(self, entry_id: str) -> bool:
        existing = self._load_user()
        kept = [e for e in existing if e["id"] != entry_id]
        if len(kept) == len(existing):
            return False
        self._save_user(kept)
        return True

    def export_bundle(self, *, include_reference: bool = False) -> dict:
        entries = self.list(include_reference=include_reference) if include_reference else self._load_user()
        return {
            "schema": SCHEMA,
            "app": "InferLab",
            "exported_at": now(),
            "count": len(entries),
            "entries": entries,
        }

    def import_bundle(self, payload: dict | list) -> dict:
        items = payload.get("entries") if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            raise ValueError("导入数据必须包含 entries 数组")
        existing = self._load_user()
        by_id = {e["id"]: e for e in existing}
        imported = 0
        skipped = 0
        for raw in items:
            try:
                src = raw.get("source") if isinstance(raw, dict) else None
                if src == "reference":
                    skipped += 1
                    continue
                clean = sanitize_entry(raw, force_source="imported")
            except ValueError:
                skipped += 1
                continue
            by_id[clean["id"]] = clean
            imported += 1
        self._save_user(list(by_id.values()))
        return {"imported": imported, "skipped": skipped, "total_user": len(by_id)}

    def payload(self) -> dict:
        entries = self.list(include_reference=True)
        counts = {"local": 0, "imported": 0, "reference": 0}
        for e in entries:
            counts[e["source"]] = counts.get(e["source"], 0) + 1
        return {
            "schema": SCHEMA,
            "entries": entries,
            "counts": counts,
            "quant_meta": QUANT_META,
            "default_prices_cny": DEFAULT_PRICES_CNY,
            "remote_configured": bool(os.environ.get("INFERLAB_LEADERBOARD_URL", "").strip()),
        }
