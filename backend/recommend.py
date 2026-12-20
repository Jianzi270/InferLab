"""Hardware-aware server tier classifier and recommended model/workload planner."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

from .bench import gguf_header
from .fit_catalog import _RAM_OVERHEAD, _RAM_RESERVE, _VRAM_OVERHEAD, _VRAM_RESERVE, resources

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRESETS_PATH = ROOT / "benchmarks" / "model_presets.json"
_MIB = 2**20
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def load_presets(path: Path = DEFAULT_PRESETS_PATH) -> list[dict]:
    """Load curated downloadable GGUF presets."""
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    return [row for row in raw if isinstance(row, dict) and row.get("id") and row.get("filename")]


def query_nvidia_vram() -> list[dict]:
    """Query total and free VRAM (MiB) from nvidia-smi for GPU-aware planning even before llama-bench."""
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            encoding="utf-8",
            errors="replace",
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        idx, name, total_s, free_s = parts[0], parts[1], parts[2], parts[3]
        total = int(float(total_s)) if re.fullmatch(r"\d+(?:\.\d+)?", total_s) else None
        free = int(float(free_s)) if re.fullmatch(r"\d+(?:\.\d+)?", free_s) else None
        out.append({"index": idx, "name": name, "total_mib": total, "free_mib": free})
    return out


def mirror_urls(preset: dict, mirror: str = "auto") -> list[tuple[str, str]]:
    """Return ordered list of (mirror_label, url) for a preset."""
    repo = preset.get("hf_repo") or ""
    fname = preset.get("filename") or ""
    ms_repo = preset.get("modelscope_repo")
    custom_env = (os.environ.get("INFERLAB_HF_ENDPOINT") or os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/")

    urls: list[tuple[str, str]] = []

    def add(label: str, url: str):
        if url and all(u != url for _, u in urls):
            urls.append((label, url))

    if mirror.startswith("http://") or mirror.startswith("https://"):
        base = mirror.rstrip("/")
        if repo and fname:
            add("custom", f"{base}/{repo}/resolve/main/{fname}")
        return urls

    if custom_env and mirror == "auto" and repo and fname:
        add("env-mirror", f"{custom_env}/{repo}/resolve/main/{fname}")

    hf_mirror_url = f"https://hf-mirror.com/{repo}/resolve/main/{fname}" if (repo and fname) else ""
    hf_official_url = f"https://huggingface.co/{repo}/resolve/main/{fname}" if (repo and fname) else ""
    ms_url = f"https://modelscope.cn/models/{ms_repo}/resolve/master/{fname}" if (ms_repo and fname) else ""

    if mirror == "hf-mirror":
        add("hf-mirror", hf_mirror_url)
        add("huggingface", hf_official_url)
    elif mirror == "huggingface":
        add("huggingface", hf_official_url)
        add("hf-mirror", hf_mirror_url)
    elif mirror == "modelscope":
        add("modelscope", ms_url)
        add("hf-mirror", hf_mirror_url)
        add("huggingface", hf_official_url)
    else:
        # auto: try hf-mirror first (fast in CN & globally accessible), fallback to official HuggingFace & ModelScope
        add("hf-mirror", hf_mirror_url)
        add("huggingface", hf_official_url)
        add("modelscope", ms_url)
    return urls


def _estimate_preset(
    preset: dict,
    *,
    gpu: bool,
    prompt: int,
    generation: int,
    kv_cache: str = "f16",
    linux: bool = False,
) -> dict:
    """Compute exact estimated weight, KV cache, RAM, and VRAM footprint (MiB)."""
    weights = int(math.ceil(preset.get("size_mib") or (preset["params_b"] * 1e9 * preset["bits_per_weight"] / 8 / _MIB)))
    tokens = prompt + generation
    padded = (tokens + 255) // 256 * 256
    layers = int(preset["n_layers"])
    heads = int(preset["head_count_kv"])
    head_dim = int(preset["head_dim"])
    kv_elem_bytes = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}.get(kv_cache, 2.0)
    kv_mib = math.ceil(padded * layers * heads * (head_dim * 2) * kv_elem_bytes / _MIB)
    if gpu:
        vram_mib = weights + kv_mib + _VRAM_OVERHEAD + _VRAM_RESERVE
        ram_mib = (weights + _RAM_OVERHEAD) if linux else (math.ceil(weights / 5) + _RAM_OVERHEAD + _RAM_RESERVE)
    else:
        vram_mib = 0
        ram_mib = weights + kv_mib + _RAM_OVERHEAD + _RAM_RESERVE
    return {
        "weights_mib": weights,
        "kv_mib": kv_mib,
        "ram_mib": ram_mib,
        "vram_mib": vram_mib,
    }


def _recommended_threads(hw: dict, *, gpu: bool) -> int:
    logical = int(hw.get("logical_threads") or os.cpu_count() or 4)
    physical = int(hw.get("physical_cores") or max(1, logical // 2))
    topo = hw.get("topology") or {}
    # On hybrid Intel CPUs, prefer P-Core count or 8 threads; on GPU offload, 4-8 host threads is optimal.
    if gpu:
        return max(1, min(8, physical, logical))
    if topo.get("hybrid") and topo.get("core_classes"):
        p_threads = topo["core_classes"][0].get("logical_threads") or physical
        return max(1, min(p_threads, logical))
    # On large CPU servers (32-128 cores), physical cores capped at 32 avoids NUMA thrashing on single-stream decode
    return max(1, min(physical, 32, logical))


def _select_compute_target(hw: dict, caps: dict, info: dict, requested_device: str = "auto") -> dict:
    """Resolve active GPU/CPU compute target, VRAM budget, and backend readiness."""
    backend_devices = info.get("devices") or []
    hw_gpus = hw.get("gpus") or []
    nv_live = query_nvidia_vram() if not backend_devices and any("nvidia" in (g.get("name") or "").lower() for g in hw_gpus) else []

    if requested_device == "cpu":
        return {
            "mode": "cpu",
            "device": "cpu",
            "device_name": info.get("cpu") or "CPU",
            "vram_total_mib": None,
            "vram_free_mib": None,
            "backend_ready": bool(info.get("bench_path")),
            "backend_action": None if info.get("bench_path") else "未检测到 llama-bench，请配置 INFERLAB_BENCH 或放入 .tools/",
        }

    # Explicit backend device requested (e.g. CUDA0 / Vulkan0)
    if requested_device != "auto":
        matched = next((d for d in backend_devices if d["id"] == requested_device), None)
        if not matched:
            available = ", ".join(d["id"] for d in backend_devices) or "无"
            raise ValueError(f"当前后端未列出设备 {requested_device}（可用：{available}；也可使用 cpu）")
        total = matched.get("total_mib")
        free = matched.get("free_mib") if matched.get("free_mib") is not None else (
            int(total * 0.9) if total else None
        )
        return {
            "mode": "gpu",
            "device": matched["id"],
            "device_name": matched["name"],
            "vram_total_mib": total,
            "vram_free_mib": free,
            "backend_ready": bool(info.get("bench_path")),
            "backend_action": None,
        }

    # Auto-pick the strongest GPU device listed by llama-bench (prefer CUDA/ROCm over Vulkan, then highest free/total VRAM)
    if backend_devices:
        def _rank(d):
            did = (d.get("id") or "").lower()
            proto = 3 if did.startswith("cuda") else (2 if did.startswith(("rocm", "hip", "metal")) else 1)
            mem = d.get("free_mib") if d.get("free_mib") is not None else (d.get("total_mib") or 0)
            return (mem, proto)

        best_gpu = max(backend_devices, key=_rank)
        total = best_gpu.get("total_mib")
        free = best_gpu.get("free_mib")
        # Fall back to hardware GPU VRAM if backend didn't report MiB
        if total is None:
            hw_match = next((g for g in hw_gpus if g.get("vram_bytes") and best_gpu["name"].lower() in g["name"].lower()), None)
            if hw_match:
                total = hw_match["vram_bytes"] // _MIB
        if free is None and total is not None:
            free = int(total * 0.9)
        available_mib = free if free is not None else (total or 0)
        if available_mib >= 2048:
            return {
                "mode": "gpu",
                "device": best_gpu["id"],
                "device_name": best_gpu["name"],
                "vram_total_mib": total,
                "vram_free_mib": free,
                "backend_ready": bool(info.get("bench_path")),
                "backend_action": None,
            }
        # The GPU is present but busy (or too small for any useful model): plan on CPU with a clear note.
        return {
            "mode": "cpu",
            "device": "cpu",
            "device_name": info.get("cpu") or "CPU",
            "vram_total_mib": None,
            "vram_free_mib": None,
            "backend_ready": bool(info.get("bench_path")),
            "backend_action": (
                f"检测到 GPU（{best_gpu['name']}），但可用显存不足 2048 MiB"
                f"（当前 {free if free is not None else '未知'} MiB）；已按 CPU 规划。"
                f"释放显存后重试，或显式指定 --device {best_gpu['id']}。"
            ),
        }

    # Hardware has a discrete GPU (>= 3.5 GiB), even if llama-bench is CPU-only or missing
    discrete_vram = []
    for nv in nv_live:
        if nv.get("total_mib") and nv["total_mib"] >= 3500:
            discrete_vram.append((nv["name"], nv["total_mib"], nv.get("free_mib") or int(nv["total_mib"] * 0.9)))
    if not discrete_vram:
        for g in hw_gpus:
            if g.get("vram_bytes") and g["vram_bytes"] >= 3500 * _MIB:
                tot = g["vram_bytes"] // _MIB
                discrete_vram.append((g["name"], tot, int(tot * 0.9)))

    if discrete_vram:
        name, total, free = max(discrete_vram, key=lambda x: x[1])
        return {
            "mode": "gpu",
            "device": "CUDA0" if "nvidia" in name.lower() else "Vulkan0",
            "device_name": name,
            "vram_total_mib": total,
            "vram_free_mib": free,
            "backend_ready": False,
            "backend_action": (
                f"检测到 {name}（{total / 1024:.1f} GiB 显存），但当前 llama-bench 未启用 GPU 后端。"
                "请放入 CUDA/Vulkan 版 llama-bench（或设置 INFERLAB_BENCH），也可切换 --device cpu 先跑纯 CPU 检验。"
            ),
        }

    # GPUs were seen (e.g. via lspci) but VRAM is unknown and the backend lists no device:
    # stay on CPU but explain what is missing instead of silently ignoring the GPU.
    if hw_gpus:
        names = "、".join(str(g.get("name") or "GPU") for g in hw_gpus[:2])
        return {
            "mode": "cpu",
            "device": "cpu",
            "device_name": info.get("cpu") or "CPU",
            "vram_total_mib": None,
            "vram_free_mib": None,
            "backend_ready": bool(info.get("bench_path")),
            "backend_action": (
                f"检测到 GPU（{names}），但无法读取显存且当前 llama-bench 未列出 GPU 设备；已按 CPU 规划。"
                "如已安装 CUDA/Vulkan 版 llama-bench，请确认它能列出设备；否则先运行 ./inferlab.sh bootstrap。"
            ),
        }

    # Pure CPU server
    return {
        "mode": "cpu",
        "device": "cpu",
        "device_name": info.get("cpu") or "CPU",
        "vram_total_mib": None,
        "vram_free_mib": None,
        "backend_ready": bool(info.get("bench_path")),
        "backend_action": None if info.get("bench_path") else "未找到 llama-bench，请放入 .tools/ 或设置 INFERLAB_BENCH。",
    }


def _classify_tier(mode: str, vram_mib: int | None, ram_mib: int | None) -> tuple[str, str, int, int]:
    """Return (tier_id, tier_label, default_prompt, default_generation)."""
    if mode == "gpu":
        v = vram_mib or 0
        if v >= 58000:
            return "gpu_80g_plus", "顶级 GPU 服务器（64 GiB+ 显存）", 2048, 256
        if v >= 30000:
            return "gpu_40g_48g", "高显存 GPU 服务器（32–48 GiB 显存）", 2048, 256
        if v >= 20000:
            return "gpu_24g", "旗舰单卡服务器（20–24 GiB 显存）", 1024, 256
        if v >= 13000:
            return "gpu_16g", "大显存单卡（16 GiB 显存）", 1024, 128
        if v >= 7000:
            return "gpu_8g_12g", "主流 GPU（8–12 GiB 显存）", 512, 128
        if v >= 4500:
            return "gpu_6g", "入门独显 / 移动卡（6 GiB 显存）", 512, 128
        return "gpu_4g", "轻量独显（4 GiB 显存）", 512, 128

    r = ram_mib or 0
    if r >= 96000:
        return "cpu_high_mem", "大内存 CPU 服务器（96 GiB+ RAM）", 512, 128
    if r >= 24000:
        return "cpu_workstation", "标准 CPU 服务器（24–64 GiB RAM）", 512, 128
    if r >= 10000:
        return "cpu_standard", "常规 CPU 主机（12–24 GiB RAM）", 512, 128
    return "cpu_light", "轻量 CPU 实例（<12 GiB 可用内存）", 512, 128


def _match_local_file(preset: dict, local_paths: list[Path]) -> Path | None:
    """Match an already-downloaded local GGUF file to a preset by filename (case-insensitive)."""
    target = (preset.get("filename") or "").lower()
    alt_stem = f"{preset['name']}-{preset['quant']}".lower().replace(" ", "-")
    for path in local_paths:
        if not path.is_file() or not gguf_header(path):
            continue
        name = path.name.lower()
        if name == target or name == alt_stem + ".gguf":
            return path
    return None


def recommend_plan(
    hw: dict,
    caps: dict,
    local_paths: list[Path],
    *,
    presets_path: Path = DEFAULT_PRESETS_PATH,
    device: str = "auto",
    prompt: int | None = None,
    generation: int | None = None,
    batch: int = 512,
    ubatch: int | None = None,
    kv_cache: str = "f16",
    mirror: str = "auto",
) -> dict:
    """Analyze server hardware and return recommended model presets, configs, and fit details."""
    if prompt is not None and not (1 <= prompt <= 131072):
        raise ValueError("输入长度必须在 1 到 131072 之间")
    if generation is not None and not (1 <= generation <= 32768):
        raise ValueError("生成长度必须在 1 到 32768 之间")
    if not (1 <= batch <= 8192):
        raise ValueError("Batch 大小必须在 1 到 8192 之间")
    if ubatch is not None and not (1 <= ubatch <= batch):
        raise ValueError(f"微批大小必须在 1 到 {batch} 之间")
    if kv_cache not in ("f16", "q8_0", "q4_0"):
        raise ValueError("KV 缓存精度仅支持 f16 / q8_0 / q4_0")
    info = resources(hw, caps)
    target = _select_compute_target(hw, caps, info, requested_device=device)
    gpu = target["mode"] == "gpu"
    avail_ram = info.get("available_mib")
    total_ram = info.get("total_mib")
    free_vram = target.get("vram_free_mib")
    total_vram = target.get("vram_total_mib")
    vram_budget = free_vram if free_vram is not None else (int(total_vram * 0.9) if total_vram else None)
    vram_estimated = False
    if gpu and vram_budget is None:
        vram_budget = 4096  # unknown VRAM: plan conservatively instead of treating it as unlimited
        vram_estimated = True

    # Classify tier based on total VRAM (or total RAM on CPU) for stable sizing; available memory only gates fits.
    tier_id, tier_label, default_prompt, default_gen = _classify_tier(
        target["mode"], total_vram or vram_budget, total_ram or avail_ram
    )
    use_prompt = prompt if prompt is not None else default_prompt
    use_gen = generation if generation is not None else default_gen
    threads = _recommended_threads(hw, gpu=gpu)

    os_raw = str(hw.get("os") or "").strip().lower()
    linux_host = ("linux" in os_raw) if os_raw else sys.platform.startswith("linux")

    presets = load_presets(presets_path)
    evaluated = []
    for preset in presets:
        est = _estimate_preset(
            preset, gpu=gpu, prompt=use_prompt, generation=use_gen, kv_cache=kv_cache, linux=linux_host
        )
        local_match = _match_local_file(preset, local_paths)
        ram_ok = avail_ram is None or est["ram_mib"] <= avail_ram
        vram_ok = (not gpu) or est["vram_mib"] <= vram_budget
        limit = preset.get("context_limit")
        context_ok = not limit or use_prompt + use_gen <= limit
        fits = ram_ok and vram_ok and context_ok

        # Compute utilization ratio against primary bottleneck memory
        if gpu and vram_budget:
            util_pct = round(est["vram_mib"] / vram_budget * 100.0, 1)
        elif avail_ram:
            util_pct = round(est["ram_mib"] / avail_ram * 100.0, 1)
        else:
            util_pct = None

        if not context_ok:
            reason = f"输入 + 生成共 {use_prompt + use_gen} token，超出上下文上限 {limit}"
        elif not vram_ok:
            reason = f"预计需 {est['vram_mib']} MiB 显存，当前可用 {vram_budget} MiB"
        elif not ram_ok:
            reason = f"预计需 {est['ram_mib']} MiB 内存，当前可用 {avail_ram} MiB"
        elif util_pct is not None:
            margin = "紧张" if util_pct > 92 else ("一般" if util_pct > 85 else "充足")
            if gpu:
                prefix = "显存未知，按 4 GiB 保守估算；" if vram_estimated else "全层卸载"
                reason = f"{prefix}占用可用显存 {util_pct:.0f}%，余量{margin}"
            else:
                reason = f"CPU 推理占用可用内存 {util_pct:.0f}%，余量{margin}"
        else:
            reason = "满足当前负载估算"

        urls = mirror_urls(preset, mirror=mirror)
        evaluated.append({
            **preset,
            "estimate": est,
            "fits": fits,
            "fit_status": "likely" if fits else "tight",
            "utilization_pct": util_pct,
            "reason": reason,
            "downloaded": local_match is not None,
            "local_path": str(local_match) if local_match else None,
            "download_url": urls[0][1] if urls else None,
            "mirrors": [{"name": m, "url": u} for m, u in urls],
        })

    # Choose the primary recommended model:
    # - On GPU: largest "primary" role preset that fits comfortably (preferring <= 92% of free VRAM).
    #   If a larger primary fits only tightly (>92%), still allow if it fits, or pick the best fitting Q4_K_M/Q5_K_M.
    # - On CPU: cap default auto-benchmark model to <= 14B on high-mem servers and <= 7B on workstation / <= 3B on standard
    #   so unattended self-verification finishes quickly and gives practical decode speeds!
    cpu_max_params = 15.0 if tier_id == "cpu_high_mem" else (8.0 if tier_id == "cpu_workstation" else (3.5 if tier_id == "cpu_standard" else 1.6))

    fitting_primary = [
        item for item in evaluated
        if item["fits"] and item.get("role") == "primary" and (gpu or item["params_b"] <= cpu_max_params)
    ]

    def _pick_primary(candidates):
        comfortable = [c for c in candidates
                       if c.get("utilization_pct") is None or c["utilization_pct"] <= 92]
        pool = comfortable or candidates
        return max(pool, key=lambda x: (x["params_b"], x["bits_per_weight"])) if pool else None

    primary = _pick_primary(fitting_primary)
    if primary is None:
        fitting_any = [item for item in evaluated if item["fits"] and (gpu or item["params_b"] <= cpu_max_params)]
        primary = _pick_primary(fitting_any)

    smoke = next((item for item in evaluated if item.get("role") == "smoke"), evaluated[0] if evaluated else None)

    # Mark badges cleanly
    for item in evaluated:
        if primary and item["id"] == primary["id"]:
            item["fit_status"] = "recommended"
            item["badge"] = "推荐主力"
        elif smoke and item["id"] == smoke["id"]:
            item["badge"] = "基准锚点"
        elif item["fits"] and item.get("role") == "quality":
            item["badge"] = "高精度备选"
        else:
            item["badge"] = None

    # Scale per-run timeout with model size and compute mode
    primary_params = (primary or {}).get("params_b", 1.0)
    timeout_s = 180 if gpu and primary_params <= 15 else (300 if gpu else (240 if primary_params <= 3.5 else 480))

    recommended_workload = {
        "device": target["device"],
        "prompt": use_prompt,
        "generation": use_gen,
        "threads": threads,
        "repeats": 3,
        "timeout": timeout_s,
        "gpu_layers": 999 if gpu else 0,
        "batch": batch,
        "ubatch": ubatch,
        "kv_cache": kv_cache,
    }

    return {
        "hardware_profile": {
            "tier_id": tier_id,
            "tier_label": tier_label,
            "mode": target["mode"],
            "device": target["device"],
            "device_name": target["device_name"],
            "cpu": info.get("cpu"),
            "logical_threads": info.get("logical_threads"),
            "physical_cores": hw.get("physical_cores"),
            "ram_total_mib": total_ram,
            "ram_available_mib": avail_ram,
            "vram_total_mib": total_vram,
            "vram_free_mib": free_vram,
            "vram_budget_mib": vram_budget if gpu else None,
            "vram_estimated": vram_estimated,
            "gpus": info.get("gpus") or [],
            "devices": info.get("devices") or [],
            "bench_path": info.get("bench_path"),
            "backend_ready": target["backend_ready"],
            "backend_action": target["backend_action"],
            "os": hw.get("os"),
        },
        "recommended_workload": recommended_workload,
        "primary": primary,
        "smoke": smoke,
        "candidates": evaluated,
    }
