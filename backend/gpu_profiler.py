"""Local NVIDIA profile history, 8-dimension bottleneck diagnosis, Roofline & hybrid/load/multi analysis."""

from __future__ import annotations

import json
import threading
from concurrent.futures import CancelledError
from datetime import datetime

from . import gpu_monitor
from .gpu_experiment import ProbeRequest, experiment
from .profiler import _atomic_write_json
from .runtime import now

# Unidirectional effective payload bandwidth per lane (GB/s) accounting for encoding overhead.
_PCIE_GBS_PER_LANE = {
    1: 0.25,
    2: 0.50,
    3: 0.985,
    4: 1.969,
    5: 3.938,
    6: 7.56,
}

_BOTTLENECK_LABELS = {
    "vram_bandwidth": "显存带宽瓶颈",
    "gpu_compute": "GPU 算力瓶颈",
    "vram_capacity": "显存容量瓶颈",
    "pcie_transfer": "PCIe 传输瓶颈",
    "under_parallelism": "并行度不足",
    "cpu_feeding": "CPU 供给瓶颈",
    "power_limit": "功耗限制",
    "thermal_limit": "温度限制",
}


def pcie_theoretical_gbs(gen: int | float | None, width: int | float | None) -> float | None:
    if not gen or not width:
        return None
    per_lane = _PCIE_GBS_PER_LANE.get(int(gen))
    return round(per_lane * int(width), 2) if per_lane else None


def _precision_peaks(profile: dict | None) -> list[dict]:
    if not profile:
        return []
    bw = (profile.get("summary") or {}).get("measured_read_gbs")
    best_by_prec: dict[str, dict] = {}
    for row in profile.get("compute") or []:
        prec = row.get("precision")
        rate = row.get("rate")
        if not prec or rate is None:
            continue
        if prec not in best_by_prec or rate > best_by_prec[prec]["rate"]:
            best_by_prec[prec] = dict(
                precision=prec,
                rate=round(float(rate), 3),
                unit=row.get("unit") or ("TOPS" if prec == "INT8" else "TFLOP/s"),
                n=row.get("n"),
                ridge_point=round(float(rate) * 1000.0 / bw, 2) if (bw and row.get("unit") != "TOPS") else None,
            )
    order = ("FP32", "TF32", "FP16", "BF16", "INT8", "INT4")
    return [best_by_prec[p] for p in order if p in best_by_prec] + [
        v for k, v in best_by_prec.items() if k not in order
    ]


def _device_power_limit(run: dict, best: dict) -> float | None:
    for g in best.get("per_gpu") or []:
        if g.get("power_limit_w"):
            return float(g["power_limit_w"])
    devs = run.get("devices") or []
    if devs and devs[0].get("power_limit_w"):
        return float(devs[0]["power_limit_w"])
    return None


def _diagnose_single_gpu(
    run: dict,
    best: dict,
    costs: dict,
    profile: dict | None,
    *,
    effective_bw_gbs: float,
    attained: float | None,
    precisions: list[dict],
) -> tuple[dict, list[dict]]:
    """Structured 8-category GPU bottleneck diagnosis with quantitative evidence & confidence."""
    summary = (profile or {}).get("summary") or {}
    measured_bw = summary.get("measured_read_gbs")
    fp32_peak = summary.get("peak_fp32_tflops")
    fp16_peak = summary.get("peak_fp16_tflops")
    pcie = (profile or {}).get("pcie") or {}
    devs = run.get("devices") or [{}]
    dev0 = devs[0] if devs else {}
    total_vram_mib = dev0.get("memory_total_mib") or (
        (profile or {}).get("device", {}).get("total_bytes", 0) / 2**20 or None
    )
    peak_mib = best.get("peak_mib")
    vram_pct = (100.0 * peak_mib / total_vram_mib) if (peak_mib and total_vram_mib) else None

    per_gpu = best.get("per_gpu") or []
    g0 = per_gpu[0] if per_gpu else {}
    reasons = sorted({r for g in per_gpu for r in (g.get("throttle_reasons") or [])})
    util_pct = g0.get("util_pct")
    peak_util = g0.get("peak_util_pct")
    mem_util = g0.get("mem_util_pct")
    peak_temp = g0.get("peak_temp_c")
    avg_power = best.get("avg_power_w") or g0.get("avg_power_w")
    peak_power = best.get("peak_power_w") or g0.get("peak_power_w")
    power_limit = _device_power_limit(run, best)

    dec_cost = costs["decode"]
    pre_cost = costs["prefill"]
    dec_ai = dec_cost["arithmetic_intensity"]
    pre_ai = pre_cost["arithmetic_intensity"]
    dec_tflops = (best["decode"] * dec_cost["flops_per_token"]) / 1e12
    pre_tflops = (best["prefill"] * pre_cost["flops_per_token"]) / 1e12 if best.get("prefill") else 0.0

    ref_peak = fp16_peak or fp32_peak
    ref_prec = "FP16" if fp16_peak else "FP32"
    ridge_fp32 = (1000.0 * fp32_peak / measured_bw) if (fp32_peak and measured_bw) else None
    ridge_ref = (1000.0 * ref_peak / measured_bw) if (ref_peak and measured_bw) else None

    valid_rows = [r for r in run.get("rows") or [] if not r.get("error") and r.get("decode")]
    failed_rows = [r for r in run.get("rows") or [] if r.get("error")]
    oom_failed = [
        r for r in failed_rows
        if any(tok in (r.get("error") or "").lower() for tok in ("memory", "oom", "alloc", "显存", "未达到指定层数"))
    ]

    dimensions: list[dict] = []

    def add_dim(key: str, status: str, confidence: str, evidence: str, recommendation: str, score: float):
        dimensions.append(dict(
            type=key,
            label=_BOTTLENECK_LABELS[key],
            status=status,
            confidence=confidence,
            evidence=evidence,
            recommendation=recommendation,
            _score=score,
        ))

    # 1. VRAM Bandwidth
    if measured_bw and attained is not None:
        if ridge_fp32 is not None and dec_ai < ridge_fp32 and attained >= 55:
            conf = "high" if attained >= 70 else "medium"
            add_dim(
                "vram_bandwidth", "secondary", conf,
                f"Decode 算术强度 {dec_ai:.2f} FLOP/B < 拐点 {ridge_fp32:.1f} FLOP/B，等效带宽 {effective_bw_gbs:.1f} GB/s，达到实测显存读带宽（{measured_bw:.1f} GB/s）的 {attained:.1f}%。",
                "Decode 阶段由读取模型权重主导；可通过更低位宽量化（如 Q4_K_M / IQ4_XS）或启用 FlashAttention / KV 量化减少每 Token 访存量。",
                90.0 if attained >= 70 else 72.0,
            )
        elif dec_ai < (ridge_fp32 or 20):
            add_dim(
                "vram_bandwidth", "clear", "medium",
                f"Decode 算术强度 {dec_ai:.2f} FLOP/B 处于带宽侧，但实测等效带宽 {effective_bw_gbs:.1f} GB/s 仅达实测上限的 {attained:.1f}%，说明存在其他开销限制带宽打满。",
                "结合并行度不足、CPU 供给或内核启动开销排查为何未吃满显存带宽。",
                48.0,
            )
        else:
            add_dim(
                "vram_bandwidth", "clear", "medium",
                f"等效带宽 {effective_bw_gbs:.1f} GB/s（占实测 {measured_bw:.1f} GB/s 的 {attained:.1f}%）。",
                "当前阶段未受显存带宽直接约束。",
                20.0,
            )
    else:
        add_dim(
            "vram_bandwidth", "unmeasured", "low",
            f"Decode 算术强度 {dec_ai:.2f} FLOP/B，等效访存 {effective_bw_gbs:.1f} GB/s；缺少同卡 CUDA 显存带宽快照。",
            "运行同卡 CUDA 硬件微基准获取实测显存读带宽以精确计算上限达成率。",
            45.0,
        )

    # 2. GPU Compute
    if ref_peak and measured_bw and ridge_ref:
        pre_ratio = (pre_tflops / ref_peak * 100.0) if ref_peak > 0 else 0.0
        pre_fp32_ratio = (pre_tflops / fp32_peak * 100.0) if fp32_peak else 0.0
        if pre_ai >= (ridge_fp32 or ridge_ref) and (pre_fp32_ratio >= 45 or pre_ratio >= 30):
            add_dim(
                "gpu_compute", "secondary", "high" if pre_fp32_ratio >= 60 else "medium",
                f"Prefill 算术强度 {pre_ai:.1f} FLOP/B ≥ 拐点，实测等效算力 {pre_tflops:.2f} TFLOP/s（占 FP32 峰值 {pre_fp32_ratio:.0f}%，占 {ref_prec} 峰值 {pre_ratio:.0f}%）。",
                "Prefill 已进入算力受限区间；确保开启 Tensor Core / FlashAttention 与合适的微批（ubatch ≥ 512）以保持高计算效率。",
                76.0 if pre_fp32_ratio >= 60 else 60.0,
            )
        else:
            add_dim(
                "gpu_compute", "clear", "medium",
                f"Prefill 等效算力 {pre_tflops:.2f} TFLOP/s（{ref_prec} 实测峰值 {ref_peak:.2f} TFLOP/s），Decode 仅 {dec_tflops:.2f} TFLOP/s。",
                "当前推理未触及 Tensor Core / FP32 算力墙。",
                22.0,
            )
    else:
        add_dim(
            "gpu_compute", "unmeasured", "low",
            f"Prefill 等效算力 {pre_tflops:.2f} TFLOP/s；缺少同卡 cuBLAS 多精度算力快照。",
            "运行 CUDA 微基准测量 FP32/TF32/FP16/BF16/INT8 算力峰值。",
            15.0,
        )

    # 3. VRAM Capacity
    if oom_failed:
        add_dim(
            "vram_capacity", "secondary", "high",
            f"本次实验中有 {len(oom_failed)} 组档位因显存不足失败，已用显存峰值 {peak_mib:.0f} MiB。",
            "降低量化位宽、缩短上下文/Batch，或切换到「混合推理」扫描安全卸载层数。",
            92.0,
        )
    elif vram_pct is not None and vram_pct >= 88.0:
        add_dim(
            "vram_capacity", "secondary", "high",
            f"整卡显存峰值 {peak_mib:.0f} / {total_vram_mib:.0f} MiB（{vram_pct:.1f}%），剩余余量不足 12%（含其他进程）。",
            "增大上下文或并发前建议启用 Q8_0/Q4_0 KV Cache，避免触发溢出或 OOM。",
            78.0,
        )
    elif vram_pct is not None:
        add_dim(
            "vram_capacity", "clear", "high",
            f"整卡显存峰值 {peak_mib:.0f} / {total_vram_mib:.0f} MiB（{vram_pct:.1f}%），显存余量充足。",
            "显存容量充裕，可尝试更高精度量化或更大并发数。",
            10.0,
        )
    else:
        add_dim(
            "vram_capacity", "unmeasured", "low",
            "未能采集到整卡峰值显存或总显存容量。",
            "检查 NVML/nvidia-smi 采样权限。",
            5.0,
        )

    # 4. PCIe Transfer
    offloaded = best.get("offloaded")
    total_layers = best.get("total_layers")
    h2d = pcie.get("h2d_gbs")
    d2h = pcie.get("d2h_gbs")
    if offloaded is not None and total_layers and offloaded < total_layers:
        bw_str = f"，实测 PCIe H2D {h2d:.1f} / D2H {d2h:.1f} GB/s" if (h2d and d2h) else ""
        add_dim(
            "pcie_transfer", "secondary", "high",
            f"仅卸载 {offloaded}/{total_layers} 层到 GPU，存在跨 PCIe 激活交换{bw_str}。",
            "尽量全层卸载或使用更紧凑量化；可在「混合推理」视图定位最佳卸载比例。",
            86.0,
        )
    elif h2d and measured_bw:
        ratio = measured_bw / h2d
        add_dim(
            "pcie_transfer", "clear", "high",
            f"模型已完整卸载到 GPU（{offloaded or '全部'} 层），稳态推理无需每层跨 PCIe；实测 H2D {h2d:.1f} / D2H {d2h:.1f} GB/s（显存带宽的 1/{ratio:.0f}）。",
            "全层驻留显存下 PCIe 仅影响模型加载；仅在超显存混合卸载时会成为瓶颈。",
            8.0,
        )
    else:
        add_dim(
            "pcie_transfer", "clear", "medium",
            "模型完整卸载到单卡显存，推理阶段无跨 PCIe 权重搬运。",
            "运行完整 CUDA 微基准可实测 PCIe H2D/D2H 带宽与延迟。",
            8.0,
        )

    # 5. Under-parallelism (small working set / single stream latency bound)
    active_gib = dec_cost["active_weight_bytes"] / 2**30
    batch_prefill_gain = None
    if len(valid_rows) >= 2:
        by_batch = sorted(valid_rows, key=lambda r: r["batch"])
        if by_batch[0].get("prefill") and by_batch[-1].get("prefill") and by_batch[0]["prefill"] > 0:
            batch_prefill_gain = by_batch[-1]["prefill"] / by_batch[0]["prefill"]
    if (attained is not None and attained < 55 and active_gib < 2.0) or (
        util_pct is not None and util_pct < 55 and (attained is None or attained < 60)
    ):
        conf = "high" if (util_pct is not None and attained is not None) else "medium"
        detail_bits = [f"活跃权重仅 {active_gib:.2f} GiB"]
        if attained is not None:
            detail_bits.append(f"Decode 带宽达成率 {attained:.1f}%")
        if util_pct is not None:
            detail_bits.append(f"采样平均 GPU 利用率 {util_pct:.0f}%")
        if batch_prefill_gain is not None and batch_prefill_gain >= 1.25:
            detail_bits.append(f"增大 Batch 后 Prefill 提升 {batch_prefill_gain:.2f}×")
        add_dim(
            "under_parallelism", "secondary", conf,
            "、".join(detail_bits) + "，单流工作量偏小导致 SM 并行度与显存通道未饱和。",
            "可切换到「并发压测」测试 4–16 路并发总吞吐，或测试更大参数量模型以压满 GPU。",
            84.0 if (attained is not None and attained < 45) else 74.0,
        )
    else:
        add_dim(
            "under_parallelism", "clear", "medium",
            f"活跃权重 {active_gib:.2f} GiB，单流并行度足以驱动 GPU 管线"
            + (f"（平均 GPU 利用率 {util_pct:.0f}%）" if util_pct is not None else "") + "。",
            "如需提升服务器总体吞吐，可在「并发压测」中评估多路并发收益。",
            18.0,
        )

    # 6. CPU Feeding / Host Dispatch
    threads = run.get("threads") or 0
    low_both = (util_pct is not None and util_pct < 50 and mem_util is not None and mem_util < 35)
    if (low_both and not reasons) or (threads <= 2 and attained is not None and attained < 65):
        add_dim(
            "cpu_feeding", "secondary", "medium",
            f"宿主线程配置 {threads}T"
            + (f"，GPU 平均利用率 {util_pct:.0f}%、显存控制器活跃 {mem_util:.0f}%" if low_both else "")
            + "，且未触发时钟限频，存在宿主提交/调度延迟占比偏高迹象。",
            "建议在 GPU 推理时保留 4–8 个物理核线程负责任务提交，并优先使用原生 CUDA 后端替代 Vulkan 减少 CPU 调度开销。",
            66.0 if low_both else 55.0,
        )
    else:
        add_dim(
            "cpu_feeding", "clear", "medium",
            f"宿主线程 {threads}T，未观测到明显的 CPU 调度供给受限特征。",
            "保持 4–8 个宿主线程即可平衡 GPU 提交效率。",
            12.0,
        )

    # 7. Power Limit
    power_throttled = any("功耗" in r or "供电" in r for r in reasons)
    power_pct = (peak_power / power_limit * 100.0) if (peak_power and power_limit) else None
    if power_throttled or (power_pct is not None and power_pct >= 96.0):
        add_dim(
            "power_limit", "secondary", "high" if power_throttled else "medium",
            (f"NVML 捕获时钟限频原因：{'、'.join(reasons)}；" if power_throttled else "")
            + (f"采样峰值功耗 {peak_power:.1f} W / 上限 {power_limit:.0f} W（{power_pct:.0f}%）。" if power_pct else "已触及功耗墙。"),
            "GPU 性能受限于功率上限（TDP）；在散热允许前提下可适当提高功率墙或切换性能模式。",
            82.0 if power_throttled else 68.0,
        )
    elif avg_power is not None and power_limit:
        add_dim(
            "power_limit", "clear", "high",
            f"平均功耗 {avg_power:.1f} W，峰值 {peak_power or avg_power:.1f} W / 上限 {power_limit:.0f} W，未触发功耗限频。",
            "功耗余量正常。",
            8.0,
        )
    else:
        add_dim(
            "power_limit", "unmeasured", "low",
            "本次实验未采集到完整的功耗或功率上限读数。",
            "在支持 NVML 功耗传感器的设备或驱动下可自动检测功耗墙。",
            5.0,
        )

    # 8. Thermal Limit
    thermal_throttled = any("温度" in r or "硬件降频" in r for r in reasons)
    if thermal_throttled or (peak_temp is not None and peak_temp >= 84.0):
        add_dim(
            "thermal_limit", "secondary", "high" if thermal_throttled else "medium",
            (f"NVML 捕获温度/硬件降频：{'、'.join(reasons)}；" if thermal_throttled else "")
            + (f"采样最高温度 {peak_temp:.0f} °C。" if peak_temp is not None else "GPU 触发过热保护降频。"),
            "改善机箱/笔记本风道散热或清理风扇灰尘，避免长时间推理因过热降频。",
            88.0 if thermal_throttled else 74.0,
        )
    elif peak_temp is not None:
        add_dim(
            "thermal_limit", "clear", "high",
            f"采样最高温度 {peak_temp:.0f} °C，未触发温度降频。",
            "散热状态良好。",
            6.0,
        )
    else:
        add_dim(
            "thermal_limit", "unmeasured", "low",
            "本次实验未采集到 GPU 温度传感器数据。",
            "确认驱动支持温度遥测。",
            5.0,
        )

    # Pick primary bottleneck from highest-scoring triggered dimension (fallback to vram_bandwidth / under_parallelism)
    triggered = [d for d in dimensions if d["status"] == "secondary"]
    primary = max(triggered, key=lambda d: d["_score"]) if triggered else max(dimensions, key=lambda d: d["_score"])
    if primary["status"] in ("secondary", "clear", "unmeasured"):
        primary["status"] = "primary"

    for d in dimensions:
        d.pop("_score", None)

    decode_diag = (
        f"Decode {best['decode']:.2f} t/s（算术强度 {dec_ai:.2f} FLOP/B，等效带宽 {effective_bw_gbs:.1f} GB/s"
        + (f"，达成率 {attained:.1f}%" if attained is not None else "")
        + "）"
    )
    prefill_diag = (
        f"Prefill {best['prefill']:.1f} t/s（算术强度 {pre_ai:.1f} FLOP/B，等效算力 {pre_tflops:.2f} TFLOP/s）"
        if best.get("prefill") else "缺少 Prefill 数据"
    )

    bottleneck = dict(
        primary_type=primary["type"],
        primary_label=primary["label"],
        primary_confidence=primary["confidence"],
        primary_evidence=primary["evidence"],
        primary_recommendation=primary["recommendation"],
        decode_diagnosis=decode_diag,
        prefill_diagnosis=prefill_diag,
        dimensions=dimensions,
    )

    # Backward-compatible concise insights list derived from structured dimensions + data-quality notes
    insights: list[dict] = []
    for dim in dimensions:
        if dim["status"] == "primary":
            insights.append(dict(title=f"主瓶颈 · {dim['label']}", detail=f"{dim['evidence']} {dim['recommendation']}", severity="warn" if dim["type"] in ("vram_capacity", "thermal_limit", "power_limit", "pcie_transfer") else "tip"))
        elif dim["status"] == "secondary":
            insights.append(dict(title=f"次要因素 · {dim['label']}", detail=dim["evidence"], severity="warn" if dim["type"] in ("vram_capacity", "thermal_limit", "power_limit", "pcie_transfer") else "info"))
    if dec_cost.get("source") == "file_size_estimate":
        insights.append(dict(title="缺少 GGUF 张量元数据", detail="当前按文件大小和平均 4.8 bpw 估算活跃权重，理论上限可能存在一定偏差。", severity="warn"))
    if attained is not None and attained > 100:
        insights.append(dict(title="实测速率超过简单带宽模型", detail="L2 缓存复用或小模型权重常驻片上缓存会使实测吞吐高于纯 VRAM 流式带宽估算。", severity="info"))
    if not measured_bw:
        insights.append(dict(title="缺少同卡硬件微基准快照", detail="运行同卡 CUDA 硬件微基准后，可展示完整多精度 Roofline、显存带宽上限达成率与 PCIe 对比。", severity="tip"))

    return bottleneck, insights


def analyze_hybrid(run: dict, profile: dict | None = None) -> dict:
    """Analyze CPU+GPU hybrid layer-offload sweep: optimal split, VRAM slope, and PCIe overhead."""
    if profile and profile["device"]["uuid"] != run["uuid"]:
        raise ValueError("实验与硬件快照的 GPU 不一致")
    devs = run.get("devices") or [{}]
    total_vram_mib = devs[0].get("memory_total_mib") if devs else None
    rows = run.get("rows") or []
    cpu_base = next((r["decode"] for r in rows if r.get("layers") == 0 and r.get("decode")), None)
    valid = [r for r in rows if not r.get("error") and r.get("decode")]
    failed = [r for r in rows if r.get("error")]

    analyzed_rows = []
    for r in rows:
        bufs = r.get("buffers_mib") or {}
        gpu_buf = sum(v for k, v in bufs.items() if k.startswith(("CUDA", "Vulkan", "ROCm", "Metal")))
        cpu_buf = sum(v for k, v in bufs.items() if k.startswith("CPU"))
        tot_buf = gpu_buf + cpu_buf
        off = r.get("offloaded")
        tot_l = r.get("total_layers")
        vram_pct = round(100.0 * r["peak_mib"] / total_vram_mib, 1) if (r.get("peak_mib") and total_vram_mib) else None
        analyzed_rows.append(dict(
            layers=r.get("layers"),
            offloaded=off,
            total_layers=tot_l,
            gpu_layer_pct=round(100.0 * off / tot_l, 1) if (off is not None and tot_l) else (0.0 if r.get("layers") == 0 else None),
            decode=r.get("decode"),
            prefill=r.get("prefill"),
            speedup_vs_cpu=round(r["decode"] / cpu_base, 2) if (r.get("decode") and cpu_base) else None,
            peak_mib=r.get("peak_mib"),
            vram_pct=vram_pct,
            gpu_buffer_mib=round(gpu_buf, 1) if gpu_buf else 0.0,
            cpu_buffer_mib=round(cpu_buf, 1) if cpu_buf else 0.0,
            gpu_weight_pct=round(100.0 * gpu_buf / tot_buf, 1) if tot_buf > 0 else None,
            avg_power_w=r.get("avg_power_w"),
            error=r.get("error"),
        ))

    safe_valid = [r for r in analyzed_rows if not r["error"] and r["decode"] and (r["vram_pct"] is None or r["vram_pct"] <= 95.0)]
    optimal = max(safe_valid or [r for r in analyzed_rows if not r["error"] and r["decode"]], key=lambda r: r["decode"], default=None)
    max_safe_layers = max((r["offloaded"] for r in analyzed_rows if not r["error"] and r["offloaded"] is not None), default=None)

    summary = (profile or {}).get("summary") or {}
    vram_bw = summary.get("measured_read_gbs")
    pcie = (profile or {}).get("pcie") or {}
    pcie_bw = pcie.get("h2d_gbs") or pcie.get("d2h_gbs")
    vram_pcie_ratio = round(vram_bw / pcie_bw, 1) if (vram_bw and pcie_bw) else None

    insights = []
    if optimal:
        off_label = f"{optimal['offloaded']}/{optimal['total_layers']} 层" if optimal.get("total_layers") else f"{optimal['layers']} 层"
        sp = f"（较纯 CPU 提速 {optimal['speedup_vs_cpu']:.2f}×）" if optimal.get("speedup_vs_cpu") else ""
        insights.append(dict(
            title=f"推荐卸载配置：{off_label}",
            detail=f"生成速度 {optimal['decode']:.2f} t/s{sp}，显存峰值 {optimal['peak_mib'] or 0:.0f} MiB。",
            severity="tip",
        ))
    partial_rows = [r for r in analyzed_rows if not r["error"] and r["offloaded"] and r["total_layers"] and 0 < r["offloaded"] < r["total_layers"]]
    full_row = next((r for r in analyzed_rows if not r["error"] and r["offloaded"] and r["total_layers"] and r["offloaded"] == r["total_layers"]), None)
    if partial_rows and full_row:
        mid = partial_rows[len(partial_rows) // 2]
        cliff = full_row["decode"] / mid["decode"] if mid["decode"] else None
        ratio_txt = f"（显存读带宽 {vram_bw:.0f} GB/s 是 PCIe {pcie_bw:.1f} GB/s 的 {vram_pcie_ratio:.0f} 倍）" if vram_pcie_ratio else ""
        insights.append(dict(
            title="半卸载存在显著 CPU/PCIe 拖尾效应",
            detail=f"卸载 {mid['offloaded']}/{mid['total_layers']} 层时生成 {mid['decode']:.2f} t/s，仅为全层卸载（{full_row['decode']:.2f} t/s）的 {100 / cliff:.1f}%{ratio_txt}。未卸载层仍受限于 CPU 内存带宽与跨 PCIe 激活搬运。",
            severity="warn",
        ))
    elif partial_rows and vram_pcie_ratio:
        insights.append(dict(
            title="跨 PCIe 与 CPU 侧成为混合推理主瓶颈",
            detail=f"实测显存带宽（{vram_bw:.0f} GB/s）约为 PCIe（{pcie_bw:.1f} GB/s）的 {vram_pcie_ratio:.0f} 倍；每多卸载一层到 GPU 都能直接减少 CPU 侧串行耗时。",
            severity="warn",
        ))
    if failed:
        fail_layers = ", ".join(str(r.get("layers")) for r in failed)
        insights.append(dict(
            title=f"档位 {fail_layers} 层超出显存或卸载失败",
            detail=f"已确认最大安全卸载层数为 {max_safe_layers if max_safe_layers is not None else '—'} 层；建议在此以下预留至少 512–1024 MiB 显存给 KV Cache。",
            severity="warn",
        ))

    return dict(
        kind="hybrid",
        run_id=run["id"],
        profile_id=profile["id"] if profile else None,
        total_vram_mib=total_vram_mib,
        cpu_baseline_tps=cpu_base,
        optimal=optimal,
        max_safe_layers=max_safe_layers,
        failed_count=len(failed),
        vram_bw_gbs=vram_bw,
        pcie_bw_gbs=pcie_bw,
        vram_to_pcie_ratio=vram_pcie_ratio,
        rows=analyzed_rows,
        insights=insights,
    )


def analyze_load(run: dict, profile: dict | None = None) -> dict:
    """Analyze concurrent llama-server load sweep: personal latency vs server throughput."""
    valid = [r for r in (run.get("rows") or []) if not r.get("error") and r.get("decode") and r.get("concurrency")]
    if not valid:
        raise ValueError("并发压测记录中没有有效结果")
    by_conc = sorted(valid, key=lambda r: r["concurrency"])
    base = by_conc[0]
    personal_best = max(by_conc, key=lambda r: r["decode"] / r["concurrency"])
    server_best = max(by_conc, key=lambda r: r["decode"])
    scaling_gain = round(server_best["decode"] / base["decode"], 2) if base["decode"] else None

    insights = [
        dict(
            title=f"个人最快档位：{personal_best['concurrency']} 并发",
            detail=f"单用户平均 {personal_best['decode'] / personal_best['concurrency']:.2f} t/s，首 Token 延迟 TTFT {personal_best.get('ttft_ms') or 0:.1f} ms，ITL {personal_best.get('itl_ms') or 0:.1f} ms。",
            severity="tip",
        ),
        dict(
            title=f"服务最高吞吐：{server_best['concurrency']} 并发",
            detail=f"聚合总吞吐 {server_best['decode']:.2f} t/s（较 {base['concurrency']} 并发提升 {scaling_gain or 1:.2f}×），人均 {server_best['decode'] / server_best['concurrency']:.2f} t/s，P95 {server_best.get('p95_ms') or 0:.0f} ms。",
            severity="info",
        ),
    ]
    if server_best.get("peak_mib") and (run.get("devices") or [{}])[0].get("memory_total_mib"):
        tot = run["devices"][0]["memory_total_mib"]
        pct = 100.0 * server_best["peak_mib"] / tot
        if pct >= 88:
            insights.append(dict(
                title="高并发显存接近上限",
                detail=f"{server_best['concurrency']} 并发时整卡显存峰值 {server_best['peak_mib']:.0f}/{tot:.0f} MiB（{pct:.1f}%），继续提高并发将受 KV Cache 容量限制。",
                severity="warn",
            ))

    return dict(
        kind="load",
        run_id=run["id"],
        profile_id=profile["id"] if profile else None,
        personal_best=personal_best,
        server_best=server_best,
        scaling_gain=scaling_gain,
        insights=insights,
    )


def analyze_multi(run: dict, profile: dict | None = None) -> dict:
    """Analyze multi-GPU scaling efficiency."""
    valid = [r for r in (run.get("rows") or []) if not r.get("error") and r.get("decode")]
    if not valid:
        raise ValueError("多卡记录中没有有效结果")
    by_n = sorted(valid, key=lambda r: len(r.get("devices") or []))
    base = by_n[0]
    best = max(by_n, key=lambda r: r["decode"])
    n_best = max(1, len(best.get("devices") or []))
    speedup = round(best["decode"] / base["decode"], 2) if base["decode"] else None
    efficiency = round(100.0 * speedup / n_best, 1) if speedup else None
    insights = [
        dict(
            title=f"{n_best} 卡最高生成速度 {best['decode']:.2f} t/s",
            detail=f"相对单卡（{base['decode']:.2f} t/s）加速比 {speedup or 1:.2f}×，多卡并行效率 {efficiency or 0:.1f}%。",
            severity="tip" if (efficiency or 0) >= 70 else "warn",
        )
    ]
    return dict(
        kind="multi",
        run_id=run["id"],
        profile_id=profile["id"] if profile else None,
        best=best,
        speedup=speedup,
        efficiency_pct=efficiency,
        insights=insights,
    )


def analyze(run: dict, profile: dict | None = None) -> dict:
    """Analyze a GPU run (single, hybrid, load, or multi) against an optional same-device CUDA profile."""
    kind = run.get("kind")
    if kind == "hybrid":
        return analyze_hybrid(run, profile)
    if kind == "load":
        return analyze_load(run, profile)
    if kind == "multi":
        return analyze_multi(run, profile)
    if kind not in ("single", "standard"):
        raise ValueError("不支持的 GPU 实验类型")
    if profile and profile["device"]["uuid"] != run["uuid"]:
        raise ValueError("实验与硬件快照的 GPU 不一致")

    valid_rows = [r for r in run["rows"] if not r.get("error") and r.get("decode")]
    if not valid_rows:
        raise ValueError("所选单卡实验没有有效的测量记录")
    best = max(valid_rows, key=lambda r: r.get("decode") or 0)
    costs = {c["phase"]: c for c in run["costs"]}
    cost = costs["decode"]
    actual, traffic = best["decode"], cost["bytes_per_token"]
    summary = profile["summary"] if profile else {}
    bandwidth = summary.get("measured_read_gbs")
    theo_bw = summary.get("theoretical_bw_gbs") or (run.get("devices") or [{}])[0].get("theoretical_bw_gbs")
    limit = bandwidth * 1e9 / traffic if bandwidth else None
    theo_limit = theo_bw * 1e9 / traffic if theo_bw else None
    attained = 100.0 * actual / limit if limit else None
    effective_bw = traffic * actual / 1e9
    precisions = _precision_peaks(profile)

    # Collect Roofline operating points for every valid tested Batch (highlighting best row)
    points: list[dict] = []
    for row in valid_rows:
        row_costs = row.get("costs") or costs
        is_best = row is best
        for key in ("decode", "prefill"):
            if not row.get(key):
                continue
            c = row_costs.get(key) or costs[key]
            points.append(dict(
                phase=key,
                batch=row.get("batch"),
                is_best=is_best,
                intensity=c["arithmetic_intensity"],
                tflops=round(row[key] * c["flops_per_token"] / 1e12, 4),
                tps=row[key],
                effective_bw_gbs=round(row[key] * c["bytes_per_token"] / 1e9, 2),
            ))

    bottleneck, insights = _diagnose_single_gpu(
        run, best, costs, profile,
        effective_bw_gbs=effective_bw,
        attained=attained,
        precisions=precisions,
    )

    dev0 = (run.get("devices") or [{}])[0]
    pcie_theo = pcie_theoretical_gbs(dev0.get("pcie_max_gen"), dev0.get("pcie_max_width"))

    return dict(
        kind="single",
        run_id=run["id"],
        profile_id=profile["id"] if profile else None,
        active_weight_bytes=cost["active_weight_bytes"],
        bytes_per_token=traffic,
        theoretical_bw_gbs=theo_bw,
        theoretical_tps=round(theo_limit, 2) if theo_limit else None,
        estimated_tps=round(limit, 2) if limit else None,
        actual_tps=actual,
        attainment_pct=round(attained, 2) if attained is not None else None,
        effective_bw_gbs=round(effective_bw, 2),
        pcie_theoretical_gbs=pcie_theo,
        precisions=precisions,
        bottleneck=bottleneck,
        best=best,
        points=points,
        insights=insights,
    )


class GpuRunner:
    def __init__(self, output, bench):
        self.root = output / "gpu"
        self.bench = bench
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread = None
        self._status = dict(status="idle", error=None, kind="", progress="", id=None)

    def status(self):
        with self._lock:
            return self._status.copy()

    def busy(self):
        return self.status()["status"] == "running"

    def history(self, prefix):
        records = []
        for path in sorted(self.root.glob(f"{prefix}-*/record.json"), reverse=True):
            try:
                record = json.loads(path.read_bytes())
                if record["id"] != path.parent.name:
                    continue
                records.append(record)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return records

    def read(self, prefix, key):
        if not key.startswith(prefix + "-") or not key[len(prefix)+1:].isdigit() or len(key) > 32:
            return None
        try:
            record = json.loads((self.root / key / "record.json").read_bytes())
            if record["id"] == key:
                return record
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def start(self, req):
        probe = isinstance(req, ProbeRequest)
        devices = gpu_monitor.devices()
        wanted = [req.uuid] if probe else req.uuids
        if not set(wanted).issubset(d["uuid"] for d in devices):
            raise ValueError("所选 GPU 不可用，请刷新设备列表。")
        kind = "probe" if probe else req.kind
        key = ("GP-" if probe else "GR-") + datetime.now().strftime("%Y%m%d%H%M%S%f")
        with self._lock:
            if self._status["status"] == "running":
                raise RuntimeError("GPU 分析正在运行")
            self._cancel.clear()
            self._status = dict(status="running", id=key, kind=kind, error=None,
                                progress="测量 CUDA 硬件性能" if probe else "核对模型和推理设备")
            self._thread = threading.Thread(target=self._run, args=(key, req, devices), daemon=True)
            self._thread.start()
            return self._status.copy()

    def cancel(self):
        with self._lock:
            if self._status["status"] == "running":
                self._cancel.set()
                return True
            return False

    def close(self):
        self.cancel()
        if self._thread:
            self._thread.join(timeout=5)

    def _progress(self, message):
        with self._lock:
            self._status["progress"] = message

    def _run(self, key, req, devices):
        folder = self.root / key
        started = now()
        try:
            if isinstance(req, ProbeRequest):
                from .gpu_probe import run_probe
                record = run_probe(req.uuid, req.mode, cancel=self._cancel)
                if record["device"]["uuid"].lower() != req.uuid.lower():
                    raise ValueError("CUDA 返回的设备与选择不符")
                record["device"]["uuid"] = req.uuid
            else:
                record = experiment(req, self.bench, folder, devices, self._cancel, self._progress)
            with self._lock:
                if self._cancel.is_set():
                    raise CancelledError
                record.update(id=key, started=started)
                _atomic_write_json(folder / "record.json", record)
                self._status.update(status="completed", progress="测量完成")
        except CancelledError:
            with self._lock:
                self._status.update(status="cancelled", progress="测试已取消")
        except Exception as exc:
            with self._lock:
                self._status.update(status="failed", error=str(exc) or type(exc).__name__, progress="")
