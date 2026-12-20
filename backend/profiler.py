"""Phase 2 Profiler: hardware microbenchmarks, Roofline modeling, and bottleneck diagnosis."""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import median

from .bench import CpuWorkload
from .capabilities import ensure_probe_binary, probe_binary
from .gguf import kv_bytes_per_token, safe_inspect_gguf, workload_cost
from .hardware import snapshot
from .runtime import now

ROOT = Path(__file__).resolve().parents[1]
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _positive(value):
    """Invalid or absent counters are missing measurements, not zeroes."""
    if type(value) in (float, int) and value > 0 and math.isfinite(value):
        return value
    return None


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for attempt in range(4):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 3:
                raise
            time.sleep(0.02 * (attempt + 1))


def _extract_cache_hierarchy(topology: dict | None) -> dict:
    """Summarize L1d / L2 / L3 capacities (preferring P-core / largest L1d, L2)."""
    caches = [c for c in (topology or {}).get("caches") or [] if _positive(c.get("size_bytes"))]
    l1d = [c for c in caches if c.get("level") == 1 and c.get("type") == "data"]
    l2 = [c for c in caches if c.get("level") == 2]
    l3 = [c for c in caches if c.get("level") == 3]
    p_l1d = max((c["size_bytes"] for c in l1d), default=None)
    # On hybrid CPUs (e.g. Alder Lake), P-core L2 is per-core (1.25 MiB x 4)
    # while E-core L2 is cluster-shared (2 MiB x 2). Pick the per-P-core L2 when available.
    core_classes = (topology or {}).get("core_classes") or []
    p_cores = core_classes[0].get("physical_cores") if core_classes else None
    p_l2_match = [c["size_bytes"] for c in l2 if p_cores and c.get("instances") == p_cores]
    p_l2 = p_l2_match[0] if p_l2_match else min((c["size_bytes"] for c in l2), default=None)
    shared_l3 = max((c["size_bytes"] for c in l3), default=None)
    return {
        "l1d_bytes": p_l1d,
        "l1d_kib": round(p_l1d / 1024, 1) if p_l1d else None,
        "l2_bytes": p_l2,
        "l2_kib": round(p_l2 / 1024, 1) if p_l2 else None,
        "l3_bytes": shared_l3,
        "l3_mib": round(shared_l3 / (1024 * 1024), 2) if shared_l3 else None,
        "l3_kib": round(shared_l3 / 1024, 1) if shared_l3 else None,
    }


def _summarize_cache_sweep(sweep: list[dict], hierarchy: dict) -> dict:
    """Extract representative L1 / L2 / L3 / DRAM bandwidth and latency from sweep points."""
    if not sweep:
        return {}
    l1_kib = hierarchy.get("l1d_kib")
    l2_kib = hierarchy.get("l2_kib")
    l3_kib = hierarchy.get("l3_kib")

    def pick(low_kib: float, high_kib: float) -> dict | None:
        pts = [p for p in sweep if _positive(p.get("read_bw_gbs"))
               and low_kib <= (p.get("size_kib") or 0) <= high_kib]
        if not pts:
            return None
        latencies = [p["latency_ns"] for p in pts if _positive(p.get("latency_ns"))]
        return {
            "bw_gbs": round(median(p["read_bw_gbs"] for p in pts), 2),
            "latency_ns": round(median(latencies), 2) if latencies else None,
        }

    return {
        "l1": pick(8, l1_kib) if l1_kib else None,
        "l2": pick(l1_kib * 1.5, l2_kib) if l1_kib and l2_kib else None,
        "l3": pick(l2_kib * 1.5, l3_kib * 0.8) if l2_kib and l3_kib else None,
        "dram": pick(l3_kib * 2.5, math.inf) if l3_kib else None,
    }


def _numpy_fallback_profile(mode: str) -> dict:
    """Pure-Python / NumPy fallback when native C++ probe binary cannot run."""
    try:
        import numpy as np
    except (ImportError, OSError) as exc:
        raise RuntimeError("无法加载 NumPy。请安装 NumPy 或构建 core/inferlab_probe.cpp。") from exc

    size_mb = 64 if mode == "quick" else 128
    iters = 3 if mode == "quick" else 5
    count = (size_mb * 1024 * 1024) // 4
    a = np.ones(count, dtype=np.float32)
    b = np.full(count, 2.0, dtype=np.float32)
    c = np.full(count, 3.0, dtype=np.float32)
    array_bytes = a.nbytes

    read_s, copy_s, triad_s = [], [], []
    # Warmup
    _ = float(b.sum())
    np.copyto(a, b)
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = float(b.sum())
        dt = time.perf_counter() - t0
        read_s.append(array_bytes / dt / 1e9 if dt > 0 else 0.0)

        t0 = time.perf_counter()
        np.copyto(a, b)
        dt = time.perf_counter() - t0
        copy_s.append(2.0 * array_bytes / dt / 1e9 if dt > 0 else 0.0)

        t0 = time.perf_counter()
        np.multiply(c, 3.14159, out=a)
        np.add(a, b, out=a)
        dt = time.perf_counter() - t0
        triad_s.append(3.0 * array_bytes / dt / 1e9 if dt > 0 else 0.0)

    med_read = median(read_s)
    med_triad = median(triad_s)
    del a, b, c

    # Small working-set sweep via NumPy sum (no pointer-chasing latency in Python)
    cache_sweep = []
    for kib in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
        n = (kib * 1024) // 4
        arr = np.ones(n, dtype=np.float32)
        passes = max(1, (32 * 1024 * 1024) // arr.nbytes)
        t0 = time.perf_counter()
        for _ in range(passes):
            _ = float(arr.sum())
        dt = time.perf_counter() - t0
        bw = (arr.nbytes * passes) / dt / 1e9 if dt > 0 else 0.0
        cache_sweep.append({"size_kib": kib, "read_bw_gbs": round(bw, 2), "latency_ns": None})

    # Empirical SGEMM compute peak
    m = 1024
    x = np.random.default_rng(42).standard_normal((m, m), dtype=np.float32)
    y = np.random.default_rng(43).standard_normal((m, m), dtype=np.float32)
    _ = x @ y
    gflops_samples = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = x @ y
        dt = time.perf_counter() - t0
        gflops_samples.append((2.0 * m * m * m) / dt / 1e9 if dt > 0 else 0.0)
    peak_gf = median(gflops_samples)

    return {
        "engine": "numpy-fallback",
        "openmp": False,
        "bandwidth": {
            "array_bytes": array_bytes,
            "iterations": iters,
            "isa": "NumPy BLAS/SIMD (回退模式)",
            "peak_read_gbs": round(med_read, 3),
            "peak_read_threads": None,
            "peak_triad_gbs": round(med_triad, 3),
            "peak_triad_threads": None,
            "sweep": [{
                "threads": None,
                "read_gbs": round(med_read, 3),
                "read_min_gbs": round(min(read_s), 3),
                "read_max_gbs": round(max(read_s), 3),
                "copy_gbs": round(median(copy_s), 3),
                "triad_gbs": round(med_triad, 3),
            }],
        },
        "cache_sweep": cache_sweep,
        "compute": {
            "isa": "NumPy SGEMM (FP32 回退)",
            "single_thread_gflops": None,
            "peak_gflops": round(peak_gf, 3),
            "peak_threads": None,
            "sweep": [{"threads": None, "gflops": round(peak_gf, 3)}],
        },
    }


def build_profile_summary(raw: dict, env: dict) -> dict:
    mem_spec = env.get("memory_spec") or {}
    theo_bw = _positive(mem_spec.get("theoretical_bandwidth_gbs"))
    bw = raw.get("bandwidth") or {}
    comp = raw.get("compute") or {}
    topo = raw.get("topology") or env.get("topology")
    hierarchy = _extract_cache_hierarchy(topo)
    cache_levels = _summarize_cache_sweep(raw.get("cache_sweep") or [], hierarchy)

    measured_read = _positive(bw.get("peak_read_gbs"))
    measured_triad = _positive(bw.get("peak_triad_gbs"))
    peak_gflops = _positive(comp.get("peak_gflops"))
    ridge = peak_gflops / measured_read if peak_gflops and measured_read else None
    bw_pct = measured_read / theo_bw * 100.0 if theo_bw and measured_read else None
    single = _positive(comp.get("single_thread_gflops"))

    simd_info = raw.get("simd") or env.get("simd") or {}
    base_mhz = _positive(simd_info.get("base_mhz"))
    simd_bits = _positive(simd_info.get("simd_width_bits")) or 128
    phys_cores = _positive((topo or {}).get("physical_cores") or env.get("physical_cores"))
    fma_factor = 2.0 if (simd_info.get("flags") or {}).get("FMA") else 1.0
    theo_fp32_gflops = (
        round(phys_cores * (base_mhz / 1000.0) * (simd_bits / 32.0) * 2.0 * fma_factor, 1)
        if (base_mhz and phys_cores) else None
    )

    return {
        "theoretical_bw_gbs": round(theo_bw, 2) if theo_bw else None,
        "measured_read_gbs": round(measured_read, 2) if measured_read else None,
        "measured_read_threads": bw.get("peak_read_threads"),
        "measured_triad_gbs": round(measured_triad, 2) if measured_triad else None,
        "bw_efficiency_vs_theoretical_pct": round(bw_pct, 1) if bw_pct is not None else None,
        "theoretical_fp32_gflops": theo_fp32_gflops,
        "peak_compute_gflops": round(peak_gflops, 2) if peak_gflops else None,
        "peak_compute_threads": comp.get("peak_threads"),
        "single_thread_gflops": round(single, 2) if single else None,
        "ridge_point_flops_per_byte": round(ridge, 2) if ridge else None,
        "cache_hierarchy": hierarchy,
        "cache_levels": cache_levels,
    }


def run_hardware_profile(root: Path, output: Path, mode: str = "full", *, allow_compile: bool = True) -> dict:
    """Execute hardware microbenchmarks and persist profile.json under results/profiles/."""
    if mode not in ("full", "quick"):
        raise ValueError("mode 必须为 full 或 quick")
    started_ts = time.perf_counter()
    started = now()
    profile_id = datetime.now().strftime("P-%Y%m%d-%H%M%S-%f")
    env = snapshot()

    fallback_reason = None
    try:
        exe = ensure_probe_binary(root) if allow_compile else probe_binary(root)
        if exe is None:
            raise FileNotFoundError("未找到可用的原生硬件探针")
        size_mb = "64" if mode == "quick" else "128"
        iters = "3" if mode == "quick" else "5"
        cache_iters = "2" if mode == "quick" else "3"
        proc = subprocess.run(
            [str(exe), "--all", "--size-mb", size_mb, "--iters", iters, "--cache-iters", cache_iters],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=180, creationflags=_NO_WINDOW,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"硬件微基准进程异常退出 ({proc.returncode}): {err}")
        raw = json.loads(proc.stdout)
        if not isinstance(raw, dict) or not isinstance(raw.get("bandwidth"), dict):
            raise ValueError("原生探针未返回带宽记录")
        json.dumps(raw, allow_nan=False)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        fallback_reason = str(exc)
        try:
            raw = _numpy_fallback_profile(mode)
        except (RuntimeError, MemoryError) as fallback:
            message = str(fallback) or "可用内存不足"
            raise RuntimeError(f"原生探针不可用（{exc}）。备用测试失败（{message}）") from fallback

    duration_s = round(time.perf_counter() - started_ts, 2)
    profile = {
        "id": profile_id,
        "schema": 1,
        "mode": mode,
        "started": started,
        "ended": now(),
        "duration_s": duration_s,
        "engine": raw.get("engine", "unknown"),
        "fallback_reason": fallback_reason,
        "openmp": bool(raw.get("openmp")),
        "environment": env,
        "simd": raw.get("simd") or env.get("simd"),
        "topology": raw.get("topology") or env.get("topology"),
        "bandwidth": raw.get("bandwidth"),
        "cache_sweep": raw.get("cache_sweep") or [],
        "compute": raw.get("compute"),
        "summary": build_profile_summary(raw, env),
    }

    folder = output / "profiles" / profile_id
    _atomic_write_json(folder / "profile.json", profile)
    return profile


class ProfileStore:
    """Read persisted hardware profile runs from results/profiles/."""

    def __init__(self, output: Path):
        self.root = output.resolve() / "profiles"

    def list(self) -> list[dict]:
        if not self.root.is_dir():
            return []
        items = []
        for path in sorted(self.root.glob("*/profile.json"), reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("schema") == 1:
                    items.append({
                        "id": data["id"],
                        "mode": data.get("mode", "full"),
                        "started": data.get("started"),
                        "duration_s": data.get("duration_s"),
                        "engine": data.get("engine"),
                        "cpu": (data.get("environment") or {}).get("cpu"),
                        "power_plan": (data.get("environment") or {}).get("power_plan"),
                        "summary": data.get("summary") or {},
                    })
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                continue
        items.sort(key=lambda x: x.get("started") or "", reverse=True)
        return items

    def get(self, profile_id: str) -> dict | None:
        if not profile_id or "/" in profile_id or "\\" in profile_id or ".." in profile_id:
            return None
        path = (self.root / profile_id / "profile.json").resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) and data.get("schema") == 1 else None
        except (OSError, ValueError):
            return None

    def latest(self) -> dict | None:
        items = self.list()
        return self.get(items[0]["id"]) if items else None


class ProfileRunner:
    """Single-flight background runner for hardware profiling."""

    def __init__(self, root: Path, output: Path):
        self.root = root.resolve()
        self.output = output.resolve()
        self._lock = threading.Lock()
        self._state: dict = {
            "status": "idle",
            "mode": None,
            "started": None,
            "ended": None,
            "profile_id": None,
            "error": None,
        }

    def status(self) -> dict:
        with self._lock:
            return dict(self._state)

    def start(self, mode: str = "full", *, bench_busy: bool = False) -> dict:
        if mode not in ("full", "quick"):
            raise ValueError("mode 必须为 full 或 quick")
        with self._lock:
            if self._state["status"] == "running":
                raise RuntimeError("硬件性能分析已在运行中，请稍候")
            if bench_busy:
                raise RuntimeError("当前有基准测试正在运行，为保证带宽测量准确请等待其结束后再试")
            self._state.update(
                status="running", mode=mode, started=now(), ended=None,
                profile_id=None, error=None,
            )
            snapshot_state = dict(self._state)

        thread = threading.Thread(target=self._run, args=(mode,), name="InferLab-Profiler", daemon=True)
        thread.start()
        return snapshot_state

    def _run(self, mode: str) -> None:
        try:
            profile = run_hardware_profile(self.root, self.output, mode=mode)
            with self._lock:
                self._state.update(
                    status="completed", ended=now(), profile_id=profile["id"], error=None,
                )
        except Exception as exc:
            with self._lock:
                self._state.update(status="failed", ended=now(), error=str(exc))


# ---------------------------------------------------------------------------
# Roofline, Multi-Thread Scaling & Bottleneck Analysis Engine
# ---------------------------------------------------------------------------

def _lookup_bw_for_threads(bw_sweep: list[dict], threads: int) -> float | None:
    """The UI calls this measured bandwidth. Never extrapolate untested counts."""
    return next((_positive(p.get("read_gbs")) for p in bw_sweep if p.get("threads") == threads), None)


def _matching_device(a: dict, b: dict) -> bool:
    """Reject known mismatches. A matching model name alone cannot prove identity."""
    def name(env):
        return " ".join(str(env.get("cpu") or "").casefold().split())

    if not name(a) or name(a) != name(b):
        return False
    for key in ("physical_cores", "logical_threads", "memory_bytes"):
        if a.get(key) and b.get(key) and a[key] != b[key]:
            return False
    left, right = a.get("memory_spec") or {}, b.get("memory_spec") or {}
    return all(not left.get(k) or not right.get(k) or left[k] == right[k]
               for k in ("type", "speed_mts", "channels"))


def _build_roofline_curve(
    bw_gbs: float | None,
    compute_gflops: float | None,
    theo_bw_gbs: float | None,
) -> list[dict]:
    if not bw_gbs or not compute_gflops:
        return []
    ridge = compute_gflops / bw_gbs
    xs = sorted({
        0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0,
        128.0, 256.0, 512.0, 1024.0, 2048.0,
        round(ridge, 3),
        *([] if not theo_bw_gbs else [round(compute_gflops / theo_bw_gbs, 3)]),
    })
    curve = []
    for x in xs:
        if x <= 0:
            continue
        meas_y = min(compute_gflops, bw_gbs * x)
        theo_y = min(compute_gflops, theo_bw_gbs * x) if theo_bw_gbs else None
        curve.append({
            "intensity": round(x, 3),
            "measured_gflops": round(meas_y, 2),
            "theoretical_gflops": round(theo_y, 2) if theo_y is not None else None,
        })
    return curve


def analyze_experiment(
    experiment: dict,
    profile: dict | None,
    hardware: dict | None = None,
    capabilities: dict | None = None,
) -> dict:
    """Combine E001 results + GGUF model cost + hardware profile into Roofline & diagnosis."""
    backend_info = experiment.get("backend") or {}
    recorded = dict(experiment.get("environment") or {})
    recorded["cpu"] = recorded.get("cpu") or backend_info.get("cpu_info")
    selected = profile
    prof_env = (profile or {}).get("environment") or {}
    mismatch = profile is not None and not _matching_device(recorded, prof_env)
    if mismatch:
        profile = None
        prof_env = {}
    power_mismatch = any(
        recorded.get(key) is not None and prof_env.get(key) is not None and recorded[key] != prof_env[key]
        for key in ("power_plan", "ac_power")
    )
    if not _matching_device(recorded, hardware or {}):
        hardware = capabilities = None
    hw = {**(hardware or {}), **prof_env, **recorded}
    mem_spec = (recorded.get("memory_spec") or prof_env.get("memory_spec")
                or (hardware or {}).get("memory_spec") or {})
    topo = (profile.get("topology") if profile else None) or hw.get("topology") or {}
    simd = (profile.get("simd") if profile else None) or hw.get("simd") or {}

    model_path = Path(experiment["model"])
    gguf_info = safe_inspect_gguf(model_path) if model_path.is_file() else None
    file_bytes = int(experiment.get("model_bytes") or (gguf_info["file_bytes"] if gguf_info else 0))
    model_changed = bool(gguf_info and gguf_info["file_bytes"] != file_bytes)
    if model_changed:
        gguf_info = None
    workload = CpuWorkload(**experiment.get("workload", {}))
    n_ubatch = min(workload.batch, int(_positive(backend_info.get("n_ubatch")) or workload.microbatch))
    fp32 = bool(gguf_info and gguf_info.get("quant_type") in ("ALL_F32", "F32")
                and set(gguf_info.get("quant_breakdown") or {}) == {"F32"})

    params = dict(n_prompt=workload.prompt, n_gen=workload.generation,
                  n_depth=workload.depth, n_ubatch=n_ubatch)
    decode_cost = workload_cost(gguf_info, file_bytes, "decode", **params)
    prefill_cost = workload_cost(gguf_info, file_bytes, "prefill", **params)
    split = (gguf_info or {}).get("split_count", 1) > 1
    if split:
        # One GGUF shard cannot represent the entire model's traffic.
        decode_cost = workload_cost(None, 0, "decode")
        prefill_cost = workload_cost(None, 0, "prefill")

    all_rows = experiment.get("summary") or []
    summary_rows = [r for r in all_rows if r.get("complete") is True
                    and r.get("phase") in ("decode", "prefill")
                    and _positive(r.get("median_tokens_per_s")) and _positive(r.get("threads"))
                    and (not experiment.get("repeats") or r.get("count") == experiment["repeats"])]
    completed_decode = [r for r in summary_rows if r["phase"] == "decode"]
    completed_prefill = [r for r in summary_rows if r["phase"] == "prefill"]

    best_decode = max(completed_decode, key=lambda r: r["median_tokens_per_s"], default=None)
    best_prefill = max(completed_prefill, key=lambda r: r["median_tokens_per_s"], default=None)

    prof_summary = (profile.get("summary") if profile else None) or {}
    theo_bw = (_positive(mem_spec.get("theoretical_bandwidth_gbs"))
               or _positive(prof_summary.get("theoretical_bw_gbs")))
    bw_data = (profile.get("bandwidth") if profile else None) or {}
    fallback = (profile or {}).get("engine") == "numpy-fallback"
    bw_sweep = [] if fallback else (bw_data.get("sweep") or [])
    compute_sweep = ((profile or {}).get("compute") or {}).get("sweep") or []
    measured_bw = _positive(prof_summary.get("measured_read_gbs"))
    measured_triad = _positive(prof_summary.get("measured_triad_gbs"))
    peak_gflops = _positive(prof_summary.get("peak_compute_gflops"))
    ridge_point = peak_gflops / measured_bw if measured_bw and peak_gflops else None

    active_bw_for_roof = measured_bw
    bytes_per_decode = decode_cost["bytes_per_token"]
    bw_at_best_decode = (
        _lookup_bw_for_threads(bw_sweep, best_decode["threads"]) if (best_decode and bw_sweep) else None
    )

    est_decode_ceiling = (measured_bw * 1e9 / bytes_per_decode) if (measured_bw and bytes_per_decode > 0) else None
    est_decode_ceiling_at_t = (
        (bw_at_best_decode * 1e9 / bytes_per_decode) if (bw_at_best_decode and bytes_per_decode > 0) else None
    )
    theo_decode_ceiling = (theo_bw * 1e9 / bytes_per_decode) if (theo_bw and bytes_per_decode > 0) else None

    actual_decode_tps = best_decode["median_tokens_per_s"] if best_decode else None
    actual_prefill_tps = best_prefill["median_tokens_per_s"] if best_prefill else None
    prefill_latency_ms = workload.prompt / actual_prefill_tps * 1000.0 if actual_prefill_tps else None

    decode_attainment = (
        (actual_decode_tps / est_decode_ceiling * 100.0)
        if (actual_decode_tps and est_decode_ceiling and est_decode_ceiling > 0) else None
    )
    thread_attainment = (actual_decode_tps / est_decode_ceiling_at_t * 100.0
                         if actual_decode_tps and est_decode_ceiling_at_t else None)
    decode_theo_attainment = (
        (actual_decode_tps / theo_decode_ceiling * 100.0)
        if (actual_decode_tps and theo_decode_ceiling and theo_decode_ceiling > 0) else None
    )
    achieved_decode_bw = (actual_decode_tps * bytes_per_decode / 1e9) if actual_decode_tps and bytes_per_decode else None
    achieved_prefill_gflops = (
        actual_prefill_tps * prefill_cost["flops_per_token"] / 1e9
    ) if actual_prefill_tps else None
    prefill_compute_attainment = (
        (achieved_prefill_gflops / peak_gflops * 100.0)
        if (fp32 and achieved_prefill_gflops and peak_gflops) else None
    )

    notes = []
    if mismatch:
        notes.append("当前微基准与实验硬件不一致，请在本机重新运行微基准。")
    elif not measured_bw:
        notes.append("尚未运行硬件微基准，运行后可解锁实测带宽上限与 Roofline 分析。")
    if fallback:
        notes.append("当前使用 NumPy 回退探针，安装 g++ 后可自动启用原生 C++/OpenMP 探针。")
    if model_changed:
        notes.append("同名模型文件大小已改变，改用实验记录的文件大小估算。")
    if split:
        notes.append("分片 GGUF 文件暂省略单分片流量估算。")
    elif not gguf_info:
        notes.append("未找到原模型文件，按记录的文件大小估算每 token 权重流量。")
    elif gguf_info.get("expert_count"):
        notes.append("MoE 模型按活跃专家比例估算有效权重流量。")
    if (gguf_info or {}).get("estimated_tensor_sizes"):
        notes.append("部分张量大小按偏移量估算。")
    if len(summary_rows) != len(all_rows):
        notes.append("已过滤未完成或无效的测试组。")
    if any(r and r > 100 for r in (decode_attainment, thread_attainment, decode_theo_attainment)):
        notes.append("实测生成速度超过简化带宽估算值，通常由缓存复用引起。")

    ceiling_comparison = {
        "theoretical_bw_gbs": round(theo_bw, 2) if theo_bw else None,
        "memory_formula": mem_spec.get("formula"),
        "memory_type": mem_spec.get("type"),
        "memory_speed_mts": mem_spec.get("speed_mts"),
        "memory_channels": mem_spec.get("channels"),
        "measured_bw_gbs": round(measured_bw, 2) if measured_bw else None,
        "measured_bw_threads": None if fallback or not measured_bw else prof_summary.get("measured_read_threads"),
        "measured_triad_gbs": round(measured_triad, 2) if measured_triad else None,
        "measured_bw_at_best_decode_gbs": round(bw_at_best_decode, 2) if bw_at_best_decode else None,
        "bw_vs_theoretical_pct": round(measured_bw / theo_bw * 100.0, 1) if (measured_bw and theo_bw) else None,
        "model_file_bytes": file_bytes,
        "model_weight_bytes": gguf_info["weight_bytes"] if gguf_info else file_bytes,
        "active_weight_bytes": decode_cost["active_weight_bytes"],
        "decode_bytes_per_token": int(round(bytes_per_decode)),
        "bits_per_weight": gguf_info.get("bits_per_weight") if gguf_info else None,
        "estimated_decode_ceiling_tps": round(est_decode_ceiling, 2) if est_decode_ceiling else None,
        "estimated_decode_ceiling_at_threads_tps": round(est_decode_ceiling_at_t, 2) if est_decode_ceiling_at_t else None,
        "theoretical_decode_ceiling_tps": round(theo_decode_ceiling, 2) if theo_decode_ceiling else None,
        "actual_decode_tps": round(actual_decode_tps, 2) if actual_decode_tps else None,
        "actual_decode_threads": best_decode["threads"] if best_decode else None,
        "actual_prefill_tps": round(actual_prefill_tps, 2) if actual_prefill_tps else None,
        "actual_prefill_threads": best_prefill["threads"] if best_prefill else None,
        "prefill_latency_ms": round(prefill_latency_ms, 1) if prefill_latency_ms else None,
        "decode_ceiling_attainment_pct": round(decode_attainment, 1) if decode_attainment is not None else None,
        "decode_ceiling_at_threads_attainment_pct": round(thread_attainment, 1) if thread_attainment is not None else None,
        "decode_theoretical_attainment_pct": round(decode_theo_attainment, 1) if decode_theo_attainment is not None else None,
        "achieved_decode_bw_gbs": round(achieved_decode_bw, 2) if achieved_decode_bw else None,
        "peak_compute_gflops": round(peak_gflops, 2) if peak_gflops else None,
        "achieved_prefill_gflops": round(achieved_prefill_gflops, 2) if achieved_prefill_gflops else None,
        "prefill_compute_attainment_pct": round(prefill_compute_attainment, 1) if prefill_compute_attainment is not None else None,
        "note": " ".join(notes) or None,
    }

    # --- Roofline Operating Points ---
    roof_points = []
    for row in sorted(summary_rows, key=lambda r: (r["phase"], r["threads"])):
        phase = row["phase"]
        cost = decode_cost if phase == "decode" else prefill_cost
        if not cost["bytes_per_token"]:
            continue
        tps = row["median_tokens_per_s"]
        intensity = cost["arithmetic_intensity"]
        achieved_gf = tps * cost["flops_per_token"] / 1e9
        eff_bw = tps * cost["bytes_per_token"] / 1e9
        roof_gf = None
        if fp32 and active_bw_for_roof and peak_gflops:
            roof_gf = min(peak_gflops, active_bw_for_roof * intensity)
        eff_pct = (achieved_gf / roof_gf * 100.0) if (roof_gf and roof_gf > 0) else None
        regime = "unknown"
        if fp32 and ridge_point and not fallback and not power_mismatch:
            # Heuristic evidence, with a guard band around the ridge. Require
            # both thread-matched measurements as well as the device peak.
            bw_t = _lookup_bw_for_threads(bw_sweep, row["threads"])
            gf_t = next((_positive(p.get("gflops")) for p in compute_sweep
                         if p.get("threads") == row["threads"]), None)
            if (bw_t and gf_t and achieved_gf <= min(gf_t, peak_gflops)
                    and eff_bw <= min(bw_t, measured_bw, theo_bw or math.inf)):
                if (intensity >= 1.2 * max(ridge_point, gf_t / bw_t)
                        and achieved_gf >= 0.7 * peak_gflops and eff_bw < 0.7 * bw_t):
                    regime = "compute_bound"
                elif (intensity <= 0.8 * min(ridge_point, gf_t / bw_t)
                      and eff_bw >= 0.7 * bw_t and achieved_gf < 0.7 * gf_t):
                    regime = "memory_bound"
        roof_points.append({
            "phase": phase,
            "threads": row["threads"],
            "complete": bool(row.get("complete")),
            "tokens_per_s": round(tps, 2),
            "arithmetic_intensity": round(intensity, 2),
            "achieved_gflops": round(achieved_gf, 2),
            "roof_gflops": round(roof_gf, 2) if roof_gf is not None else None,
            "efficiency_pct": round(eff_pct, 1) if eff_pct is not None else None,
            "effective_bw_gbs": round(eff_bw, 2),
            "regime": regime,
        })

    roofline = {
        "has_profile": profile is not None,
        "reference_only": not fp32,
        "bw_ceiling_gbs": round(active_bw_for_roof, 2) if active_bw_for_roof else None,
        "theoretical_bw_gbs": round(theo_bw, 2) if theo_bw else None,
        "compute_ceiling_gflops": round(peak_gflops, 2) if peak_gflops else None,
        "ridge_point": round(ridge_point, 2) if ridge_point else None,
        "decode_intensity": round(decode_cost["arithmetic_intensity"], 2),
        "prefill_intensity": round(prefill_cost["arithmetic_intensity"], 2),
        "cost_source": "unavailable" if not bytes_per_decode else decode_cost["source"],
        "curve": _build_roofline_curve(active_bw_for_roof, peak_gflops, theo_bw),
        "points": roof_points,
    }

    # --- Multi-Thread Scaling Efficiency & Amdahl Fit ---
    bw_t1 = _lookup_bw_for_threads(bw_sweep, 1) if bw_sweep else None
    scaling_rows = []
    for phase in ("prefill", "decode"):
        phase_rows = sorted(
            [r for r in summary_rows if r["phase"] == phase],
            key=lambda r: r["threads"],
        )
        t1_row = next((r for r in phase_rows if r["threads"] == 1), None)
        t1_tps = t1_row["median_tokens_per_s"] if t1_row else None
        for row in phase_rows:
            t = row["threads"]
            tps = row["median_tokens_per_s"]
            speedup = tps / t1_tps if t1_tps else None
            par_eff = (speedup / t * 100.0) if (speedup is not None and t > 0) else None
            # Amdahl's Law serial fraction f = (1/S - 1/T) / (1 - 1/T)
            amdahl_f = None
            if speedup is not None and t > 1 and speedup > 0:
                raw_f = ((1.0 / speedup) - (1.0 / t)) / (1.0 - (1.0 / t))
                if 0.0 <= raw_f <= 1.0:
                    amdahl_f = round(raw_f, 4)
            bw_t = _lookup_bw_for_threads(bw_sweep, t) if bw_sweep else None
            bw_su = (bw_t / bw_t1) if (bw_t and bw_t1 and bw_t1 > 0) else None
            dec_ceil_t = (
                (bw_t * 1e9 / bytes_per_decode)
                if (phase == "decode" and bw_t and bytes_per_decode > 0) else None
            )
            dec_att_t = (tps / dec_ceil_t * 100.0) if (dec_ceil_t and dec_ceil_t > 0) else None
            scaling_rows.append({
                "phase": phase,
                "threads": t,
                "tokens_per_s": round(tps, 2),
                "speedup_vs_1": round(speedup, 2) if speedup is not None else None,
                "parallel_efficiency_pct": round(par_eff, 1) if par_eff is not None else None,
                "amdahl_serial_fraction": amdahl_f,
                "bw_at_threads_gbs": round(bw_t, 2) if bw_t is not None else None,
                "bw_speedup_vs_1": round(bw_su, 2) if bw_su is not None else None,
                "decode_ceiling_at_threads_tps": round(dec_ceil_t, 2) if dec_ceil_t is not None else None,
                "decode_attainment_at_threads_pct": round(dec_att_t, 1) if dec_att_t is not None else None,
            })

    core_classes = topo.get("core_classes") or []
    p_core_phys = core_classes[0].get("physical_cores") if (topo.get("hybrid") and core_classes) else None
    p_core_log = core_classes[0].get("logical_threads") if (topo.get("hybrid") and core_classes) else None
    scaling = {
        "hybrid": bool(topo.get("hybrid")),
        "p_core_physical": p_core_phys,
        "p_core_logical": p_core_log,
        "physical_cores": topo.get("physical_cores") or hw.get("physical_cores"),
        "logical_threads": topo.get("logical_threads") or hw.get("logical_threads"),
        "rows": scaling_rows,
    }

    # --- Cache Residency & KV Footprint Analysis ---
    hierarchy = _extract_cache_hierarchy(topo)
    l3_bytes = hierarchy.get("l3_bytes")
    n_layers = (gguf_info or {}).get("n_layers")
    active_w = decode_cost["active_weight_bytes"]
    block_bytes = (gguf_info or {}).get("block_weight_bytes")
    single_layer_bytes = int(block_bytes / n_layers) if n_layers and block_bytes and not split else None
    kv_1k_mib = {k: round(v * 1024 / 2**20, 2) for k, v in kv_bytes_per_token(gguf_info or {}).items()}

    cache_analysis = {
        "hierarchy": hierarchy,
        "model_to_l3_ratio": round(active_w / l3_bytes, 1) if active_w and l3_bytes else None,
        "single_layer_mib": round(single_layer_bytes / 2**20, 2) if single_layer_bytes else None,
        "single_layer_fits_l3": bool(single_layer_bytes and l3_bytes and single_layer_bytes <= l3_bytes),
        "kv_1k_fp16_mib": kv_1k_mib.get("f16"),
        "kv_1k_q8_mib": kv_1k_mib.get("q8_0"),
        "kv_1k_q4_mib": kv_1k_mib.get("q4_0"),
    }

    # --- Automatic Bottleneck Diagnosis & Actionable Insights ---
    insights: list[dict] = []
    decode_best_pt = next(
        (p for p in roof_points if p["phase"] == "decode" and best_decode and p["threads"] == best_decode["threads"]),
        None,
    )
    prefill_best_pt = next(
        (p for p in roof_points if p["phase"] == "prefill" and best_prefill and p["threads"] == best_prefill["threads"]),
        None,
    )

    if not best_decode:
        primary_code, primary_label = "insufficient_data", "待完成生成测试"
        decode_diag = "完成至少一组生成测试后展示瓶颈分析。"
    elif mismatch:
        primary_code, primary_label = "profile_mismatch", "硬件快照不匹配"
        decode_diag = "请选用与推理实验同一台设备的硬件微基准。"
    elif not measured_bw:
        primary_code, primary_label = "needs_profile", "待运行硬件微基准"
        decode_diag = "点击右上角「运行硬件微基准」即可计算实测带宽上限与 Roofline。"
    elif decode_attainment is None:
        primary_code, primary_label = "insufficient_data", "缺少权重信息"
        decode_diag = "缺少每 token 权重读取量，无法计算带宽上限。"
    else:
        decode_diag = (
            f"每 token 读取约 {bytes_per_decode / 1e6:.1f} MB，当前达到峰值读带宽估算上限的 "
            f"{decode_attainment:.1f}%（等效带宽 {achieved_decode_bw:.1f} GB/s）。"
        )
        if thread_attainment is not None:
            decode_diag += f"同为 {best_decode['threads']} 线程时达到估算上限的 {thread_attainment:.1f}%。"
        if max(decode_attainment, thread_attainment or 0, decode_theo_attainment or 0) > 100:
            primary_code, primary_label = "estimate_exceeded", "高缓存命中（超出带宽上限）"
            decode_diag += "实测吞吐超出主存带宽估算上限，小模型在 L2/L3 缓存中有显著复用。"
        elif power_mismatch:
            primary_code, primary_label = "inconclusive", "电源模式不一致"
            decode_diag += "两次测试的供电或电源方案不同，建议统一后重测。"
        elif fallback or thread_attainment is None:
            primary_code, primary_label = "inconclusive", "缺少同线程带宽点"
            decode_diag += "运行完整原生微基准可补全同线程带宽对照。"
        elif decode_best_pt and decode_best_pt["regime"] == "compute_bound":
            primary_code, primary_label = "compute_bound", "计算瓶颈"
            decode_diag += (
                f"算术强度高于拐点，计算吞吐达到峰值的 {decode_best_pt['efficiency_pct']:.1f}%。"
            )
        elif (thread_attainment >= 70 and decode_attainment >= 55
              and (not fp32 or decode_best_pt and decode_best_pt["regime"] == "memory_bound")):
            primary_code, primary_label = "memory_bandwidth", "内存带宽瓶颈"
            decode_diag += "生成阶段受内存带宽主导，可尝试更低比特量化或 GPU 卸载提速。"
        else:
            primary_code, primary_label = "inconclusive", "反量化与调度开销"
            decode_diag += "带宽尚未打满，主要受反量化、线程同步或小模型调度开销影响。"

    if not best_prefill:
        prefill_diag = "暂无输入处理测试结果。"
    elif not achieved_prefill_gflops:
        prefill_diag = "缺少模型结构参数，暂不折算输入处理算力。"
    else:
        prefill_diag = (
            f"输入处理 {actual_prefill_tps:.2f} tokens/s，等效算力约 "
            f"{achieved_prefill_gflops:.1f} GFLOP/s。"
        )
        if not fp32:
            prefill_diag += "量化模型走整数点积内核，FP32 峰值仅作参照。"
        elif prefill_compute_attainment is not None:
            prefill_diag += f"达到 FP32 峰值算力的 {prefill_compute_attainment:.1f}%。"
            if prefill_best_pt and prefill_best_pt["regime"] == "compute_bound":
                prefill_diag += "输入处理处于计算瓶颈区。"
            elif prefill_compute_attainment > 100:
                prefill_diag += "高于 FP32 基准峰值，请检查测试条件。"
        else:
            prefill_diag += "运行微基准后可对比 FP32 算力峰值。"

    power_plan = str(recorded.get("power_plan") or "")
    if "a1841308" in power_plan.lower() or "节能" in power_plan or "power saver" in power_plan.lower():
        insights.append({
            "severity": "warn",
            "title": "当前处于 Windows「节能」模式",
            "detail": "切换至「高性能」或「平衡」电源方案通常可明显提升 CPU 睿频与带宽表现。",
        })
    if power_mismatch:
        insights.append({
            "severity": "warn", "title": "供电或电源方案不一致",
            "detail": "推理实验与硬件微基准的电源设置不同，建议统一条件复测。",
        })

    if measured_bw and theo_bw and (measured_bw > theo_bw or measured_bw / theo_bw < 0.65):
        insights.append({
            "severity": "warn" if measured_bw > theo_bw else "info",
            "title": f"实测读带宽达理论规格的 {measured_bw / theo_bw * 100:.1f}%",
            "detail": f"实测 {measured_bw:.1f} GB/s，规格理论值 {theo_bw:.1f} GB/s。",
        })

    if cache_analysis["model_to_l3_ratio"] is not None:
        ratio = cache_analysis["model_to_l3_ratio"]
        insights.append({
            "severity": "info",
            "title": f"活跃权重约为 L3 缓存的 {ratio:.1f} 倍",
            "detail": f"活跃权重约 {active_w / 2**20:.1f} MiB，L3 共享缓存 {hierarchy['l3_mib']} MiB。",
        })

    decode_scaling = [r for r in scaling_rows if r["phase"] == "decode" and r["parallel_efficiency_pct"] is not None]
    if decode_scaling:
        max_row = decode_scaling[-1]
        if max_row["threads"] >= 4 and max_row["parallel_efficiency_pct"] < 55.0:
            insights.append({
                "severity": "info",
                "title": f"{max_row['threads']} 线程生成并行效率 {max_row['parallel_efficiency_pct']:.1f}%",
                "detail": "可结合「自动调优」寻找最佳线程数，通常与 P-Core 数量或带宽拐点接近。",
            })

    if capabilities and capabilities.get("gpu_hint") and not capabilities.get("gpu_offload_supported"):
        insights.append({
            "severity": "tip",
            "title": "当前后端未启用 GPU 卸载",
            "detail": capabilities["gpu_hint"],
        })

    # Insight 6: SIMD & Active llama.cpp CPU DLL match
    active_dll = (capabilities or {}).get("active_cpu_dll")
    flags = simd.get("flags") or {}
    if active_dll:
        enabled_simd = [k for k in ("AVX2", "FMA", "AVX-VNNI", "AVX-512F") if flags.get(k)]
        insights.append({
            "severity": "info",
            "title": f"当前 llama.cpp 加载了 {active_dll}",
            "detail": (
                f"CPU 支持 {', '.join(enabled_simd) or '标准 x86-64'}（{simd.get('simd_width_bits', 128)}-bit SIMD）。"
                + ("支持 AVX-VNNI 可加速低比特整数点积反量化。" if flags.get("AVX-VNNI") else "")
            ),
        })

    return {
        "experiment_id": experiment["id"],
        "workload": {**asdict(workload), "ubatch": n_ubatch},
        "profile_id": (selected or {}).get("id"),
        "profile_engine": (selected or {}).get("engine"),
        "profile_started": (selected or {}).get("started"),
        "model": gguf_info or {
            "name": model_path.stem,
            "file_bytes": file_bytes,
            "weight_bytes": file_bytes,
            "active_weight_bytes": file_bytes,
            "quant_type": backend_info.get("model_type"),
        },
        "ceiling_comparison": ceiling_comparison,
        "roofline": roofline,
        "scaling": scaling,
        "cache_analysis": cache_analysis,
        "bottleneck": {
            "primary_code": primary_code,
            "primary_label": primary_label,
            "decode_diagnosis": decode_diag,
            "prefill_diagnosis": prefill_diag,
            "decode_regime": decode_best_pt["regime"] if decode_best_pt else "unknown",
            "prefill_regime": prefill_best_pt["regime"] if prefill_best_pt else "unknown",
            "insights": insights,
        },
    }


def _pct_delta(base: float | None, target: float | None) -> float | None:
    if base is None or target is None or base == 0:
        return None
    return round((target - base) / base * 100.0, 2)


def compare_profiles(base: dict, target: dict) -> dict:
    """Compare two hardware profiles (e.g., power plans, BIOS/XMP, or thermal states)."""
    bs, ts = base.get("summary") or {}, target.get("summary") or {}
    be, te = base.get("environment") or {}, target.get("environment") or {}

    def metric(key: str) -> dict:
        bv, tv = bs.get(key), ts.get(key)
        return {
            "base": bv,
            "target": tv,
            "delta": round(tv - bv, 2) if (bv is not None and tv is not None) else None,
            "delta_pct": _pct_delta(bv, tv),
        }

    b_sweep = {p["threads"]: p for p in ((base.get("bandwidth") or {}).get("sweep") or [])}
    t_sweep = {p["threads"]: p for p in ((target.get("bandwidth") or {}).get("sweep") or [])}
    threads = sorted(set(b_sweep) | set(t_sweep))
    bw_rows = []
    for t in threads:
        bp, tp = b_sweep.get(t), t_sweep.get(t)
        bv = bp.get("read_gbs") if bp else None
        tv = tp.get("read_gbs") if tp else None
        bw_rows.append({
            "threads": t,
            "base_read_gbs": round(bv, 2) if bv is not None else None,
            "target_read_gbs": round(tv, 2) if tv is not None else None,
            "delta_pct": _pct_delta(bv, tv),
        })

    cache_diff = {}
    b_cl, t_cl = bs.get("cache_levels") or {}, ts.get("cache_levels") or {}
    for tier in ("l1", "l2", "l3", "dram"):
        bl, tl = b_cl.get(tier) or {}, t_cl.get(tier) or {}
        cache_diff[tier] = {
            "base_bw_gbs": bl.get("bw_gbs"),
            "target_bw_gbs": tl.get("bw_gbs"),
            "bw_delta_pct": _pct_delta(bl.get("bw_gbs"), tl.get("bw_gbs")),
            "base_latency_ns": bl.get("latency_ns"),
            "target_latency_ns": tl.get("latency_ns"),
            "latency_delta_pct": _pct_delta(bl.get("latency_ns"), tl.get("latency_ns")),
        }

    env_changes = []
    for key, label in (("power_plan", "电源方案"), ("ac_power", "供电状态"), ("cpu", "处理器"), ("os", "操作系统")):
        if be.get(key) != te.get(key):
            env_changes.append({"field": label, "base": be.get(key), "target": te.get(key)})

    return {
        "base": {"id": base["id"], "started": base.get("started"), "mode": base.get("mode"), "power_plan": be.get("power_plan")},
        "target": {"id": target["id"], "started": target.get("started"), "mode": target.get("mode"), "power_plan": te.get("power_plan")},
        "metrics": {
            "measured_read_gbs": metric("measured_read_gbs"),
            "measured_triad_gbs": metric("measured_triad_gbs"),
            "peak_compute_gflops": metric("peak_compute_gflops"),
            "single_thread_gflops": metric("single_thread_gflops"),
            "ridge_point_flops_per_byte": metric("ridge_point_flops_per_byte"),
        },
        "bandwidth_by_threads": bw_rows,
        "cache_diff": cache_diff,
        "environment_changes": env_changes,
    }


def compare_experiments(base: dict, target: dict) -> dict:
    """Compare two E001 benchmark experiments for regression / quantization / tuning diff."""
    def best_phase(exp: dict, phase: str) -> dict | None:
        rows = [r for r in (exp.get("summary") or []) if r.get("phase") == phase]
        return max(rows, key=lambda r: r["median_tokens_per_s"], default=None)

    b_pref, t_pref = best_phase(base, "prefill"), best_phase(target, "prefill")
    b_dec, t_dec = best_phase(base, "decode"), best_phase(target, "decode")
    b_map = {(r["threads"], r["phase"]): r["median_tokens_per_s"] for r in (base.get("summary") or [])}
    t_map = {(r["threads"], r["phase"]): r["median_tokens_per_s"] for r in (target.get("summary") or [])}
    all_threads = sorted({k[0] for k in b_map} | {k[0] for k in t_map})

    thread_rows = []
    for t in all_threads:
        bp, tp = b_map.get((t, "prefill")), t_map.get((t, "prefill"))
        bd, td = b_map.get((t, "decode")), t_map.get((t, "decode"))
        thread_rows.append({
            "threads": t,
            "base_prefill_tps": round(bp, 2) if bp is not None else None,
            "target_prefill_tps": round(tp, 2) if tp is not None else None,
            "prefill_delta_pct": _pct_delta(bp, tp),
            "base_decode_tps": round(bd, 2) if bd is not None else None,
            "target_decode_tps": round(td, 2) if td is not None else None,
            "decode_delta_pct": _pct_delta(bd, td),
        })

    b_peak, t_peak = base.get("peak_mib"), target.get("peak_mib")
    be, te = base.get("environment") or {}, target.get("environment") or {}
    bb, tb = base.get("backend") or {}, target.get("backend") or {}
    diffs = []
    bw = CpuWorkload(**base.get("workload", {}))
    tw = CpuWorkload(**target.get("workload", {}))
    for label, before, after in (
        ("输入长度", bw.prompt, tw.prompt), ("生成长度", bw.generation, tw.generation),
        ("预填深度", bw.depth, tw.depth), ("Batch", bw.batch, tw.batch),
        ("微批", bb.get("n_ubatch") or bw.microbatch, tb.get("n_ubatch") or tw.microbatch),
    ):
        if before != after:
            diffs.append({"field": label, "base": before, "target": after})
    if Path(base["model"]).name != Path(target["model"]).name:
        diffs.append({"field": "模型文件", "base": Path(base["model"]).name, "target": Path(target["model"]).name})
    if bb.get("build_number") != tb.get("build_number"):
        diffs.append({"field": "llama.cpp 构建", "base": bb.get("build_number"), "target": tb.get("build_number")})
    if be.get("power_plan") != te.get("power_plan"):
        diffs.append({"field": "电源方案", "base": be.get("power_plan"), "target": te.get("power_plan")})

    return {
        "base": {"id": base["id"], "model": Path(base["model"]).name, "started": base.get("started")},
        "target": {"id": target["id"], "model": Path(target["model"]).name, "started": target.get("started")},
        "best_prefill": {
            "base_tps": round(b_pref["median_tokens_per_s"], 2) if b_pref else None,
            "base_threads": b_pref["threads"] if b_pref else None,
            "target_tps": round(t_pref["median_tokens_per_s"], 2) if t_pref else None,
            "target_threads": t_pref["threads"] if t_pref else None,
            "delta_pct": _pct_delta(
                b_pref["median_tokens_per_s"] if b_pref else None,
                t_pref["median_tokens_per_s"] if t_pref else None,
            ),
        },
        "best_decode": {
            "base_tps": round(b_dec["median_tokens_per_s"], 2) if b_dec else None,
            "base_threads": b_dec["threads"] if b_dec else None,
            "target_tps": round(t_dec["median_tokens_per_s"], 2) if t_dec else None,
            "target_threads": t_dec["threads"] if t_dec else None,
            "delta_pct": _pct_delta(
                b_dec["median_tokens_per_s"] if b_dec else None,
                t_dec["median_tokens_per_s"] if t_dec else None,
            ),
        },
        "peak_mib": {
            "base": round(b_peak, 1) if b_peak is not None else None,
            "target": round(t_peak, 1) if t_peak is not None else None,
            "delta_mib": round(t_peak - b_peak, 1) if (b_peak is not None and t_peak is not None) else None,
            "delta_pct": _pct_delta(b_peak, t_peak),
        },
        "by_threads": thread_rows,
        "condition_diffs": diffs,
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="InferLab Profiler · 硬件内存带宽、Cache 层级与峰值算力微基准")
    parser.add_argument("--mode", choices=("full", "quick"), default="full", help="测试模式：full（完整）或 quick（快速）")
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="结果目录，默认 results")
    opts = parser.parse_args(argv)
    try:
        profile = run_hardware_profile(ROOT, opts.output, mode=opts.mode)
    except (RuntimeError, OSError, ValueError) as exc:
        parser.error(str(exc))
    s = profile["summary"]
    print(f"硬件分析完成: {profile['id']} ({profile['engine']}, {profile['duration_s']}s)")
    if s.get("theoretical_bw_gbs"):
        print(f"  理论内存带宽 : {s['theoretical_bw_gbs']:.1f} GB/s")
    if s.get("measured_read_gbs"):
        pct = f" ({s['bw_efficiency_vs_theoretical_pct']:.1f}% 理论)" if s.get("bw_efficiency_vs_theoretical_pct") else ""
        threads = s.get("measured_read_threads")
        suffix = f" @ {threads}T" if threads else "（线程数未知）"
        print(f"  实测持续读带宽: {s['measured_read_gbs']:.2f} GB/s{suffix}{pct}")
    if s.get("measured_triad_gbs"):
        print(f"  实测 Triad 带宽: {s['measured_triad_gbs']:.2f} GB/s")
    if s.get("peak_compute_gflops"):
        threads = s.get("peak_compute_threads")
        suffix = f" @ {threads}T" if threads else "（线程数未知）"
        print(f"  实测 FP32 峰值 : {s['peak_compute_gflops']:.1f} GFLOP/s{suffix}")
    if s.get("ridge_point_flops_per_byte"):
        print(f"  Roofline 拐点  : {s['ridge_point_flops_per_byte']:.2f} FLOP/Byte")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
