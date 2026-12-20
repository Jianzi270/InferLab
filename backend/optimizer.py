"""Phase 3 Auto Optimizer: deterministic screening, Bayesian GP search, and ABBA validation."""

from __future__ import annotations

import csv
import itertools
import json
import math
import os
import threading
import time
import warnings
from concurrent.futures import CancelledError
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from statistics import median
from threading import Event, Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .bench import DECODE, PREFILL
from .gguf import inspect_gguf
from .profiler import _atomic_write_json
from .runtime import environment, now
from .trials import measure

_COMPAT_KEYS = (
    "name", "architecture", "total_params", "n_layers",
    "embedding_length", "vocab_size", "head_count", "head_count_kv",
)
_KV_BITS = {"f16": 16.0, "q8_0": 8.0, "q4_0": 4.0}
_VALID_STATUSES = {"running", "cancelling", "completed", "failed", "cancelled", "no_match", "interrupted"}


class Search(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    models: list[str] = Field(min_length=1, max_length=8)
    threads: list[int] = Field(min_length=1, max_length=64)
    batches: list[int] = Field(min_length=1, max_length=32)
    gpu_layers: list[int] = Field(min_length=1, max_length=32)
    caches: list[Literal["f16", "q8_0", "q4_0"]] = Field(min_length=1, max_length=3)
    objective: Literal["decode", "prefill", "balanced"] = "decode"
    strategy: Literal["screen", "bayesian"] = "screen"
    budget: int = Field(default=8, ge=1, le=128)
    repeats: int = Field(default=3, ge=2, le=10)
    prompt: int = Field(default=PREFILL, ge=1, le=131072)
    generation: int = Field(default=DECODE, ge=1, le=32768)
    depth: int = Field(default=0, ge=0, le=131072)
    ubatch: int | None = Field(default=None, ge=1, le=8192)
    max_rss_mib: float | None = Field(default=None, gt=0)
    min_prefill: float | None = Field(default=None, ge=0)
    min_decode: float | None = Field(default=None, ge=0)


def model_info(path: Path) -> dict:
    """Inspect a GGUF file and attach mtime_ns for mid-search mutation checks."""
    info = inspect_gguf(path)
    if not info.get("tensor_count") or not info.get("total_params"):
        raise ValueError(f"无法读取完整的 GGUF 模型元数据：{path.name}")
    info["mtime_ns"] = path.stat().st_mtime_ns
    return info


def _cfg_key(row: dict) -> tuple:
    return (row["model"], row["threads"], row["batch"], row["gpu_layers"], row["kv_cache"])


def _check_unique(values: list, label: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{label} 不能包含重复项")


def plan(req: Search, models: dict[str, dict], caps: dict) -> tuple[int, list[dict]]:
    """Validate tuning request & capabilities, returning (total_space, planned_configs)."""
    if not caps or not caps.get("exists"):
        raise ValueError("未找到可用的 llama-bench 可执行文件")
    flags = caps.get("supported_flags") or {}
    for flag in ("ngl", "batch", "json_output"):
        if not flags.get(flag):
            raise ValueError(f"llama-bench 缺少所需选项 {flag}")

    for name, val in (("max_rss_mib", req.max_rss_mib), ("min_prefill", req.min_prefill), ("min_decode", req.min_decode)):
        if val is not None and not math.isfinite(val):
            raise ValueError(f"约束 {name} 必须为有限数值")

    _check_unique(req.models, "模型列表")
    _check_unique(req.threads, "线程数")
    _check_unique(req.batches, "批大小")
    _check_unique(req.gpu_layers, "GPU 卸载层数")
    _check_unique(req.caches, "KV 缓存精度")

    max_threads = os.cpu_count() or 256
    if any(t < 1 or t > max_threads for t in req.threads):
        raise ValueError(f"线程数必须在 1 到 {max_threads} 之间")
    if any(b < 1 or b > 8192 for b in req.batches):
        raise ValueError("批大小必须在 1 到 8192 之间")
    if req.ubatch is not None:
        if req.ubatch > min(req.batches):
            raise ValueError("微批大小不能超过所选的最小 Batch")
        if not flags.get("ubatch"):
            raise ValueError("设置微批大小需要后端支持 ubatch (-ub)")
    if req.depth and not flags.get("depth"):
        raise ValueError("设置预填上下文需要后端支持 depth (-d)")
    if any(g < 0 for g in req.gpu_layers):
        raise ValueError("GPU 卸载层数不能为负数")

    if any(c != "f16" for c in req.caches):
        for flag in ("cache_type_k", "cache_type_v", "flash_attn"):
            if not flags.get(flag):
                raise ValueError(f"量化 KV 缓存需要后端支持 {flag}")

    # Validate model metadata presence and cross-quant family compatibility
    for m in req.models:
        if m not in models or not isinstance(models[m], dict):
            raise ValueError(f"缺少模型元数据：{m}")
    base_meta = models[req.models[0]]
    for m in req.models[1:]:
        other = models[m]
        for key in _COMPAT_KEYS:
            if base_meta.get(key) != other.get(key):
                raise ValueError(f"多模型调优仅支持同源不同量化版本（{key} 不一致）")

    if any(g > 0 for g in req.gpu_layers):
        if not caps.get("gpu_devices"):
            raise ValueError("当前 llama-bench 未检测到可用 GPU 设备，无法设置大于 0 的卸载层数")
        n_layers = base_meta.get("n_layers")
        if isinstance(n_layers, int) and n_layers > 0:
            if any(g > n_layers + 1 for g in req.gpu_layers):
                raise ValueError(f"GPU 卸载层数不能超过模型层数 + 1（{n_layers + 1}）")

    axes = (req.models, req.threads, req.batches, req.gpu_layers, req.caches)
    total = math.prod(len(a) for a in axes)
    if total > 1 and req.budget < 2:
        raise ValueError("多组合搜索的初筛上限至少为 2")

    target = min(total, req.budget)
    base = dict(
        model=req.models[0],
        threads=req.threads[0],
        batch=req.batches[0],
        gpu_layers=req.gpu_layers[0],
        kv_cache=req.caches[0],
    )

    rows: list[dict] = []
    seen: set[tuple] = set()

    def add(cfg: dict) -> bool:
        k = _cfg_key(cfg)
        if k in seen:
            return False
        seen.add(k)
        rows.append(cfg)
        return True

    # 1. Baseline + diagonal Latin coverage (covers every value of every axis in max(len(axis)) rows)
    max_len = max(len(a) for a in axes)
    for idx in range(max_len):
        if len(rows) >= target:
            break
        add(dict(
            model=req.models[idx % len(req.models)],
            threads=req.threads[idx % len(req.threads)],
            batch=req.batches[idx % len(req.batches)],
            gpu_layers=req.gpu_layers[idx % len(req.gpu_layers)],
            kv_cache=req.caches[idx % len(req.caches)],
        ))

    # 2. One-factor-at-a-time (OFAT) controls anchored to baseline
    for field, values in (
        ("gpu_layers", req.gpu_layers),
        ("kv_cache", req.caches),
        ("model", req.models),
        ("threads", req.threads),
        ("batch", req.batches),
    ):
        for val in values[1:]:
            if len(rows) >= target:
                break
            add(base | {field: val})

    # 3. Deterministic stratified fill from remaining Cartesian product
    if len(rows) < target:
        remaining = [
            dict(model=m, threads=t, batch=b, gpu_layers=g, kv_cache=c)
            for m, t, b, g, c in itertools.product(*axes)
            if (m, t, b, g, c) not in seen
        ]
        need = target - len(rows)
        if need >= len(remaining):
            for cfg in remaining:
                add(cfg)
        else:
            step = len(remaining) / need
            for i in range(need):
                add(remaining[int(i * step)])

    return total, rows


def _paired_score(sample: dict, objective: str, prompt: int = PREFILL, generation: int = DECODE) -> float:
    pref = float(sample["prefill"])
    dec = float(sample["decode"])
    if objective == "decode":
        return dec
    if objective == "prefill":
        return pref
    if objective == "balanced":
        return 1.0 / (prompt / pref + generation / dec)
    raise ValueError(f"不支持的优化目标 {objective}")


def evaluate(samples: list[dict], req: Search) -> dict:
    """Summarize paired samples against constraints using medians and worst-case peak RSS."""
    if not samples:
        return dict(prefill=0.0, decode=0.0, peak_mib=None, eligible=False,
                    reason="缺少有效样本", score=0.0, low=0.0, high=0.0)

    failed = [s for s in samples if s.get("status") != "completed"]
    completed = [s for s in samples if s.get("status") == "completed"]
    prefill = float(median(s["prefill"] for s in completed)) if completed else 0.0
    decode = float(median(s["decode"] for s in completed)) if completed else 0.0
    peaks = [s.get("peak_mib") for s in completed]
    peak_mib = None if (not completed or any(p is None for p in peaks)) else float(max(peaks))

    if failed:
        reason = next((s.get("error") for s in failed if s.get("error")), "测量失败或已取消")
        return dict(prefill=prefill, decode=decode, peak_mib=peak_mib, eligible=False,
                    reason=reason, score=0.0, low=0.0, high=0.0)

    scores = [_paired_score(s, req.objective, req.prompt, req.generation) for s in completed]
    score = float(median(scores))
    low = float(min(scores))
    high = float(max(scores))

    reasons: list[str] = []
    if req.max_rss_mib is not None:
        if peak_mib is None:
            reasons.append("无法确认峰值内存")
        elif peak_mib > req.max_rss_mib:
            reasons.append(f"峰值内存 {peak_mib:.1f} MiB 超过上限 {req.max_rss_mib:.1f} MiB")
    if req.min_prefill is not None and prefill < req.min_prefill:
        reasons.append(f"输入处理 {prefill:.1f} < 下限 {req.min_prefill:.1f} t/s")
    if req.min_decode is not None and decode < req.min_decode:
        reasons.append(f"文本生成 {decode:.1f} < 下限 {req.min_decode:.1f} t/s")

    return dict(
        prefill=prefill,
        decode=decode,
        peak_mib=peak_mib,
        eligible=not reasons,
        reason="; ".join(reasons) if reasons else None,
        score=score,
        low=low,
        high=high,
    )


def decide(rows: list[dict]) -> dict | None:
    """Rank validated eligible candidates, flag overlapping ranges, and compute gain vs baseline."""
    valid = [r for r in rows if (r.get("validation") or {}).get("eligible")]
    if not valid:
        return None
    ranked = sorted(valid, key=lambda r: r["validation"]["score"], reverse=True)
    winner = ranked[0]
    w_low = winner["validation"]["low"]
    w_high = winner["validation"]["high"]
    overlaps = [
        r["id"] for r in ranked[1:]
        if r["validation"]["high"] >= w_low and r["validation"]["low"] <= w_high
    ]
    base_val = rows[0].get("validation") if rows else None
    gain_pct = None
    if base_val and base_val.get("eligible") and base_val["score"] > 0:
        gain_pct = (winner["validation"]["score"] - base_val["score"]) / base_val["score"] * 100.0
    return dict(
        winner=winner["id"],
        ranking=[r["id"] for r in ranked],
        gain_pct=gain_pct,
        overlaps=overlaps,
    )


# ---------------------------------------------------------------------------
# Bayesian Gaussian Process Surrogate (Expected Improvement Acquisition)
# ---------------------------------------------------------------------------

def _encode_cfg(cfg: dict, req: Search) -> list[float]:
    m_idx = req.models.index(cfg["model"]) / max(1, len(req.models) - 1) if len(req.models) > 1 else 0.0
    t_lo, t_hi = math.log2(min(req.threads)), math.log2(max(req.threads))
    t_norm = (math.log2(cfg["threads"]) - t_lo) / (t_hi - t_lo) if t_hi > t_lo else 0.0
    b_lo, b_hi = math.log2(min(req.batches)), math.log2(max(req.batches))
    b_norm = (math.log2(cfg["batch"]) - b_lo) / (b_hi - b_lo) if b_hi > b_lo else 0.0
    g_lo, g_hi = min(req.gpu_layers), max(req.gpu_layers)
    g_norm = (cfg["gpu_layers"] - g_lo) / (g_hi - g_lo) if g_hi > g_lo else 0.0
    kv_norm = (_KV_BITS.get(cfg["kv_cache"], 16.0) - 4.0) / 12.0
    return [m_idx, t_norm, b_norm, g_norm, kv_norm]


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _expected_improvement(mu: float, sigma: float, best_y: float, xi: float = 0.02) -> float:
    if sigma <= 1e-9:
        return max(0.0, mu - best_y - xi)
    imp = mu - best_y - xi
    z = imp / sigma
    return max(0.0, imp * _norm_cdf(z) + sigma * _norm_pdf(z))


# Per-dimension Matérn-5/2 length scales for [model, threads, batch, gpu_layers, kv_cache].
# gpu_layers and model create steep throughput cliffs (e.g. CPU vs full GPU offload),
# so shorter length scales prevent high-throughput GPU points from bleeding into CPU/partial configs.
_AXIS_LENGTH_SCALES = (0.35, 0.80, 0.80, 0.22, 0.60)


class BayesianAdvisor:
    """Anisotropic ARD Gaussian Process (Matérn 5/2) with NumPy Cholesky & RBF fallbacks."""

    def __init__(self, req: Search):
        self.req = req
        self.engine = "rbf-fallback"
        try:
            import numpy  # noqa: F401
            try:
                from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: F401
                self.engine = "sklearn-gp-matern"
            except ImportError:
                self.engine = "numpy-gp-matern"
        except ImportError:
            self.engine = "rbf-fallback"

    def suggest(self, observed: list[tuple[dict, float]], pool: list[dict]) -> tuple[dict, dict]:
        if len(observed) < 2:
            return pool[0], {"engine": self.engine, "predicted": None, "std": None, "ei": None}
        X_obs = [_encode_cfg(c, self.req) for c, _ in observed]
        y_obs = [float(y) for _, y in observed]
        y_mean = sum(y_obs) / len(y_obs)
        y_std = math.sqrt(sum((y - y_mean) ** 2 for y in y_obs) / len(y_obs)) or 1.0
        y_norm = [(y - y_mean) / y_std for y in y_obs]
        best_norm = max(y_norm)
        X_cand = [_encode_cfg(c, self.req) for c in pool]

        if self.engine == "sklearn-gp-matern":
            preds = self._predict_sklearn(X_obs, y_norm, X_cand)
        elif self.engine == "numpy-gp-matern":
            preds = self._predict_numpy_gp(X_obs, y_norm, X_cand)
        else:
            preds = self._predict_rbf(X_obs, y_norm, X_cand)

        best_i = 0
        best_ei = -1.0
        best_meta: dict = {}
        for i, (mu_n, std_n) in enumerate(preds):
            ei = _expected_improvement(mu_n, std_n, best_norm)
            if ei > best_ei:
                best_ei = ei
                best_i = i
                best_meta = {
                    "engine": self.engine,
                    "predicted": round(mu_n * y_std + y_mean, 3),
                    "std": round(std_n * y_std, 3),
                    "ei": round(ei, 5),
                }
        return pool[best_i], best_meta

    @staticmethod
    def _predict_sklearn(X_obs, y_norm, X_cand):
        import numpy as np
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        X_tr = np.asarray(X_obs, dtype=float)
        X_te = np.asarray(X_cand, dtype=float)
        y_tr = np.asarray(y_norm, dtype=float)
        dim = X_tr.shape[1]
        init_ls = list(_AXIS_LENGTH_SCALES[:dim]) + [0.5] * max(0, dim - len(_AXIS_LENGTH_SCALES))

        kernel = (
            ConstantKernel(1.0, (1e-2, 1e2))
            * Matern(length_scale=init_ls, length_scale_bounds=(0.05, 10.0), nu=2.5)
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 1.0))
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=False,
            n_restarts_optimizer=2,
            random_state=42,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(X_tr, y_tr)
            mu, std = gp.predict(X_te, return_std=True)
        return [(float(m), max(float(s), 1e-6)) for m, s in zip(mu, std)]

    @staticmethod
    def _matern52(A, B, scales):
        import numpy as np

        diff = (A[:, None, :] - B[None, :, :]) / scales[None, None, :]
        r2 = np.sum(diff * diff, axis=2)
        r = np.sqrt(np.maximum(r2, 0.0))
        s5r = math.sqrt(5.0) * r
        return (1.0 + s5r + (5.0 / 3.0) * r2) * np.exp(-s5r)

    @classmethod
    def _predict_numpy_gp(cls, X_obs, y_norm, X_cand):
        import numpy as np

        X_tr = np.asarray(X_obs, dtype=float)
        X_te = np.asarray(X_cand, dtype=float)
        y_tr = np.asarray(y_norm, dtype=float)
        if len(X_te) == 0:
            return []
        n, dim = X_tr.shape
        base = np.asarray(
            list(_AXIS_LENGTH_SCALES[:dim]) + [0.5] * max(0, dim - len(_AXIS_LENGTH_SCALES)),
            dtype=float,
        )
        eye = np.eye(n, dtype=float)

        best_lml = -float("inf")
        best_state = None
        for mult in (0.6, 1.0, 1.6, 2.5):
            scales = base * mult
            K0 = cls._matern52(X_tr, X_tr, scales)
            for noise in (0.02, 0.08):
                K = K0 + (noise + 1e-6) * eye
                try:
                    L = np.linalg.cholesky(K)
                except np.linalg.LinAlgError:
                    continue
                alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_tr))
                lml = -0.5 * float(np.dot(y_tr, alpha)) - float(np.sum(np.log(np.diag(L))))
                if lml > best_lml:
                    best_lml = lml
                    best_state = (scales, L, alpha)

        if best_state is None:
            return cls._predict_rbf(X_obs, y_norm, X_cand)

        scales, L, alpha = best_state
        K_star = cls._matern52(X_tr, X_te, scales)
        mu = K_star.T @ alpha
        V = np.linalg.solve(L, K_star)
        var = np.maximum(1e-8, 1.0 - np.sum(V * V, axis=0))
        std = np.sqrt(var)
        return [(float(m), max(float(s), 1e-6)) for m, s in zip(mu, std)]

    @staticmethod
    def _predict_rbf(X_obs, y_norm, X_cand):
        out = []
        scales = _AXIS_LENGTH_SCALES
        for xc in X_cand:
            weights = []
            min_d2 = float("inf")
            for xo in X_obs:
                d2 = sum(
                    ((a - b) / (scales[i] if i < len(scales) else 0.5)) ** 2
                    for i, (a, b) in enumerate(zip(xc, xo))
                )
                min_d2 = min(min_d2, d2)
                weights.append(math.exp(-0.5 * d2))
            w_sum = sum(weights)
            if w_sum > 1e-9:
                mu = sum(w * y for w, y in zip(weights, y_norm)) / w_sum
                var = sum(w * (y - mu) ** 2 for w, y in zip(weights, y_norm)) / w_sum
            else:
                mu, var = 0.0, 1.0
            std = math.sqrt(var + (1.0 - math.exp(-0.5 * min_d2)))
            out.append((mu, max(std, 1e-4)))
        return out


# ---------------------------------------------------------------------------
# Two-Stage Search Execution (Screen / Bayesian -> Counterbalanced Validation)
# ---------------------------------------------------------------------------

def _verify_models_unchanged(record: dict) -> None:
    for mpath, info in (record.get("models") or {}).items():
        stat = Path(mpath).stat()
        if stat.st_size != info.get("file_bytes") or stat.st_mtime_ns != info.get("mtime_ns"):
            raise ValueError(f"模型文件在调优过程中发生变化：{Path(mpath).name}")


def search(
    record: dict,
    req: Search,
    folder: Path,
    bench: Path,
    flags: dict,
    cancel: Event,
    publish,
) -> None:
    """Execute Stage 1 screening (deterministic or Bayesian GP) + Stage 2 ABBA validation."""
    rows: list[dict] = record["candidates"]
    record.setdefault("done", 0)
    record["stage"] = "screen"
    record["repeat"] = 0

    # Optional Bayesian adaptive candidate replacement beyond initial exploration seeds
    bayesian = req.strategy == "bayesian" and len(rows) > 3
    advisor = BayesianAdvisor(req) if bayesian else None
    all_space: list[dict] = []
    if bayesian:
        record["surrogate_engine"] = advisor.engine
        all_space = [
            dict(model=m, threads=t, batch=b, gpu_layers=g, kv_cache=c)
            for m, t, b, g, c in itertools.product(
                req.models, req.threads, req.batches, req.gpu_layers, req.caches
            )
        ]

    # Pre-set initial total = screening count (validation count added once finalists are known)
    record["total"] = len(rows)
    publish()

    observed_gp: list[tuple[dict, float]] = []
    seen_keys: set[tuple] = set()
    n_init = min(max(3, len(req.models) + 1), len(rows)) if bayesian else len(rows)
    workload: dict = {}
    if req.prompt != PREFILL:
        workload["prompt"] = req.prompt
    if req.generation != DECODE:
        workload["generation"] = req.generation
    if req.depth:
        workload["depth"] = req.depth
    if req.ubatch is not None:
        workload["ubatch"] = req.ubatch

    for idx, row in enumerate(rows):
        if cancel.is_set():
            raise CancelledError

        # In Bayesian mode, after initial seed rows, adaptively choose next candidate from full space
        if bayesian and idx >= n_init and advisor is not None:
            pool = [c for c in all_space if _cfg_key(c) not in seen_keys]
            if pool:
                picked, meta = advisor.suggest(observed_gp, pool)
                row["config"] = picked
                row["surrogate"] = meta

        record["current"] = row["id"]
        publish()
        trial_cfg = (row["config"] | workload) if workload else row["config"]
        res = measure(folder, bench, trial_cfg, f"{row['id']}-screen", cancel, flags)
        sample_rec = dict(res, stage="screen")
        row["samples"].append(sample_rec)
        if res.get("status") == "cancelled":
            publish()
            raise CancelledError
        _verify_models_unchanged(record)

        screen_metric = evaluate([sample_rec], req)
        row["screen"] = screen_metric
        seen_keys.add(_cfg_key(row["config"]))
        if res.get("status") == "completed":
            gp_score = screen_metric["score"] if screen_metric["eligible"] else screen_metric["score"] * 0.5
            observed_gp.append((row["config"], gp_score))

        record["done"] += 1
        publish()

    # Select finalists: top 2 eligible screened candidates + eligible baseline if not already in top 2
    eligible = [r for r in rows if (r.get("screen") or {}).get("eligible")]
    eligible_sorted = sorted(eligible, key=lambda r: r["screen"]["score"], reverse=True)
    finalists = eligible_sorted[:2]
    if rows and rows[0] in eligible and rows[0] not in finalists:
        finalists.append(rows[0])

    record["finalists"] = [r["id"] for r in finalists]
    if not finalists:
        record["current"] = None
        record["result"] = None
        record["status"] = "no_match"
        publish()
        return

    # Stage 2: Interleaved ABBA counterbalanced validation across finalists
    record["stage"] = "validation"
    record["total"] = record["done"] + len(finalists) * req.repeats
    publish()

    active = list(finalists)
    val_samples: dict[str, list[dict]] = {r["id"]: [] for r in finalists}

    for rep in range(1, req.repeats + 1):
        order = active if rep % 2 == 1 else list(reversed(active))
        still_alive: set[str] = set()
        for row in order:
            if cancel.is_set():
                raise CancelledError
            record["current"] = row["id"]
            record["repeat"] = rep
            publish()
            trial_cfg = (row["config"] | workload) if workload else row["config"]
            res = measure(folder, bench, trial_cfg, f"{row['id']}-v{rep}", cancel, flags)
            sample_rec = dict(res, stage="validation")
            row["samples"].append(sample_rec)
            if res.get("status") == "cancelled":
                publish()
                raise CancelledError
            _verify_models_unchanged(record)

            val_samples[row["id"]].append(sample_rec)
            record["done"] += 1
            if res.get("status") != "completed":
                row["validation"] = evaluate(val_samples[row["id"]], req)
                record["total"] -= (req.repeats - rep)
            else:
                still_alive.add(row["id"])
            publish()
        active = [r for r in finalists if r["id"] in still_alive]
        if not active:
            break

    for row in finalists:
        if row.get("validation") is None:
            row["validation"] = evaluate(val_samples[row["id"]], req)

    decision = decide(rows)
    record["result"] = decision
    record["current"] = None
    record["status"] = "completed" if decision else "no_match"
    publish()


def export_tuning_csv(record: dict) -> str:
    """Serialize all candidates & validation/screen metrics to CSV."""
    import io

    fields = [
        "id", "model", "quant", "threads", "gpu_layers", "batch", "kv_cache",
        "screen_decode", "screen_prefill", "screen_score", "screen_eligible",
        "val_decode", "val_prefill", "val_peak_mib", "val_score", "val_low", "val_high",
        "val_eligible", "reason",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    models = record.get("models") or {}
    for row in record.get("candidates") or []:
        cfg = row["config"]
        sc = row.get("screen") or {}
        va = row.get("validation") or {}
        writer.writerow({
            "id": row["id"],
            "model": Path(cfg["model"]).name,
            "quant": (models.get(cfg["model"]) or {}).get("quant_type") or "",
            "threads": cfg["threads"],
            "gpu_layers": cfg["gpu_layers"],
            "batch": cfg["batch"],
            "kv_cache": cfg["kv_cache"],
            "screen_decode": sc.get("decode"),
            "screen_prefill": sc.get("prefill"),
            "screen_score": sc.get("score"),
            "screen_eligible": sc.get("eligible"),
            "val_decode": va.get("decode"),
            "val_prefill": va.get("prefill"),
            "val_peak_mib": va.get("peak_mib"),
            "val_score": va.get("score"),
            "val_low": va.get("low"),
            "val_high": va.get("high"),
            "val_eligible": va.get("eligible"),
            "reason": va.get("reason") or sc.get("reason") or "",
        })
    return buf.getvalue()


def build_replay_suite(record: dict) -> dict:
    """Build a declarative suite.json spec to replay this tuning study verbatim."""
    s = record.get("settings") or {}
    return {
        "name": f"Replay-{record['id']}",
        "profile": {"mode": "quick"},
        "tune": dict(s),
    }


def recommended_flags(record: dict) -> dict | None:
    """Return copyable llama-cli / llama-server and llama-bench flags for the winning candidate."""
    res = record.get("result") or {}
    winner_id = res.get("winner")
    if not winner_id:
        return None
    cand = next((c for c in (record.get("candidates") or []) if c["id"] == winner_id), None)
    if not cand:
        return None
    cfg = cand["config"]
    settings = record.get("settings") or {}
    prompt = settings.get("prompt", PREFILL)
    generation = settings.get("generation", DECODE)
    depth = settings.get("depth", 0)
    ubatch = settings.get("ubatch")
    server_flags = [
        f"-t {cfg['threads']}",
        f"-ngl {cfg['gpu_layers']}",
        f"-b {cfg['batch']}",
        *([f"-ub {ubatch}"] if ubatch is not None else []),
        f"-ctk {cfg['kv_cache']}",
        f"-ctv {cfg['kv_cache']}",
    ]
    if cfg["kv_cache"] != "f16":
        server_flags.append("-fa on")
    bench_flags = (
        f"$bench -m $model -t {cfg['threads']} -ngl {cfg['gpu_layers']} -b {cfg['batch']} "
        + (f"-ub {ubatch} " if ubatch is not None else "")
        + f"-ctk {cfg['kv_cache']} -ctv {cfg['kv_cache']}"
        + (" -fa on" if cfg["kv_cache"] != "f16" else "")
        + (" -dev none" if cfg["gpu_layers"] == 0 else "")
        + (f" -d {depth}" if depth else "")
        + f" -p {prompt} -n {generation} -r 3 -o json"
    )
    return {
        "winner": winner_id,
        "llama_server_flags": " ".join(server_flags),
        "llama_bench_cmd": bench_flags,
    }


# ---------------------------------------------------------------------------
# Persistent Scheduler & Disk History Store (results/tuning/T-*/)
# ---------------------------------------------------------------------------

def _valid_record(data: object) -> bool:
    if not isinstance(data, dict) or data.get("schema") != 1:
        return False
    required = ("id", "status", "started", "done", "total", "settings", "candidates")
    if any(k not in data for k in required):
        return False
    if data["status"] not in _VALID_STATUSES:
        return False
    if not isinstance(data["candidates"], list) or not isinstance(data["settings"], dict):
        return False
    return True


def _brief(record: dict) -> dict:
    return {
        "id": record["id"],
        "status": record["status"],
        "started": record["started"],
        "done": record["done"],
        "total": record["total"],
        "strategy": (record.get("settings") or {}).get("strategy", "screen"),
        "result": record.get("result"),
    }


class Optimizer:
    """Single-flight tuning scheduler backed by results/tuning/T-*/search.json."""

    def __init__(self, output: Path, bench: Path):
        self.output = output.resolve()
        self.root = self.output / "tuning"
        self.bench = bench.resolve()
        self._lock = Lock()
        self._active_id: str | None = None
        self._active_record: dict | None = None
        self._cancel_event: Event | None = None
        self._thread: threading.Thread | None = None
        self._closed = False
        self._recover_on_startup()

    def _recover_on_startup(self) -> None:
        if not self.root.is_dir():
            return
        for path in self.root.glob("*/search.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if _valid_record(data) and data["status"] in ("running", "cancelling"):
                    data["status"] = "interrupted"
                    data["result"] = None
                    data["current"] = None
                    data["ended"] = data.get("ended") or now()
                    _atomic_write_json(path, data)
            except (OSError, ValueError, KeyError):
                continue

    @property
    def active(self) -> str | None:
        with self._lock:
            return self._active_id

    def busy(self) -> bool:
        with self._lock:
            return self._active_id is not None

    def _read_disk(self, key: str) -> dict | None:
        if not key or "/" in key or "\\" in key or ".." in key:
            return None
        path = (self.root / key / "search.json").resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if _valid_record(data) else None
        except (OSError, ValueError):
            return None

    def list(self) -> list[dict]:
        items: dict[str, dict] = {}
        if self.root.is_dir():
            for path in self.root.glob("*/search.json"):
                rec = self._read_disk(path.parent.name)
                if rec:
                    items[rec["id"]] = _brief(rec)
        with self._lock:
            if self._active_record:
                items[self._active_record["id"]] = _brief(self._active_record)
        return sorted(items.values(), key=lambda x: (x["started"], x["id"]), reverse=True)

    def get(self, key: str) -> dict | None:
        with self._lock:
            if self._active_record and self._active_record["id"] == key:
                snap = deepcopy(self._active_record)
                if snap["status"] not in ("running", "cancelling"):
                    snap["status"] = "cancelling" if (self._cancel_event and self._cancel_event.is_set()) else "running"
                return snap
        return self._read_disk(key)

    def start(self, req: Search, caps: dict, models: dict[str, dict]) -> str:
        total_space, configs = plan(req, models, caps)
        with self._lock:
            if self._closed:
                raise RuntimeError("自动调优调度器已关闭")
            if self._active_id is not None:
                raise RuntimeError("已有自动调优任务正在运行")

            key = datetime.now().strftime("T-%Y%m%d-%H%M%S-%f")
            folder = self.root / key
            (folder / "raw").mkdir(parents=True, exist_ok=True)

            candidates = [
                {
                    "id": f"C{idx:02d}",
                    "config": cfg,
                    "samples": [],
                    "screen": None,
                    "validation": None,
                }
                for idx, cfg in enumerate(configs, 1)
            ]
            record: dict = {
                "id": key,
                "schema": 1,
                "status": "running",
                "stage": "screen",
                "started": now(),
                "ended": None,
                "space": total_space,
                "done": 0,
                "total": len(candidates),
                "current": None,
                "repeat": 0,
                "finalists": [],
                "result": None,
                "error": None,
                "environment": environment(),
                "settings": req.model_dump(),
                "models": models,
                "candidates": candidates,
            }
            _atomic_write_json(folder / "search.json", record)
            cancel_event = Event()
            self._active_id = key
            self._active_record = record
            self._cancel_event = cancel_event
            flags = dict(caps.get("supported_flags") or {})
            thread = threading.Thread(
                target=self._run,
                args=(record, req, folder, flags, cancel_event),
                name=f"InferLab-Tune-{key}",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            return key

    def _run(self, record: dict, req: Search, folder: Path, flags: dict, cancel_event: Event) -> None:
        # Hold terminal status off the live snapshot until artifacts are flushed
        # and active slot is released atomically under self._lock.
        def publish() -> None:
            with self._lock:
                snap = deepcopy(record)
                if snap["status"] not in ("running", "cancelling"):
                    snap["status"] = "cancelling" if cancel_event.is_set() else "running"
            _atomic_write_json(folder / "search.json", snap)

        try:
            search(record, req, folder, self.bench, flags, cancel_event, publish)
            final_status = record["status"]
        except (CancelledError, KeyboardInterrupt):
            final_status = "cancelled"
            record["result"] = None
            record["current"] = None
        except Exception as exc:
            final_status = "failed"
            record["error"] = str(exc)
            record["result"] = None
            record["current"] = None
        finally:
            record["ended"] = now()
            record["status"] = final_status
            final_snap = deepcopy(record)
            _atomic_write_json(folder / "search.json", final_snap)
            try:
                (folder / "trials.csv").write_text(export_tuning_csv(final_snap), encoding="utf-8")
                _atomic_write_json(folder / "replay_suite.json", build_replay_suite(final_snap))
            except OSError:
                pass
            with self._lock:
                if self._active_id == record["id"]:
                    self._active_id = None
                    self._active_record = None
                    self._cancel_event = None

    def cancel(self, key: str) -> bool:
        with self._lock:
            if self._active_id != key or not self._cancel_event:
                return False
            self._cancel_event.set()
            if self._active_record:
                self._active_record["status"] = "cancelling"
            return True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._cancel_event:
                self._cancel_event.set()
            thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=15)
