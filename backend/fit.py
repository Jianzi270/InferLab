"""Model fit previews and sequential, reproducible batches shared by the web app and CLI."""

import hashlib
import json
import os
import platform
import re
from concurrent.futures import CancelledError, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import median
from threading import Event, RLock
from typing import Literal

import psutil
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .bench import check_model
from .capabilities import inspect_bench_capabilities
from .fit_catalog import candidates, resources
from .fit_measure import measure_model
from .profiler import _atomic_write_json
from .runtime import now


class Workload(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    prompt: int = Field(default=512, ge=1, le=131072)
    generation: int = Field(default=128, ge=1, le=32768)
    device: str = Field(default="cpu", pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    threads: int = Field(default=min(8, os.cpu_count() or 1), ge=1, le=os.cpu_count() or 256)
    repeats: int = Field(default=3, ge=1, le=20)
    timeout: int = Field(default=180, ge=1, le=3600)
    min_decode: float | None = Field(default=None, gt=0)
    batch: int = Field(default=512, ge=1, le=8192)
    ubatch: int | None = Field(default=None, ge=1, le=8192)
    kv_cache: Literal["f16", "q8_0", "q4_0"] = "f16"

    @model_validator(mode="after")
    def check_ubatch(self):
        if self.ubatch is not None and self.ubatch > self.batch:
            raise ValueError("微批大小不能超过 Batch 大小")
        return self


class FitRequest(Workload):
    models: list[str] = Field(min_length=1, max_length=32)

    @field_validator("models")
    @classmethod
    def local_paths(cls, models):
        paths = []
        for value in models:
            name = value.strip().strip('"')
            if (not name or len(name) > 4096 or name.replace("\\", "/").startswith("//")
                    or any(c in name for c in "\0\r\n")):
                raise ValueError("请指定本机模型路径")
            try:
                paths.append(Path(name).resolve())
            except (OSError, RuntimeError) as exc:
                raise ValueError(str(exc)) from exc
        if len(set(paths)) != len(paths):
            raise ValueError("不能重复选择同一个文件")
        return [str(p) for p in paths]


def preview(paths, hw, caps, workload, catalog):
    info = resources(hw, caps)
    return dict(resources=info, candidates=candidates(paths, info, workload.model_dump(), catalog))


def _digest(model, cancel):
    digest = hashlib.sha256()
    with model.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            if cancel.is_set():
                raise CancelledError
            digest.update(chunk)
    return digest.hexdigest()


def _summarize(row, config):
    # Never score partial or cancelled runs.
    if row["status"] != "completed":
        return
    samples = row["samples"]
    if len(samples) != config["repeats"]:
        raise ValueError("测速样本不完整")
    for phase in ("prefill", "decode"):
        values = [item[phase] for item in samples]
        row[phase] = dict(min=min(values), median=median(values), max=max(values))
    row["done"] = len(samples)
    if config["min_decode"] is not None:
        row["meets_target"] = row["decode"]["median"] >= config["min_decode"]


def _row(item):
    return dict(**item, status="queued", stage="等待中", done=0, verified=False,
                actual_device=None, peak_mib=None, vram_peak_mib=None, vram_note="",
                backend=None, sha256=None, prefill=None, decode=None, meets_target=None)


def _run_one(folder, bench, config, row, flags, info, cancel, save):
    def progress(stage, done):
        row.update(stage=stage, done=done)
        save()

    row["status"] = "running"
    progress("检查模型", 0)
    model = Path(row["path"])
    if row["error"]:
        raise ValueError(row["error"])
    check_model(model)
    row["stage"] = "检查后端"
    if not info["bench_path"]:
        raise ValueError("未找到 llama-bench，请配置 INFERLAB_BENCH")
    if config["device"] != "cpu" and config["device"] not in {d["id"] for d in info["devices"]}:
        raise ValueError(f"当前后端未列出设备 {config['device']}，请重新选择设备")
    if row["estimate"]["status"] == "tight":
        row.update(status="skipped", stage="资源预检", error=row["estimate"]["reason"])
        return
    progress("校验模型文件", 0)
    before = model.stat()
    row["sha256"] = _digest(model, cancel)
    folder.mkdir()
    row["directory"] = folder.name
    result = measure_model(folder, bench, model, config, flags, cancel, progress)
    row.update(result)
    if row["status"] == "completed":
        after = model.stat()
        if before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size:
            raise ValueError("测试期间文件发生变化，结果无效，请复测")
    _summarize(row, config)


def _finish_pending(record, status, error):
    for row in record["rows"]:
        if row["status"] in ("queued", "running"):
            row.update(status=status, error=error)


class FitRunner:
    """Single writer per batch. Atomic reports double as progress snapshots."""

    def __init__(self, root, output, bench):
        self.root = root
        self.folder = output / "fit"
        self.bench = bench
        self._lock = RLock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fit")
        self._cancel = Event()
        self.active = None

    def start(self, request: FitRequest, hw: dict):
        with self._lock:
            if self.active:
                raise RuntimeError("已有模型适配测试正在运行")
            key = datetime.now().strftime("F-%Y%m%d-%H%M%S-%f")
            folder = self.folder / key
            folder.mkdir(parents=True)
            config = request.model_dump()
            caps = inspect_bench_capabilities(self.bench, self.root, hw.get("gpus"))
            info = resources(hw, caps)
            machine = (platform.node(), hw.get("cpu"), hw.get("memory_bytes"), info["gpus"])
            record = dict(schema=1, id=key, started=now(), ended=None, status="running",
                          pid=os.getpid(), config=config, error=None, resources=info,
                          machine_id=hashlib.sha256(repr(machine).encode()).hexdigest()[:16],
                          os=hw.get("os"), power_plan=hw.get("power_plan"),
                          rows=[_row(item) for item in candidates(
                              [Path(p) for p in request.models], info, config, None)])
            _atomic_write_json(folder / "report.json", record)
            self.active = key
            self._cancel = Event()
            self._pool.submit(self._run, record, folder, hw, caps)
            return key

    def _run(self, record, folder, hw, caps):
        def save():
            # Windows can temporarily deny a reader access during replacement.
            with self._lock:
                _atomic_write_json(folder / "report.json", record)

        config = record["config"]
        try:
            for i, row in enumerate(record["rows"]):
                if self._cancel.is_set():
                    break
                try:
                    # Re-check free resources before loading the next file.
                    if i and config["device"] != "cpu":
                        caps = inspect_bench_capabilities(self.bench, self.root, hw.get("gpus"))
                    info = resources(hw, caps)
                    row.update(candidates([Path(row["path"])], info, config, None)[0])
                    row["available_mib"] = info["available_mib"]
                    row["devices"] = info["devices"]
                    _run_one(folder / f"model-{i + 1}", self.bench, config, row,
                             caps["supported_flags"], info, self._cancel, save)
                except CancelledError:
                    self._cancel.set()
                except Exception as exc:
                    row.update(status="failed", error=str(exc), verified=False)
                save()
            if self._cancel.is_set():
                record.update(status="cancelled", error="已取消")
                _finish_pending(record, "cancelled", "已取消")
            elif any(r["status"] == "completed" for r in record["rows"]):
                record["status"] = "completed"
            else:
                record.update(status="failed", error="没有模型完成测速，请查看各项原因")
        except Exception as exc:
            record.update(status="failed", error=str(exc))
            _finish_pending(record, "failed", str(exc))
        finally:
            record["ended"] = now()
            with self._lock:
                self.active = None
                save()

    def get(self, key):
        if not re.fullmatch(r"F-\d{8}-\d{6}-\d{6}", key):
            return None
        path = self.folder / key / "report.json"
        try:
            with self._lock:
                data = json.loads(path.read_text(encoding="utf-8"))
            if data["schema"] != 1 or data["id"] != key:
                return None
            if data["status"] == "running" and not psutil.pid_exists(data["pid"]):
                data.update(status="failed", error="进程已退出，测试中断")
                _finish_pending(data, "failed", data["error"])
            return data
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def list(self):
        fields = ("id", "status", "started", "config", "error")
        return [{k: record[k] for k in fields} for folder in sorted(self.folder.glob("F-*"), reverse=True)
                if (record := self.get(folder.name)) and all(k in record for k in fields)]

    def cancel(self, key):
        with self._lock:
            if key != self.active or not self.active:
                return False
            self._cancel.set()
            return True

    def close(self):
        self._cancel.set()
        self._pool.shutdown(wait=True)


def _fit_brief(row: dict) -> dict:
    prefill = row.get("prefill") or {}
    decode = row.get("decode") or {}
    return {
        "device": row.get("actual_device"),
        "prefill_tps": prefill.get("median"),
        "decode_tps": decode.get("median"),
        "prefill_range": [prefill.get("min"), prefill.get("max")] if prefill else None,
        "decode_range": [decode.get("min"), decode.get("max")] if decode else None,
        "peak_mib": row.get("peak_mib"),
        "vram_peak_mib": row.get("vram_peak_mib"),
        "verified": bool(row.get("verified")),
        "done": row.get("done"),
    }


def compare_fit_reports(base: dict, target: dict) -> dict:
    """Compare completed rows of two F-* reports, e.g. laptop vs server for the same model and workload."""
    def rows_by_key(report):
        index = {}
        for row in report.get("rows") or []:
            if row.get("status") != "completed":
                continue
            key = row.get("sha256") or f"{row.get('name')}|{row.get('quant')}"
            index[key] = row
        return index

    def workload(report):
        cfg = report.get("config") or {}
        return {
            "prompt": cfg.get("prompt"),
            "generation": cfg.get("generation"),
            "threads": cfg.get("threads"),
            "repeats": cfg.get("repeats"),
            "device": cfg.get("device"),
            "batch": cfg.get("batch", 512),
            "ubatch": cfg.get("ubatch"),
            "kv_cache": cfg.get("kv_cache", "f16"),
        }

    b_index, t_index = rows_by_key(base), rows_by_key(target)
    bw, tw = workload(base), workload(target)
    match = {k: bw.get(k) == tw.get(k) for k in ("prompt", "generation", "repeats", "batch", "ubatch", "kv_cache")}
    rows = []
    for key, b in b_index.items():
        t = t_index.get(key)
        b_brief = _fit_brief(b)
        t_brief = _fit_brief(t) if t else None
        entry = {
            "name": b.get("name"), "quant": b.get("quant"), "sha256": b.get("sha256"),
            "base": b_brief, "target": t_brief, "deltas_pct": None,
            "delta_peak_mib": None, "delta_vram_peak_mib": None,
        }
        if t_brief:
            deltas = {}
            for phase, field in (("prefill", "prefill_tps"), ("decode", "decode_tps")):
                bv, tv = b_brief[field], t_brief[field]
                deltas[phase] = round((tv - bv) / bv * 100.0, 2) if bv and tv is not None else None
            entry["deltas_pct"] = deltas
            for field in ("peak_mib", "vram_peak_mib"):
                bv, tv = b_brief[field], t_brief[field]
                entry["delta_" + field] = round(tv - bv, 1) if bv is not None and tv is not None else None
        rows.append(entry)
    return {
        "base_id": base.get("id"), "target_id": target.get("id"),
        "base_os": base.get("os"), "target_os": target.get("os"),
        "base_machine_id": base.get("machine_id"), "target_machine_id": target.get("machine_id"),
        "workload": {"base": bw, "target": tw, "match": match},
        "workload_match": all(match.values()),
        "rows": rows,
        "only_base": [{"name": b.get("name"), "quant": b.get("quant")}
                      for k, b in b_index.items() if k not in t_index],
        "only_target": [{"name": t.get("name"), "quant": t.get("quant")}
                        for k, t in t_index.items() if k not in b_index],
    }
