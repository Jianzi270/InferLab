"""Benchmarks that share E001's worker and the existing GR-* result format."""

from concurrent.futures import CancelledError
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import re

from . import gpu_monitor
from .gpu_experiment import experiment
from .profiler import _atomic_write_json
from .runtime import now

CODES = {"standard": "E002", "hybrid": "E003", "single": "E004",
         "context": "E005", "load": "E006", "multi": "E007"}


def count(req):
    if req.kind == "standard":
        return req.repeats
    return len(req.uuids) if req.kind == "multi" else len(req.levels)


def execute_plan(req, bench, output, cancel, update):
    """Publish only finished GPU experiments to the profiler and leaderboard."""
    key = "GR-" + datetime.now().strftime("%Y%m%d%H%M%S%f")
    folder = output / "gpu" / key
    rows = []
    record = dict(id=key, code=CODES[req.kind], started=now(), kind=req.kind, model=req.model,
                  config=req.model_dump(), threads=req.threads, uuid=req.uuids[0] if req.uuids else "",
                  device_name="GPU" if req.uuids else "CPU", devices=[], backend="", rows=rows)
    update(folder=key, progress="核对模型与设备")

    def finished(row):
        rows.append(row)
        update(done=len(rows))

    try:
        if cancel.is_set():
            raise CancelledError
        record["model_bytes"] = Path(req.model).stat().st_size
        devices = gpu_monitor.devices() if req.uuids else []
        if req.uuids:
            record["device_name"] = next((d["name"] for d in devices if d["uuid"] == req.uuids[0]), "GPU")
        result = experiment(req, bench, folder, devices, cancel, lambda text: update(progress=text), on_row=finished)
        if cancel.is_set():
            raise CancelledError
        record.update(result, status="completed")
    except (CancelledError, KeyboardInterrupt):
        record.update(status="cancelled")
        raise
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        record["ended"] = now()
        if req.kind == "standard" and record["status"] != "completed":
            record.update(samples=rows, rows=[])
        # A partial attempt or a context test is not an input to the GPU Roofline model.
        publish = record["status"] == "completed" and req.kind != "context"
        _atomic_write_json(folder / ("record.json" if publish else "attempt.json"), record)
    failures = sum(bool(row.get("error")) for row in result["rows"])
    update(partial=bool(failures), progress=f"有 {failures} 档未通过验证" if failures else "测量完成")


def _read(path):
    record = json.loads(path.read_bytes())
    if record["id"] != path.parent.name or record["kind"] not in CODES:
        raise ValueError("实验编号或类型不符")
    record.setdefault("status", "completed")
    if record.get("code") in (None, "多卡"):
        record["code"] = CODES[record["kind"]]
    return record


def detail(output, key):
    if not re.fullmatch(r"GR-[0-9]{1,26}", key):
        return None
    for name in ("record.json", "attempt.json"):
        try:
            return _read(output / "gpu" / key / name)
        except (OSError, ValueError, TypeError, KeyError):
            continue


@lru_cache(maxsize=1024)
def _summary(path, stamp, size):
    record = _read(path)
    rows = record["rows"]
    valid = [r for r in rows if r.get("decode") and not r.get("error")]
    best = max(valid, key=lambda r: r["decode"], default={}) if record["status"] == "completed" else {}
    return dict(id=record["id"], code=record["code"], status=record["status"],
                started=record["started"], ended=record.get("ended"), model=record["model"],
                model_bytes=record.get("model_bytes", 0), device=record["device_name"],
                threads=record["threads"], prefill=best.get("prefill"), decode=best.get("decode"),
                peak_mib=max((r["peak_mib"] for r in valid if r.get("peak_mib") is not None), default=None),
                error=record.get("error"), partial=bool(valid and len(valid) != len(rows)))


def history(output):
    results = []
    for name in ("record.json", "attempt.json"):
        for path in (output / "gpu").glob("GR-*/" + name):
            try:
                stat = path.stat()
                results.append(_summary(path, stat.st_mtime_ns, stat.st_size))
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                continue
    return sorted(results, key=lambda r: r["started"], reverse=True)
