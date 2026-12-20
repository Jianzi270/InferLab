"""A rebuildable, local SQLite index of E001 experiment directories."""

import csv
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from threading import Lock

from .bench import CpuWorkload
from .runtime import psutil


def _phase(value):
    if value not in ("prefill", "decode"):
        raise ValueError("Unknown benchmark phase")
    return value


def _optional_number(value):
    return None if value == "" else float(value)


def _bool(value):
    return {"True": True, "False": False}[value]


_SUMMARY = dict(
    threads=int, phase=_phase, count=int, complete=_bool,
    median_tokens_per_s=float, min_tokens_per_s=float, max_tokens_per_s=float,
    speedup_vs_1=_optional_number,
)
_SAMPLES = dict(
    threads=int, sample=int, phase=_phase, tokens_per_s=float, run=str,
    process_peak_mib=_optional_number,
)


def _table(path, columns):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        if not reader.fieldnames or set(reader.fieldnames) != columns.keys():
            raise ValueError("Unexpected CSV columns")
        result = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Incomplete CSV row")
            result.append({key: convert(row[key]) for key, convert in columns.items()})
        return result


def _signature(paths):
    stamps = []
    for path in paths:
        try:
            stat = path.stat()
            stamps.append((stat.st_mtime_ns, stat.st_size))
        except FileNotFoundError:
            stamps.append(None)
    return json.dumps(stamps)


def _owner_alive(pid, started):
    if type(pid) is not int or pid <= 0:
        return False
    if psutil is None:
        return True  # No reliable PID check available on this installation.
    try:
        # An OS may recycle the original process ID after a crash.
        return psutil.Process(pid).create_time() <= started + 1
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


def _read(paths):
    manifest, summary, samples = paths
    data = json.loads(manifest.read_bytes())
    if not isinstance(data, dict) or data.get("experiment") != "E001" or data.get("schema") != 1:
        raise ValueError("Unknown experiment")
    started = datetime.fromisoformat(data["started"]).timestamp()
    status = data["status"]
    error = data.get("error")
    if status not in ("running", "cancelled", "failed", "completed"):
        raise ValueError("Unknown status")
    if status == "running" and not _owner_alive(data.get("owner_pid"), started):
        status, error = "failed", "运行进程已退出，实验未完成。"
    threads, repeats = data["threads"], data["repeats"]
    if (not isinstance(threads, list) or not threads or type(repeats) is not int
            or repeats < 1 or not all(type(t) is int and t > 0 for t in threads)):
        raise ValueError("Invalid test configuration")
    runs, environment, backend = data["runs"], data.get("environment", {}), data.get("backend", {})
    if (not isinstance(runs, list) or not all(isinstance(r, dict) for r in runs)
            or not isinstance(environment, dict) or not isinstance(backend, dict)):
        raise ValueError("Invalid run metadata")

    # The CLI publishes experiment.json before the two CSV files. Never
    # advertise a successful experiment with missing metrics during that gap.
    totals, readings = [], []
    if summary.is_file() and samples.is_file():
        totals = _table(summary, _SUMMARY)
        readings = _table(samples, _SAMPLES)
    if status == "completed":
        expected = {(t, phase) for t in threads for phase in ("prefill", "decode")}
        keys = {(row["threads"], row["phase"]) for row in totals}
        if (keys != expected or len(totals) != len(keys) or len(readings) != len(totals) * repeats
                or not all(row["complete"] and row["count"] == repeats for row in totals)):
            raise ValueError("Experiment tables are incomplete")
    peak = max((r["process_peak_mib"] for r in readings if r["process_peak_mib"] is not None),
               default=None)
    overview = dict(
        id=manifest.parent.name, status=status, started=data["started"], ended=data.get("ended"),
        model=str(Path(data["model"]["path"]).absolute()), model_bytes=int(data["model"]["bytes"]),
        threads=threads, repeats=repeats, error=error, backend=backend, peak_mib=peak, summary=totals,
        workload=asdict(CpuWorkload(**data.get("workload", {}))),
    )
    details = dict(samples=readings, environment=environment, runs=runs)
    return started, overview, details


class History:
    """Keep the last valid snapshot if an update is incomplete or unreadable."""

    def __init__(self, output: Path):
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.database = self.output / "history.sqlite"
        self._refresh_lock = Lock()
        with closing(sqlite3.connect(self.database)) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY, started REAL NOT NULL, signature TEXT,
                    overview TEXT NOT NULL, details TEXT NOT NULL
                )
            """)
        self.refresh()

    def refresh(self) -> None:
        # One connection per call allows FastAPI worker threads to share History.
        with self._refresh_lock, closing(sqlite3.connect(self.database)) as db:
            cached = dict(db.execute("SELECT id, signature FROM experiments"))
            updates = []
            for file in self.output.glob("*/experiment.json"):
                folder = file.parent
                paths = file, folder / "summary.csv", folder / "samples.csv"
                try:
                    signature = _signature(paths)
                    if cached.get(folder.name) == signature:
                        continue
                    started, overview, details = _read(paths)
                    if signature != _signature(paths):
                        continue
                    # A dead process can no longer change the manifest. Recheck
                    # every active owner even when all file timestamps match.
                    if overview["status"] == "running":
                        signature = None
                    updates.append((folder.name, started, signature,
                                    json.dumps(overview, allow_nan=False),
                                    json.dumps(details, allow_nan=False)))
                except (OSError, KeyError, ValueError, TypeError, csv.Error, OverflowError):
                    continue
            if updates:
                with db:
                    db.executemany("""
                        INSERT OR REPLACE INTO experiments (id, started, signature, overview, details)
                        VALUES (?, ?, ?, ?, ?)
                    """, updates)

    def list(self) -> list[dict]:
        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute("SELECT overview FROM experiments ORDER BY started DESC, id DESC")
            return [json.loads(row[0]) for row in rows]

    def get(self, id: str) -> dict | None:
        with closing(sqlite3.connect(self.database)) as db:
            row = db.execute("SELECT overview, details FROM experiments WHERE id = ?", (id,)).fetchone()
            return json.loads(row[0]) | json.loads(row[1]) if row else None
