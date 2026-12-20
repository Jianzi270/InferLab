"""Environment snapshot and interruptible execution with raw output capture."""

import os
import platform
import re
import subprocess
import time
from concurrent.futures import CancelledError
from datetime import datetime
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

INTERVAL_MS = 100
_NUMERIC_ID = re.compile(r"^(?:\d+|0[xX][0-9a-fA-F]+)$")


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _is_windows() -> bool:
    """True on Windows; both checks agree on real systems and keep Linux mocks working."""
    return os.name == "nt" and platform.system() == "Windows"


def _parse_cpuinfo(text: str) -> str | None:
    """Extract a human CPU model from /proc/cpuinfo.

    x86 kernels report ``model name`` (plus a numeric ``model`` ID); ARM kernels
    report ``Model`` (board) and/or ``Hardware`` (SoC), which describe the machine
    better than a generic "ARMv7 Processor ..." model name.
    """
    fields: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key = key.strip().lower()
        value = value.strip()
        if key and value and key not in fields:
            fields[key] = value

    model = fields.get("model")
    if model and _NUMERIC_ID.match(model):
        model = None  # x86 "model : 158" is a numeric family ID, not a name
    return model or fields.get("hardware") or fields.get("model name") or None


def _linux_cpu_name(path: str = "/proc/cpuinfo") -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            return _parse_cpuinfo(stream.read())
    except OSError:
        return None


def cpu_name():
    if _is_windows():
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    else:
        name = _linux_cpu_name()
        if name:
            return name
    return platform.processor() or None


def power_plan():
    if os.name == "nt":
        try:
            result = subprocess.check_output(
                ["powercfg", "/getactivescheme"], stderr=subprocess.DEVNULL, timeout=5
            )
            try:
                return result.decode("utf-8").strip()
            except UnicodeDecodeError:
                return result.decode("oem", errors="replace").strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def environment() -> dict:
    mem = psutil.virtual_memory() if psutil else None
    battery = psutil.sensors_battery() if psutil and hasattr(psutil, "sensors_battery") else None
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu_name(),
        "logical_threads": os.cpu_count(),
        "physical_cores": psutil.cpu_count(logical=False) if psutil else None,
        "memory_bytes": mem.total if mem else None,
        "available_bytes": mem.available if mem else None,
        "ac_power": battery.power_plugged if battery else None,
        "power_plan": power_plan(),
        "rss_interval_ms": INTERVAL_MS if psutil else None,
        "rss_method": "psutil.Process.memory_info().rss" if psutil else "未安装 psutil",
    }


def monitor(proc, record, cancel=None, *, timeout=None, sample_process=None):
    probe = record["id"] == "help"
    if probe and timeout is None:
        timeout = 20
    deadline = time.monotonic() + timeout if timeout is not None else None
    sample = psutil is not None and not probe
    target = None
    while proc.poll() is None:
        if cancel is not None and cancel.is_set():
            raise CancelledError
        if deadline is not None and time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(proc.args, timeout)
        if sample_process is not None:
            sample_process(proc.pid)
        if sample:
            try:
                target = target or psutil.Process(proc.pid)
                rss = target.memory_info().rss
                record["peak_rss_bytes"] = max(record["peak_rss_bytes"] or 0, rss)
            except psutil.Error as exc:
                record["rss_note"] = str(exc)
                sample = False
        wait = INTERVAL_MS / 1000
        if deadline is not None:
            wait = min(wait, max(0, deadline - time.monotonic()))
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            continue
    if not probe and psutil and record["peak_rss_bytes"] is None:
        record.setdefault("rss_note", "进程在首次采样前退出")


def execute(folder: Path, record: dict, cancel=None, *, timeout=None, sample_process=None, env=None) -> None:
    """Stream directly to disk so cancellation and nonzero exits retain logs."""
    name = record["id"]
    record.update(started=now(), exit_code=None, peak_rss_bytes=None,
                  stdout=f"raw/{name}.stdout", stderr=f"raw/{name}.stderr")
    proc = None
    try:
        with (folder / record["stdout"]).open("wb") as out, (folder / record["stderr"]).open("wb") as err:
            if cancel is not None and cancel.is_set():
                raise CancelledError
            proc = subprocess.Popen(record["argv"], stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                    **({"env": env} if env is not None else {}))
            try:
                if timeout is not None or sample_process is not None:
                    monitor(proc, record, cancel, timeout=timeout, sample_process=sample_process)
                elif cancel is not None:
                    monitor(proc, record, cancel)
                else:
                    monitor(proc, record)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
        if proc.returncode:
            lines = (folder / record["stderr"]).read_text(encoding="utf-8", errors="replace").splitlines()
            message = next((s for s in lines if "error" in s.lower()), lines[-1] if lines else "")
            raise ValueError(f"llama-bench 退出码 {proc.returncode}，详见 {record['stderr']}\n{message}")
    finally:
        record.update(ended=now(), exit_code=proc.returncode if proc else None)
