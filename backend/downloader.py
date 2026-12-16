"""Resumable, mirror-aware GGUF downloader with size, SHA-256 and header verification."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

from .bench import gguf_header
from .recommend import mirror_urls
from .runtime import now

_CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming buffer
_USER_AGENT = "InferLab/1.0 (+https://github.com/inferlab)"
_MIN_FREE_MARGIN_BYTES = 256 * 2**20
_CONTENT_RANGE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", re.I)

_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.Lock] = {}


class _Redirect308Handler(HTTPRedirectHandler):
    """Python 3.10's urllib does not follow 308 (Permanent Redirect); mirrors use it."""

    def http_error_308(self, req, fp, code, msg, headers):  # noqa: N802 - urllib hook name
        return self.http_error_302(req, fp, code, msg, headers)


def _open_url(req, timeout: float = 30.0):
    return build_opener(_Redirect308Handler()).open(req, timeout=timeout)


def _thread_lock(key: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.Lock())


def _acquire_download_slot(dest: Path):
    """Refuse two concurrent downloads of the same model (same process or another process)."""
    key = str(dest.resolve())
    tlock = _thread_lock(key)
    if not tlock.acquire(blocking=False):
        raise RuntimeError("同一模型正在被其他任务下载，请等待完成后再试")
    handle = None
    try:
        lock_path = dest.with_name(dest.name + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_path.open("a+b")
        handle.seek(0)
        handle.write(b"\0")
        handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("同一模型正在被其他任务下载，请等待完成后再试") from exc
        return tlock, handle
    except Exception:
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
        tlock.release()
        raise


def _release_download_slot(tlock: threading.Lock, handle) -> None:
    try:
        if handle is not None:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            finally:
                handle.close()
    finally:
        tlock.release()


def _safe_filename(name: str) -> str:
    clean = Path(name).name
    if not clean or clean != name or "/" in name or "\\" in name or not clean.lower().endswith(".gguf"):
        raise ValueError(f"非法模型文件名：{name}")
    return clean


def _check_disk_space(models_dir: Path, needed_bytes: int, existing_part_bytes: int = 0) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    remaining = max(0, needed_bytes - existing_part_bytes)
    if remaining <= 0:
        return
    try:
        free = shutil.disk_usage(models_dir).free
    except OSError:
        return
    if free < remaining + _MIN_FREE_MARGIN_BYTES:
        need_gib = (remaining + _MIN_FREE_MARGIN_BYTES) / 2**30
        free_gib = free / 2**30
        raise OSError(f"磁盘剩余空间不足：需约 {need_gib:.2f} GiB，当前可用 {free_gib:.2f} GiB")


def _sha256_file(path: Path, cancel: threading.Event | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            if cancel is not None and cancel.is_set():
                raise CancelledError("下载已取消")
            chunk = stream.read(4 * 1024**2)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _expected_size(preset: dict) -> int | None:
    value = preset.get("size_bytes")
    return int(value) if type(value) is int and value > 0 else None


def _verify_downloaded(path: Path, preset: dict, cancel: threading.Event | None = None) -> None:
    """Full verification for a finished .gguf: size, SHA-256 (when known) and GGUF header."""
    if not gguf_header(path):
        raise ValueError("文件缺少有效的 GGUF 文件头或权重张量")
    expected = _expected_size(preset)
    size = path.stat().st_size
    if expected is not None and size != expected:
        raise ValueError(f"文件大小 {size} 字节与预期 {expected} 字节不符")
    expected_sha = (preset.get("sha256") or "").strip().lower()
    if expected_sha:
        actual = _sha256_file(path, cancel)
        if actual != expected_sha:
            raise ValueError(f"SHA-256 校验失败（期望 {expected_sha[:16]}…，实际 {actual[:16]}…）")


def download_preset(
    preset: dict,
    models_dir: Path,
    *,
    mirror: str = "auto",
    force: bool = False,
    timeout: float = 30.0,
    cancel: threading.Event | None = None,
    on_progress: Callable[[dict], None] | None = None,
    opener=None,
) -> dict:
    """Download a model preset to models_dir/<filename> with Range resume, mirror fallback and verification."""
    filename = _safe_filename(preset["filename"])
    models_dir = models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / filename
    tlock, handle = _acquire_download_slot(dest)
    try:
        return _download_preset(
            preset, models_dir, dest=dest, filename=filename, mirror=mirror, force=force,
            timeout=timeout, cancel=cancel, on_progress=on_progress, opener=opener or _open_url,
        )
    finally:
        _release_download_slot(tlock, handle)


def _download_preset(
    preset: dict,
    models_dir: Path,
    *,
    dest: Path,
    filename: str,
    mirror: str,
    force: bool,
    timeout: float,
    cancel: threading.Event | None,
    on_progress: Callable[[dict], None] | None,
    opener,
) -> dict:
    part = models_dir / (filename + ".part")

    def emit(state: dict):
        if on_progress:
            on_progress(dict(state))

    # Reuse an existing valid local GGUF without re-downloading.
    if not force and dest.is_file():
        try:
            _verify_downloaded(dest, preset, cancel)
            size = dest.stat().st_size
            done_state = {
                "preset_id": preset["id"],
                "filename": filename,
                "path": str(dest),
                "status": "completed",
                "cached": True,
                "mirror": "local",
                "url": None,
                "bytes_done": size,
                "bytes_total": size,
                "pct": 100.0,
                "speed_mbps": 0.0,
                "eta_s": 0.0,
                "error": None,
            }
            emit(done_state)
            return done_state
        except CancelledError:
            raise
        except (ValueError, OSError):
            # Existing file is damaged or mismatched; remove it and download again.
            try:
                dest.unlink()
            except OSError:
                pass

    if force and part.exists():
        try:
            part.unlink()
        except OSError:
            pass

    approx_bytes = int((preset.get("size_mib") or 0) * 2**20)
    expected_bytes = _expected_size(preset)
    existing_bytes = part.stat().st_size if part.is_file() else 0
    if expected_bytes or approx_bytes > 0:
        _check_disk_space(models_dir, expected_bytes or approx_bytes, existing_bytes)

    candidates = mirror_urls(preset, mirror=mirror)
    if not candidates:
        raise ValueError(f"预设 {preset['id']} 未配置可用下载源")

    errors: list[str] = []
    for mirror_name, url in candidates:
        if cancel and cancel.is_set():
            raise CancelledError("下载已取消")
        try:
            return _download_one_url(
                preset=preset,
                preset_id=preset["id"],
                filename=filename,
                url=url,
                mirror_name=mirror_name,
                part=part,
                dest=dest,
                approx_bytes=approx_bytes,
                expected_bytes=expected_bytes,
                timeout=timeout,
                cancel=cancel,
                emit=emit,
                opener=opener,
            )
        except CancelledError:
            raise
        except Exception as exc:
            errors.append(f"{mirror_name}: {exc}")
            continue

    raise RuntimeError("所有镜像源均下载失败：" + "；".join(errors))


def _actual_mirror_name(default: str, url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    if "hf-mirror.com" in host:
        return "hf-mirror"
    if "huggingface.co" in host:
        return "huggingface"
    if "modelscope.cn" in host:
        return "modelscope"
    return default


def _download_one_url(
    *,
    preset: dict,
    preset_id: str,
    filename: str,
    url: str,
    mirror_name: str,
    part: Path,
    dest: Path,
    approx_bytes: int,
    expected_bytes: int | None,
    timeout: float,
    cancel: threading.Event | None,
    emit: Callable[[dict], None],
    opener,
) -> dict:
    resume_from = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": _USER_AGENT}
    if resume_from > 0:
        headers["Range"] = f"bytes={resume_from}-"

    req = Request(url, headers=headers, method="GET")
    try:
        resp = opener(req, timeout=timeout)
    except HTTPError as exc:
        if exc.code == 416 and resume_from > 0:
            # Local .part exceeds or mismatches remote size; restart clean.
            part.unlink(missing_ok=True)
            resume_from = 0
            req = Request(url, headers={"User-Agent": _USER_AGENT}, method="GET")
            resp = opener(req, timeout=timeout)
        else:
            raise RuntimeError(f"HTTP {exc.code} {exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError(f"连接失败 ({exc.reason})") from exc

    with resp:
        status_code = getattr(resp, "status", 200) or 200
        if status_code not in (200, 206):
            raise RuntimeError(f"意外的 HTTP 状态 {status_code}")
        final_url = resp.geturl() if hasattr(resp, "geturl") else url
        actual_mirror = _actual_mirror_name(mirror_name, final_url)
        content_range = resp.headers.get("Content-Range") or ""
        range_match = _CONTENT_RANGE.match(content_range.strip())
        total = None
        if status_code == 206 and resume_from > 0:
            if not range_match or int(range_match.group(1)) != resume_from:
                part.unlink(missing_ok=True)
                raise RuntimeError("远端返回的续传起始位置与本地 .part 不一致，已清除后重试")
            tail = range_match.group(3)
            if tail.isdigit():
                total = int(tail)
            if total is None:
                cl = resp.headers.get("Content-Length")
                if cl and cl.isdigit():
                    total = resume_from + int(cl)
            if total is not None and expected_bytes is not None and total != expected_bytes:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"远端文件大小 {total} 字节与预设 {expected_bytes} 字节不符")
            mode = "ab"
            done = resume_from
        else:
            mode = "wb"
            done = 0
            cl = resp.headers.get("Content-Length")
            total = int(cl) if (cl and cl.isdigit()) else None
            if total is not None and expected_bytes is not None and total != expected_bytes:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"远端文件大小 {total} 字节与预设 {expected_bytes} 字节不符")

        expected_total = total or expected_bytes or approx_bytes or None
        if expected_total:
            _check_disk_space(dest.parent, expected_total, done)

        started_t = time.monotonic()
        session_bytes = 0
        last_emit = 0.0

        def progress_dict(status: str = "downloading", error: str | None = None) -> dict:
            elapsed = max(0.001, time.monotonic() - started_t)
            speed_bps = session_bytes / elapsed
            speed_mbps = round(speed_bps / 2**20, 2)
            pct = round(min(100.0, done / expected_total * 100.0), 1) if expected_total else None
            eta = round(max(0.0, (expected_total - done) / speed_bps), 1) if (expected_total and speed_bps > 1) else None
            return {
                "preset_id": preset_id,
                "filename": filename,
                "path": str(dest) if status == "completed" else None,
                "status": status,
                "cached": False,
                "mirror": actual_mirror,
                "url": final_url,
                "bytes_done": done,
                "bytes_total": expected_total,
                "pct": pct,
                "speed_mbps": speed_mbps,
                "eta_s": eta,
                "error": error,
            }

        emit(progress_dict("downloading"))

        with part.open(mode) as out:
            while True:
                if cancel and cancel.is_set():
                    raise CancelledError("下载已取消")
                chunk = resp.read(_CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                session_bytes += len(chunk)
                now_t = time.monotonic()
                if now_t - last_emit >= 0.2:
                    last_emit = now_t
                    emit(progress_dict("downloading"))

    # A short stream with a declared length is a truncated transfer: keep .part for resume.
    if total is not None and done != total:
        raise RuntimeError(f"下载不完整（已收 {done} / 预期 {total} 字节）")

    # Size check against the preset when the server did not declare a length.
    if expected_bytes is not None and done != expected_bytes:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"文件大小不符（收到 {done} 字节，预设 {expected_bytes} 字节）")
    if expected_bytes is None and approx_bytes and abs(done - approx_bytes) > max(2 * 2**20, int(approx_bytes * 0.02)):
        part.unlink(missing_ok=True)
        raise RuntimeError(f"文件大小异常（收到 {done} 字节，预设约 {approx_bytes} 字节）")

    # Full SHA-256 (when the preset ships one) and GGUF header/tensor checks before promoting.
    try:
        _verify_downloaded(part, preset, cancel)
    except CancelledError:
        raise
    except (ValueError, OSError) as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"下载文件未通过完整性校验：{exc}") from exc

    os.replace(part, dest)
    final_size = dest.stat().st_size
    final_state = {
        "preset_id": preset_id,
        "filename": filename,
        "path": str(dest),
        "status": "completed",
        "cached": False,
        "mirror": actual_mirror,
        "url": final_url,
        "bytes_done": final_size,
        "bytes_total": final_size,
        "pct": 100.0,
        "speed_mbps": round(session_bytes / max(0.001, time.monotonic() - started_t) / 2**20, 2),
        "eta_s": 0.0,
        "error": None,
    }
    emit(final_state)
    return final_state


class DownloadManager:
    """Thread-safe background download manager for Web UI preset downloads."""

    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inferlab-dl")
        self._tasks: dict[str, dict] = {}
        self._cancels: dict[str, threading.Event] = {}

    def start(self, preset: dict, *, mirror: str = "auto", force: bool = False) -> dict:
        pid = preset["id"]
        with self._lock:
            existing = self._tasks.get(pid)
            if existing and existing.get("status") in ("queued", "downloading"):
                return dict(existing)
            cancel = threading.Event()
            self._cancels[pid] = cancel
            record = {
                "preset_id": pid,
                "name": preset.get("name"),
                "quant": preset.get("quant"),
                "filename": preset.get("filename"),
                "status": "queued",
                "started": now(),
                "ended": None,
                "mirror": mirror,
                "bytes_done": 0,
                "bytes_total": int((preset.get("size_mib") or 0) * 2**20) or None,
                "pct": 0.0,
                "speed_mbps": 0.0,
                "eta_s": None,
                "path": None,
                "cached": False,
                "error": None,
            }
            self._tasks[pid] = record
            try:
                self._pool.submit(self._run, preset, mirror, force, cancel)
            except RuntimeError:
                record.update(status="failed", error="下载队列已关闭", ended=now())
                raise
            return dict(record)

    def _run(self, preset: dict, mirror: str, force: bool, cancel: threading.Event):
        pid = preset["id"]

        def on_prog(info: dict):
            with self._lock:
                self._tasks[pid].update(info)

        try:
            download_preset(
                preset,
                self.models_dir,
                mirror=mirror,
                force=force,
                cancel=cancel,
                on_progress=on_prog,
            )
        except CancelledError:
            with self._lock:
                self._tasks[pid].update(status="cancelled", error="已取消下载")
        except Exception as exc:
            with self._lock:
                self._tasks[pid].update(status="failed", error=str(exc))
        finally:
            with self._lock:
                self._tasks[pid]["ended"] = now()

    def cancel(self, preset_id: str) -> bool:
        with self._lock:
            ev = self._cancels.get(preset_id)
            task = self._tasks.get(preset_id)
            if not ev or not task or task.get("status") not in ("queued", "downloading"):
                return False
            ev.set()
            return True

    def list(self) -> list[dict]:
        with self._lock:
            return [dict(v) for v in self._tasks.values()]

    def active_ids(self) -> list[str]:
        with self._lock:
            return [k for k, v in self._tasks.items() if v.get("status") in ("queued", "downloading")]

    def close(self):
        with self._lock:
            for ev in self._cancels.values():
                ev.set()
        self._pool.shutdown(wait=False)
