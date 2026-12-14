"""A single worker keeps local E001 runs from benchmarking against each other."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4

from .e001 import experiment


class Queue:
    def __init__(self, bench: Path, output: Path):
        self.bench = bench.resolve()
        self.output = output.resolve()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="E001")
        self._lock = Lock()
        self._closed = False
        self._jobs: dict[str, tuple[dict, Event]] = {}

    def submit(self, model: Path, threads: list[int], repeats: int) -> str:
        if (not threads or any(type(n) is not int or n < 1 for n in threads)
                or len(set(threads)) != len(threads) or type(repeats) is not int or repeats < 1):
            raise ValueError("线程数必须为不重复的正整数，重复次数必须为正整数")
        job_id = uuid4().hex
        job = dict(id=job_id, status="queued", model=str(model.resolve()), threads=list(threads),
                   repeats=repeats, done=0, total=len(threads) * repeats, folder=None,
                   error=None, current_threads=None)
        event = Event()
        with self._lock:
            if self._closed:
                raise RuntimeError("实验队列已关闭")
            self._jobs[job_id] = (job, event)
            self._worker.submit(self._run, job, event)
        return job_id

    def list(self) -> list[dict]:
        with self._lock:
            return [deepcopy(job) for job, _ in self._jobs.values()]

    def _run(self, job: dict, event: Event):
        with self._lock:
            if event.is_set():
                return
            job["status"] = "running"

        def progress(folder, current_threads, done):
            with self._lock:
                job.update(folder=folder, current_threads=current_threads, done=done)

        error = None
        try:
            experiment(self.bench, Path(job["model"]), job["threads"], job["repeats"],
                       self.output, cancel=event, progress=progress)
            status = "completed"
        except (CancelledError, KeyboardInterrupt):
            status = "cancelled"
        except Exception as exc:
            status = "failed"
            error = str(exc)
        with self._lock:
            job.update(status=status, current_threads=None, error=error)

    @staticmethod
    def _cancel(job: dict, event: Event) -> bool:
        if job["status"] not in ("queued", "running"):
            return False
        event.set()
        job["status"] = "cancelled" if job["status"] == "queued" else "cancelling"
        return True

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs and self._cancel(*self._jobs[job_id])

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for job, event in self._jobs.values():
                self._cancel(job, event)
        # The worker needs the lock to finalize the manifest and publish status.
        self._worker.shutdown(wait=True, cancel_futures=True)
