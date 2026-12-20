"""Serialize all local benchmark workloads so that measured jobs do not overlap."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4

from .bench import CpuWorkload
from .e001 import experiment


class Queue:
    def __init__(self, bench: Path, output: Path):
        self.bench = bench.resolve()
        self.output = output.resolve()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="benchmark")
        self._lock = Lock()
        self._closed = False
        self._jobs: dict[str, tuple[dict, Event]] = {}

    def submit(self, model: Path, threads: list[int], repeats: int, **options) -> str:
        if (not threads or any(type(n) is not int or n < 1 for n in threads)
                or len(set(threads)) != len(threads) or type(repeats) is not int or repeats < 1):
            raise ValueError("线程数必须为不重复的正整数，重复次数必须为正整数")
        return self._enqueue("E001", str(model.resolve()), threads, repeats, len(threads) * repeats,
                             CpuWorkload(**options))

    def submit_plan(self, req):
        from .benchmark_center import CODES, count
        total = count(req)
        return self._enqueue(CODES[req.kind], req.model, [req.threads],
                             total if req.kind == "standard" else 1, total, req)

    def _enqueue(self, code, model, threads, repeats, total, req=None):
        job_id = uuid4().hex
        job = dict(id=job_id, status="queued", code=code, model=model, threads=list(threads),
                   repeats=repeats, done=0, total=total, folder=None, error=None, current_threads=None)
        if isinstance(req, CpuWorkload):
            job["workload"] = asdict(req)
        event = Event()
        with self._lock:
            if self._closed:
                raise RuntimeError("实验队列已关闭")
            self._jobs[job_id] = (job, event)
            self._worker.submit(self._run, job, event, req)
        return job_id

    def list(self) -> list[dict]:
        with self._lock:
            return [deepcopy(job) for job, _ in self._jobs.values()]

    def _run(self, job: dict, event: Event, req=None):
        with self._lock:
            if event.is_set():
                return
            job["status"] = "running"

        def update(**fields):
            with self._lock:
                job.update(**fields)

        def progress(folder, current_threads, done):
            update(folder=folder, current_threads=current_threads, done=done)

        error = None
        try:
            if isinstance(req, CpuWorkload):
                experiment(self.bench, Path(job["model"]), job["threads"], job["repeats"],
                           self.output, cancel=event, progress=progress, workload=req)
            else:
                from .benchmark_center import execute_plan
                execute_plan(req, self.bench, self.output, event, update)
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
