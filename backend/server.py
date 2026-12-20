"""Serve the desktop dashboard and local-only benchmark API."""

import argparse
import ipaddress
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import webbrowser
from urllib.parse import urlsplit
from urllib.request import urlopen
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .autopilot import AutopilotRequest, AutopilotRunner
from .bench import CpuWorkload, check_model
from . import benchmark_center
from .capabilities import ensure_probe_binary, inspect_bench_capabilities
from .downloader import DownloadManager
from .export import render_html
from .fit import FitRequest, FitRunner, Workload, preview
from .gguf import inspect_gguf
from . import gpu_monitor
from .gpu_experiment import ProbeRequest, RunRequest
from .gpu_export import render_gpu_html, render_gpu_markdown
from .gpu_profiler import GpuRunner, analyze as analyze_gpu
from .hardware import snapshot
from .history import History
from .jobs import Queue
from .memory_logs import read_memory_logs
from .leaderboard import (
    LeaderboardStore,
    extract_from_e001,
    extract_from_fit,
    extract_from_gpu_run,
    extract_from_tuning,
)
from .optimizer import (
    Optimizer,
    Search,
    build_replay_suite,
    export_tuning_csv,
    model_info,
    recommended_flags,
)
from .profiler import (
    ProfileRunner,
    ProfileStore,
    analyze_experiment,
    compare_experiments,
    compare_profiles,
)
from .profiler_export import (
    render_optimization_html,
    render_optimization_markdown,
    render_profiler_html,
    render_profiler_markdown,
)
from .recommend import load_presets, recommend_plan

ROOT = Path(__file__).resolve().parents[1]


class Model(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    model: str = Field(min_length=1, max_length=4096)


class Config(Model):
    threads: list[int] = Field(min_length=1, max_length=64)
    repeats: int = Field(ge=1, le=50)
    prompt: int = CpuWorkload.prompt
    generation: int = CpuWorkload.generation
    depth: int = CpuWorkload.depth
    batch: int = CpuWorkload.batch
    ubatch: int | None = None


class ProfileRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    mode: str = Field(default="full", pattern="^(full|quick)$")


class PublishRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    source_id: str = Field(min_length=3, max_length=64)
    source_type: str | None = Field(default=None, pattern="^(fit|e001|tuning|gpu)$")
    price_cny: float | None = Field(default=None, gt=0)
    push_remote: bool = False


class ImportBundleRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    entries: list[dict] = Field(min_length=1, max_length=500)


class DownloadRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    preset_id: str = Field(min_length=1, max_length=64)
    mirror: str = Field(default="auto", min_length=1, max_length=256)
    force: bool = False


def find_bench(root):
    override = os.environ.get("INFERLAB_BENCH")
    if override:
        return Path(override).resolve()
    name = "llama-bench.exe" if os.name == "nt" else "llama-bench"
    local = sorted((root / ".tools").glob(f"*/{name}"))
    if local:
        def _priority(exe: Path):
            folder_low = exe.parent.name.lower()
            siblings = {p.name.lower() for p in exe.parent.iterdir() if p.is_file()}
            is_cuda = "cuda" in folder_low or any("ggml-cuda" in s or "cublas" in s for s in siblings)
            is_rocm = "rocm" in folder_low or "hip" in folder_low or any("ggml-hip" in s for s in siblings)
            is_vulkan = "vulkan" in folder_low or any("ggml-vulkan" in s for s in siblings)
            rank = 3 if is_cuda else (2 if is_rocm else (1 if is_vulkan else 0))
            return (rank, exe.parent.name)
        return max(local, key=_priority)
    found = shutil.which(name)
    return Path(found) if found else Path(root / ".tools" / name)


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _allowed_hostnames(allow_remote: bool, allowed_hosts=None) -> set[str]:
    """Loopback is always allowed; remote mode adds explicit hostnames (env / --allowed-host).

    IP literals are accepted by the request check so LAN/cloud access by address works without
    configuration, while DNS names must be listed explicitly (blocks DNS-rebinding attacks).
    """
    names = {"127.0.0.1", "localhost", "::1"}
    if not allow_remote:
        return names
    raw = list(allowed_hosts or []) + os.environ.get("INFERLAB_ALLOWED_HOSTS", "").split(",")
    for item in raw:
        host = (item or "").strip().lower().strip("[]")
        if host:
            names.add(host)
    return names


def _request_host_name(host_header: str) -> str:
    return (urlsplit("//" + host_header).hostname or "").lower() if host_header else ""


def _origin_allowed(origin: str | None, allowed: set[str]) -> bool:
    if not origin:
        return True
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    return host in allowed or _is_ip_literal(host)


def local_model(raw):
    raw = raw.strip().strip('"')
    if raw.replace("\\", "/").startswith("//") or "\0" in raw:
        raise HTTPException(400, "请选择本机磁盘上的 GGUF 文件")
    try:
        path = Path(raw).resolve()
        if not path.is_file():
            raise ValueError("找不到模型，请检查本地路径")
        check_model(path)
        return path
    except (OSError, ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e)) from e


def choose_file():
    # Tk owns its UI thread and interpreter. Keep them out of the API workers.
    script = """
import tkinter as tk
from tkinter import filedialog
import sys
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)
path = filedialog.askopenfilename(parent=root, title='选择本地 GGUF 模型', filetypes=[('GGUF', '*.gguf')])
root.destroy()
sys.stdout.buffer.write(path.encode('utf-8'))
"""
    try:
        return subprocess.check_output([sys.executable, "-c", script], timeout=180).decode()
    except (OSError, subprocess.SubprocessError) as e:
        raise HTTPException(400, "无法打开选择窗口，请直接填写本地路径") from e


def create_app(root=ROOT, bench=None, output=None, models=None, *, allow_remote: bool = False,
               allowed_hosts=None):
    output, models = output or root / "results", models or root / "models"
    models.mkdir(parents=True, exist_ok=True)
    bench = bench or find_bench(root)
    allowed_hosts = _allowed_hostnames(allow_remote, allowed_hosts)
    history = History(output)
    profiles = ProfileStore(output)
    profiler = ProfileRunner(root, output)
    gpu = GpuRunner(output, bench)
    optimizer = Optimizer(output, bench)
    fit = FitRunner(root, output, bench)
    downloads = DownloadManager(models)
    autopilot = AutopilotRunner(root, output, models, bench, fit_runner=fit)
    leaderboard = LeaderboardStore(output, root / "benchmarks" / "leaderboard_seed.json")
    scheduling = threading.Lock()
    registry = output / "models.txt"
    lock = threading.Lock()
    hardware = {}
    capabilities = {}
    gguf_cache: dict[tuple[str, int], dict] = {}

    @asynccontextmanager
    async def lifespan(app):
        app.state.queue = Queue(bench, output)
        try:
            yield
        finally:
            gpu.close()
            autopilot.close()
            downloads.close()
            fit.close()
            optimizer.close()
            app.state.queue.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        host_name = _request_host_name(host)
        if allow_remote:
            valid_host = bool(host_name) and (host_name in allowed_hosts or _is_ip_literal(host_name))
            valid_origin = _origin_allowed(origin, allowed_hosts)
        else:
            valid_host = host_name in {"127.0.0.1", "localhost", "::1"}
            valid_origin = (not origin) or origin == "http://" + host
        if (not valid_host
                or not valid_origin
                or request.headers.get("sec-fetch-site") == "cross-site"
                or (request.method == "POST" and request.headers.get("x-inferlab") != "1")):
            return JSONResponse({"detail": "仅接受本机应用请求"}, 403)
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    def model_paths():
        extra = registry.read_text(encoding="utf8").splitlines() if registry.exists() else []
        return sorted(set(models.rglob("*.gguf")) | {Path(s) for s in extra if s})

    def library():
        result = []
        for path in model_paths():
            try:
                check_model(path)
                result.append({"path": str(path), "bytes": path.stat().st_size})
            except (ValueError, OSError):
                continue
        return result

    @app.get("/api/hardware")
    def detect(refresh: bool = False):
        with lock:
            if refresh or not hardware:
                if not hardware:
                    ensure_probe_binary(root)
                hardware.clear()
                hardware.update(snapshot())
            return hardware.copy()

    @app.get("/api/capabilities")
    def backend_capabilities(refresh: bool = False):
        hw = detect(refresh=False)
        with lock:
            if refresh or not capabilities:
                capabilities.clear()
                capabilities.update(inspect_bench_capabilities(bench, root, hw.get("gpus")))
            return capabilities.copy()

    @app.get("/api/models/inspect")
    def inspect_model(path: str):
        model_path = local_model(path)
        key = (str(model_path), model_path.stat().st_mtime_ns)
        with lock:
            if key not in gguf_cache:
                try:
                    gguf_cache[key] = inspect_gguf(model_path)
                except (OSError, ValueError) as e:
                    raise HTTPException(400, str(e)) from e
            return gguf_cache[key]

    @app.get("/api/profiler")
    def profiler_state():
        return {
            "status": profiler.status(),
            "latest": profiles.latest(),
            "history": profiles.list(),
        }

    @app.get("/api/profiler/memory/{key}")
    def memory_allocations(key: str):
        record = detail(key) if key.startswith("E001-") else benchmark_record(key)
        if record.get("status") != "completed":
            raise HTTPException(400, "请选择已完成的实验")
        return read_memory_logs(output, key)

    @app.get("/api/profiler/profiles/{profile_id}")
    def profiler_detail(profile_id: str):
        item = profiles.get(profile_id)
        if item is None:
            raise HTTPException(404, "未找到硬件分析记录")
        return item

    def benchmark_busy():
        return any(j.get("status") in ("queued", "running", "cancelling") for j in app.state.queue.list())

    def check_fit_idle():
        if gpu.busy():
            raise HTTPException(409, "GPU 性能分析进行中，请等待完成或取消")
        if autopilot.active:
            raise HTTPException(409, "服务器自动检验进行中，请等待完成或取消")
        if fit.active:
            raise HTTPException(409, "模型适配测试进行中，请等待完成或取消")

    @app.get("/api/gpu")
    def gpu_state(live: bool = False):
        data = dict(status=gpu.status(), devices=gpu_monitor.devices(),
                    samples=gpu_monitor.sample(), error=gpu_monitor.error())
        if not live:
            data.update(profiles=gpu.history("GP"), runs=gpu.history("GR"))
        return data

    def start_gpu(req):
        with scheduling:
            check_fit_idle()
            if optimizer.busy() or benchmark_busy() or profiler.status()["status"] == "running":
                raise HTTPException(409, "请等待当前实验、调优或硬件微基准结束")
            try:
                return gpu.start(req)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc

    @app.post("/api/gpu/probe", status_code=202)
    def gpu_probe(req: ProbeRequest):
        return start_gpu(req)

    @app.post("/api/gpu/run", status_code=202)
    def gpu_run(req: RunRequest):
        if req.kind == "context":
            raise HTTPException(400, "请从基准测试中心提交 E005")
        if not any(req.model == m["path"] for m in library()):
            raise HTTPException(400, "请从本地模型库选择有效的 GGUF 模型。")
        return start_gpu(req)

    @app.post("/api/gpu/cancel")
    def gpu_cancel():
        if not gpu.cancel():
            raise HTTPException(409, "没有运行中的 GPU 任务")
        return gpu.status()

    @app.get("/api/gpu/analyze/{key}")
    def gpu_analyze(key: str, profile_id: str | None = None):
        run = gpu.read("GR", key)
        profile = gpu.read("GP", profile_id) if profile_id else None
        if not run or (profile_id and not profile):
            raise HTTPException(404, "未找到对应的 GPU 实验或快照")
        try:
            return analyze_gpu(run, profile)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/gpu/report/{key}")
    def gpu_report(key: str, format: str = "html", profile_id: str | None = None):
        run = gpu.read("GR", key)
        profile = gpu.read("GP", profile_id) if profile_id else None
        if not run or (profile_id and not profile):
            raise HTTPException(404, "未找到对应的 GPU 实验或快照")
        try:
            analysis = analyze_gpu(run, profile)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        safe = "".join(c for c in key if c in "0123456789-GR")
        if format == "md":
            return PlainTextResponse(
                render_gpu_markdown(run, analysis, profile),
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="InferLab-GPU-{safe}.md"'},
            )
        return HTMLResponse(
            render_gpu_html(run, analysis, profile),
            headers={"Content-Disposition": f'attachment; filename="InferLab-GPU-{safe}.html"'},
        )

    @app.post("/api/fit/preview")
    def fit_preview(req: Workload):
        return preview(model_paths(), detect(), backend_capabilities(refresh=True), req,
                       root / "benchmarks" / "fit_catalog.json")

    @app.post("/api/fit", status_code=202)
    def start_fit(req: FitRequest):
        with scheduling:
            check_fit_idle()
            if optimizer.busy() or benchmark_busy() or profiler.status()["status"] == "running":
                raise HTTPException(409, "请等待当前实验、调优或硬件微基准结束")
            return {"id": fit.start(req, detect())}

    @app.get("/api/fit")
    def fit_history():
        return fit.list()

    @app.get("/api/fit/{key}")
    def fit_detail(key: str):
        record = fit.get(key)
        if record is None:
            raise HTTPException(404, "未找到模型适配记录")
        return record

    @app.get("/api/fit/{key}/report.json")
    def fit_export(key: str):
        return JSONResponse(fit_detail(key), headers={
            "Content-Disposition": f'attachment; filename="InferLab-{key}.json"'})

    @app.post("/api/fit/{key}/cancel")
    def cancel_fit(key: str):
        if not fit.cancel(key):
            raise HTTPException(409, "测试已结束或不存在")
        return {"id": key}

    @app.post("/api/profiler/run", status_code=202)
    def profiler_run(req: ProfileRequest | None = None):
        mode = req.mode if req else "full"
        try:
            with scheduling:
                check_fit_idle()
                if optimizer.busy():
                    raise HTTPException(409, "自动调优进行中，请在完成后运行硬件微基准")
                return profiler.start(mode=mode, bench_busy=benchmark_busy())
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/profiler/analyze/{key}")
    def profiler_analyze(key: str, profile_id: str | None = None):
        item = detail(key)
        prof = profiles.get(profile_id) if profile_id else profiles.latest()
        if profile_id and prof is None:
            raise HTTPException(404, "未找到指定的硬件分析记录")
        hw = detect(refresh=False)
        caps = backend_capabilities(refresh=False)
        return analyze_experiment(item, prof, hw, caps)

    @app.get("/api/profiler/analyze/{key}/report")
    def profiler_report(key: str, format: str = "html", profile_id: str | None = None):
        item = detail(key)
        prof = profiles.get(profile_id) if profile_id else profiles.latest()
        if profile_id and prof is None:
            raise HTTPException(404, "未找到指定的硬件分析记录")
        hw = detect(refresh=False)
        caps = backend_capabilities(refresh=False)
        analysis = analyze_experiment(item, prof, hw, caps)
        safe = "".join(c for c in key if c in "0123456789-E")
        if format == "md":
            return PlainTextResponse(
                render_profiler_markdown(analysis, prof),
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="InferLab-Profiler-{safe}.md"'},
            )
        if format == "html":
            return HTMLResponse(
                render_profiler_html(analysis, prof),
                headers={"Content-Disposition": f'attachment; filename="InferLab-Profiler-{safe}.html"'},
            )
        raise HTTPException(400, "format 仅支持 html 或 md")

    @app.get("/api/profiler/compare")
    def profiler_compare(base_id: str, target_id: str):
        p1, p2 = profiles.get(base_id), profiles.get(target_id)
        if not p1 or not p2:
            raise HTTPException(404, "未找到指定的硬件分析记录")
        return compare_profiles(p1, p2)

    @app.get("/api/experiments/compare")
    def experiments_compare(base_id: str, target_id: str):
        e1, e2 = detail(base_id), detail(target_id)
        return compare_experiments(e1, e2)

    @app.get("/api/state")
    def state():
        jobs = app.state.queue.list()
        history.refresh()
        return dict(history=history.list(), benchmarks=benchmark_center.history(output),
                    jobs=jobs, models=library(), tuning=optimizer.active, fitting=fit.active,
                    autopiloting=autopilot.active, downloading=downloads.active_ids(),
                    profiling=profiler.status()["status"] == "running" or gpu.busy(),
                    gpu_job=gpu.status()["kind"] if gpu.busy() else None,
                    bench=str(bench) if bench.is_file() else None)

    @app.get("/api/tuning")
    def searches():
        return optimizer.list()

    @app.get("/api/tuning/{key}")
    def tuning_detail(key: str):
        record = optimizer.get(key)
        if not record:
            raise HTTPException(404, "没有找到该次调优记录")
        return record

    @app.get("/api/tuning/{key}/report")
    def tuning_report(key: str, format: str = "html"):
        record = tuning_detail(key)
        safe = "".join(c for c in key if c in "0123456789-T")
        if format == "md":
            return PlainTextResponse(
                render_optimization_markdown(record),
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="InferLab-Tuning-{safe}.md"'},
            )
        if format == "html":
            return HTMLResponse(
                render_optimization_html(record),
                headers={"Content-Disposition": f'attachment; filename="InferLab-Tuning-{safe}.html"'},
            )
        raise HTTPException(400, "format 仅支持 html 或 md")

    @app.get("/api/tuning/{key}/trials.csv")
    def tuning_csv(key: str):
        record = tuning_detail(key)
        safe = "".join(c for c in key if c in "0123456789-T")
        return PlainTextResponse(
            export_tuning_csv(record),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="InferLab-Tuning-{safe}-trials.csv"'},
        )

    @app.get("/api/tuning/{key}/suite")
    def tuning_suite(key: str):
        record = tuning_detail(key)
        safe = "".join(c for c in key if c in "0123456789-T")
        return JSONResponse(
            build_replay_suite(record),
            headers={"Content-Disposition": f'attachment; filename="InferLab-Suite-{safe}.json"'},
        )

    @app.get("/api/tuning/{key}/flags")
    def tuning_flags(key: str):
        record = tuning_detail(key)
        return recommended_flags(record) or {"winner": None, "llama_server_flags": None, "llama_bench_cmd": None}

    @app.get("/api/suites")
    def list_suites():
        suites_dir = output / "suites"
        if not suites_dir.is_dir():
            return []
        items = []
        for path in sorted(suites_dir.glob("*/suite.json"), reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("schema") == 1:
                    items.append({
                        "id": data["id"],
                        "name": data.get("name"),
                        "status": data.get("status"),
                        "started": data.get("started"),
                        "ended": data.get("ended"),
                        "artifacts": data.get("artifacts") or {},
                    })
            except (OSError, ValueError, KeyError):
                continue
        return items

    @app.post("/api/tuning/{key}/cancel")
    def cancel_search(key: str):
        if not optimizer.cancel(key):
            raise HTTPException(409, "该次调优已结束或不存在")
        return {"id": key}

    @app.post("/api/tuning", status_code=202)
    def start_search(req: Search):
        with scheduling:
            check_fit_idle()
            if optimizer.busy() or benchmark_busy() or profiler.status()["status"] == "running":
                raise HTTPException(409, "请等待当前实验、调优或硬件微基准结束")
            req.models = [str(local_model(path)) for path in req.models]
            try:
                models = {path: model_info(Path(path)) for path in req.models}
                caps = backend_capabilities(refresh=True)
                return {"id": optimizer.start(req, caps, models)}
            except (ValueError, OSError, OverflowError) as exc:
                raise HTTPException(400, str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(409, str(exc)) from exc

    @app.post("/api/picker")
    def picker():
        return {"path": choose_file()}

    @app.post("/api/models")
    def add_model(config: Model):
        path = local_model(config.model)
        with lock:
            if not any(item["path"] == str(path) for item in library()):
                with registry.open("a", encoding="utf8") as f:
                    f.write(str(path) + "\n")
        return {"path": str(path)}

    @app.get("/api/benchmarks/{key}")
    def benchmark_record(key: str):
        record = benchmark_center.detail(output, key)
        if record is None:
            raise HTTPException(404, "未找到这次实验的记录")
        return record

    @app.post("/api/benchmarks", status_code=202)
    def queue_plan(req: RunRequest):
        with scheduling:
            check_fit_idle()
            if optimizer.busy() or profiler.status()["status"] == "running":
                raise HTTPException(409, "请等待自动调优或硬件微基准结束")
            if not bench.is_file():
                raise HTTPException(400, "未找到 llama-bench，请先配置推理后端")
            if not any(req.model == m["path"] for m in library()):
                raise HTTPException(400, "请从模型库选择有效的 GGUF 模型")
            if req.threads > (os.cpu_count() or 512):
                raise HTTPException(400, "线程数不应超过本机逻辑线程数")
            if req.uuids and not set(req.uuids).issubset(d["uuid"] for d in gpu_monitor.devices()):
                raise HTTPException(400, "所选 GPU 不可用，请刷新后重新选择")
            return {"id": app.state.queue.submit_plan(req)}

    @app.post("/api/jobs", status_code=202)
    def submit(config: Config):
        with scheduling:
            check_fit_idle()
            if optimizer.busy():
                raise HTTPException(409, "请等待自动调优结束")
            return submit_benchmark(config)

    def submit_benchmark(config):
        if profiler.status()["status"] == "running":
            raise HTTPException(409, "硬件性能分析正在运行，请等待其完成后再启动基准测试")
        if not bench.is_file():
            raise HTTPException(400, "未找到 llama-bench，请配置 INFERLAB_BENCH 后重新启动")
        threads = config.threads
        if min(threads) < 1 or max(threads) > (os.cpu_count() or 256) or len(set(threads)) != len(threads):
            raise HTTPException(400, "线程数应在逻辑线程范围内且不重复")
        path = local_model(config.model)
        options = config.model_dump(exclude={"model", "threads", "repeats"}, exclude_unset=True)
        try:
            CpuWorkload(**options)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"id": app.state.queue.submit(path, threads, config.repeats, **options)}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        if not app.state.queue.cancel(job_id):
            raise HTTPException(409, "任务已结束或不存在")
        return {"id": job_id}

    @app.get("/api/experiments/{key}")
    def detail(key: str):
        history.refresh()
        result = history.get(key)
        if result is None:
            raise HTTPException(404, "没有这条实验记录")
        return result

    @app.get("/api/experiments/{key}/report")
    def report(key: str):
        item = detail(key)
        safe = "".join(c for c in key if c in "0123456789-E")
        return HTMLResponse(render_html(item), headers={
            "Content-Disposition": f'attachment; filename="InferLab-{safe}.html"'
        })

    @app.get("/api/experiments/{key}/raw/{name}")
    def raw(key: str, name: str):
        item = detail(key)
        allowed = {r.get(stream) for r in item["runs"] for stream in ("stdout", "stderr")}
        path = (output / key / "raw" / name).resolve()
        if (f"raw/{name}" not in allowed or not path.is_relative_to(output.resolve())
                or not path.is_file()):
            raise HTTPException(404, "未找到日志")
        return FileResponse(path, filename=name, media_type="text/plain")

    @app.get("/api/experiments/{key}/files/{name}")
    def download(key: str, name: str):
        path = (output / key / name).resolve()
        if (name not in {"summary.csv", "samples.csv", "experiment.json"}
                or not path.is_relative_to(output.resolve()) or not history.get(key) or not path.is_file()):
            raise HTTPException(404, "未找到导出文件")
        return FileResponse(path, filename=f"{key}-{name}")

    @app.get("/api/leaderboard")
    def get_leaderboard():
        return leaderboard.payload()

    @app.post("/api/leaderboard/publish")
    def publish_leaderboard(req: PublishRequest):
        kind = req.source_type
        if not kind:
            if req.source_id.startswith("F-"):
                kind = "fit"
            elif req.source_id.startswith("E001-"):
                kind = "e001"
            elif req.source_id.startswith("T-"):
                kind = "tuning"
            elif req.source_id.startswith("GR-"):
                kind = "gpu"
            else:
                raise HTTPException(400, "不支持的实验编号前缀，需为 F- / E001- / T- / GR-")

        prof = profiles.latest()
        if kind == "fit":
            rec = fit.get(req.source_id)
            if not rec:
                raise HTTPException(404, "未找到模型适配记录")
            entries = extract_from_fit(rec, profile=prof, price_cny=req.price_cny)
        elif kind == "e001":
            rec = detail(req.source_id)
            entries = extract_from_e001(rec, profile=prof, price_cny=req.price_cny)
        elif kind == "gpu":
            rec = gpu.read("GR", req.source_id)
            if not rec:
                raise HTTPException(404, "未找到 GPU 实验记录")
            gprof = next((p for p in gpu.history("GP") if p["device"]["uuid"] == rec["uuid"]), None)
            entries = extract_from_gpu_run(rec, gpu_profile=gprof, price_cny=req.price_cny)
        else:
            rec = optimizer.get(req.source_id)
            if not rec:
                raise HTTPException(404, "未找到自动调优记录")
            entries = extract_from_tuning(rec, profile=prof, price_cny=req.price_cny)

        if not entries:
            raise HTTPException(400, "该记录没有可发布的完整实测结果")
        try:
            return leaderboard.publish(entries, push_remote=req.push_remote)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/leaderboard/{entry_id}/delete")
    def delete_leaderboard_entry(entry_id: str):
        if not leaderboard.delete(entry_id):
            raise HTTPException(404, "仅支持删除本机发布或社区导入的条目")
        return {"deleted": entry_id}

    @app.get("/api/leaderboard/export")
    def export_leaderboard(include_reference: bool = False):
        bundle = leaderboard.export_bundle(include_reference=include_reference)
        return JSONResponse(
            bundle,
            headers={"Content-Disposition": 'attachment; filename="InferLab-Leaderboard.json"'},
        )

    @app.post("/api/leaderboard/import")
    def import_leaderboard(req: ImportBundleRequest):
        try:
            return leaderboard.import_bundle({"entries": req.entries})
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/server/recommend")
    def server_recommend(
        device: str = "auto",
        prompt: int | None = None,
        generation: int | None = None,
        batch: int = 512,
        ubatch: int | None = None,
        kv_cache: str = "f16",
        mirror: str = "auto",
    ):
        presets_file = root / "benchmarks" / "model_presets.json"
        try:
            return recommend_plan(
                detect(refresh=False),
                backend_capabilities(refresh=True),
                model_paths(),
                presets_path=presets_file,
                device=device,
                prompt=prompt,
                generation=generation,
                batch=batch,
                ubatch=ubatch,
                kv_cache=kv_cache,
                mirror=mirror,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/server/downloads")
    def server_downloads():
        return downloads.list()

    @app.post("/api/server/download", status_code=202)
    def server_start_download(req: DownloadRequest):
        presets_file = root / "benchmarks" / "model_presets.json"
        preset = next((p for p in load_presets(presets_file) if p["id"] == req.preset_id), None)
        if not preset:
            raise HTTPException(404, f"未找到模型预设：{req.preset_id}")
        if autopilot.active:
            raise HTTPException(409, "服务器自检进行中，请等待完成或取消后再下载")
        return downloads.start(preset, mirror=req.mirror, force=req.force)

    @app.post("/api/server/download/{preset_id}/cancel")
    def server_cancel_download(preset_id: str):
        if not downloads.cancel(preset_id):
            raise HTTPException(409, "下载已结束或不存在")
        return {"preset_id": preset_id}

    @app.get("/api/server/autopilot")
    def server_autopilot_list():
        return {"active": autopilot.active, "history": autopilot.list()}

    @app.post("/api/server/autopilot", status_code=202)
    def server_start_autopilot(req: AutopilotRequest):
        with scheduling:
            check_fit_idle()
            if optimizer.busy() or benchmark_busy() or profiler.status()["status"] == "running":
                raise HTTPException(409, "请等待当前实验、调优或硬件微基准结束")
            if downloads.active_ids():
                raise HTTPException(409, "模型正在下载中，请等待下载完成后再启动服务器自检")
            try:
                return {"id": autopilot.start(req, detect(refresh=False), model_paths())}
            except (ValueError, OSError) as exc:
                raise HTTPException(400, str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(409, str(exc)) from exc

    @app.get("/api/server/autopilot/{key}")
    def server_autopilot_detail(key: str):
        rec = autopilot.get(key)
        if rec is None:
            raise HTTPException(404, "未找到服务器自检记录")
        return rec

    @app.post("/api/server/autopilot/{key}/cancel")
    def server_cancel_autopilot(key: str):
        if not autopilot.cancel(key):
            raise HTTPException(409, "服务器自检已结束或不存在")
        return {"id": key}

    @app.get("/api/health")
    def health():
        return {"app": "InferLab", "fit": 1, "leaderboard": 1, "autopilot": 1, "benchmarks": 1, "memory": 1, "workloads": 1}

    dist = root / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1（远程访问可设为 0.0.0.0）")
    parser.add_argument("--port", type=int)
    parser.add_argument("--bench", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--allow-remote", action="store_true", help="允许非 127.0.0.1 的浏览器访问（用于局域网/云服务器）")
    parser.add_argument("--allowed-host", action="append", default=None, metavar="HOST",
                        help="远程模式下额外允许的 Host 主机名（可重复；也可用 INFERLAB_ALLOWED_HOSTS 逗号分隔）。IP 字面量始终允许。")
    parser.add_argument("--headless", action="store_true", help="允许在未构建前端时仅启动 API 服务")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if not args.headless and not (ROOT / "frontend/dist/index.html").is_file():
        parser.error("请先在 frontend 运行 npm run build（或加 --headless 仅启动 API）")
    bind_host = args.host
    loopback = bind_host in ("127.0.0.1", "localhost", "::1")
    if not loopback and not args.allow_remote:
        parser.error(
            "绑定非回环地址需要同时加 --allow-remote；远程模式没有内置鉴权，建议优先用 SSH 隧道"
            "（ssh -L 8765:127.0.0.1:8765 user@host）。"
        )
    remote = bool(args.allow_remote)
    if remote:
        print(
            "[InferLab] 警告：远程访问已开启，服务没有内置账号/鉴权；请只在可信网络或防火墙后使用，"
            "或改用 SSH 隧道。可用 --allowed-host / INFERLAB_ALLOWED_HOSTS 限制可访问的主机名"
            "（IP 字面量始终允许）。",
            flush=True,
        )
    with socket.socket() as sock:
        for port in ([args.port] if args.port is not None else [8765, 8766, 8767]):
            display_host = "127.0.0.1" if bind_host in ("0.0.0.0", "::") else bind_host
            url = f"http://{display_host}:{port}/"
            try:
                sock.bind((bind_host, port))
                break
            except OSError:
                if bind_host != "127.0.0.1":
                    continue
                try:
                    with urlopen(url + "api/health", timeout=2) as res:
                        health = json.load(res)
                except (ValueError, OSError):
                    health = {}
                if (isinstance(health, dict) and health.get("app") == "InferLab"
                        and health.get("workloads") == 1 and not (args.bench or args.output or args.models_dir)):
                    print(f"InferLab  {url}", flush=True)
                    if args.open:
                        webbrowser.open(url)
                    return
        else:
            parser.error("端口被占用，请用 --port 指定其他端口")
        print(f"InferLab  {url}" + (f"  (binding {bind_host}, remote enabled)" if remote else ""), flush=True)
        app = create_app(bench=args.bench.resolve() if args.bench else None,
                         output=args.output.resolve() if args.output else None,
                         models=args.models_dir.resolve() if args.models_dir else None,
                         allow_remote=remote, allowed_hosts=args.allowed_host)
        config = uvicorn.Config(app, host=bind_host, port=port, access_log=False)
        if args.open and not remote:
            threading.Timer(1, webbrowser.open, args=(url,)).start()
        try:
            uvicorn.Server(config).run(sockets=[sock])
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
