"""Serve the desktop dashboard and local-only benchmark API."""

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .bench import check_model
from .export import render_html
from .hardware import snapshot
from .history import History
from .jobs import Queue

ROOT = Path(__file__).resolve().parents[1]


class Model(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    model: str = Field(min_length=1, max_length=4096)


class Config(Model):
    threads: list[int] = Field(min_length=1, max_length=64)
    repeats: int = Field(ge=1, le=50)


def find_bench(root):
    override = os.environ.get("INFERLAB_BENCH")
    if override:
        return Path(override).resolve()
    name = "llama-bench.exe" if os.name == "nt" else "llama-bench"
    local = sorted((root / ".tools").glob(f"*/{name}"))
    return local[-1] if local else Path(shutil.which(name) or root / ".tools" / name)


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


def create_app(root=ROOT, bench=None):
    output, models = root / "results", root / "models"
    models.mkdir(exist_ok=True)
    bench = bench or find_bench(root)
    history = History(output)
    registry = output / "models.txt"
    lock = threading.Lock()
    hardware = {}

    @asynccontextmanager
    async def lifespan(app):
        app.state.queue = Queue(bench, output)
        try:
            yield
        finally:
            app.state.queue.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if (host.split(":")[0] not in {"127.0.0.1", "localhost"}
                or (origin and origin != "http://" + host)
                or request.headers.get("sec-fetch-site") == "cross-site"
                or (request.method == "POST" and request.headers.get("x-inferlab") != "1")):
            return JSONResponse({"detail": "仅接受本机应用请求"}, 403)
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    def library():
        extra = registry.read_text(encoding="utf8").splitlines() if registry.exists() else []
        files = set(models.rglob("*.gguf")) | {Path(s) for s in extra if s}
        result = []
        for path in sorted(files):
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
                hardware.update(snapshot())
            return hardware.copy()

    @app.get("/api/state")
    def state():
        jobs = app.state.queue.list()
        history.refresh()
        return dict(history=history.list(), jobs=jobs, models=library(),
                    bench=str(bench) if bench.is_file() else None)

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

    @app.post("/api/jobs", status_code=202)
    def submit(config: Config):
        if not bench.is_file():
            raise HTTPException(400, "未找到 llama-bench，请配置 INFERLAB_BENCH 后重新启动")
        threads = config.threads
        if min(threads) < 1 or max(threads) > (os.cpu_count() or 256) or len(set(threads)) != len(threads):
            raise HTTPException(400, "线程数应在逻辑线程范围内且不重复")
        path = local_model(config.model)
        return {"id": app.state.queue.submit(path, threads, config.repeats)}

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

    @app.get("/api/health")
    def health():
        return {"app": "InferLab"}

    dist = root / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if not (ROOT / "frontend/dist/index.html").is_file():
        parser.error("请先在 frontend 运行 npm run build")
    address = ("127.0.0.1", args.port)
    url = f"http://127.0.0.1:{args.port}/"
    with socket.socket() as sock:
        try:
            sock.bind(address)
        except OSError:
            from urllib.request import urlopen
            import json
            with urlopen(url + "api/health", timeout=2) as res:
                if json.load(res).get("app") != "InferLab":
                    parser.error("端口被占用，请用 --port 指定其他端口")
            if args.open:
                webbrowser.open(url)
            return
        print(f"InferLab  {url}", flush=True)
        config = uvicorn.Config(create_app(), host=address[0], port=args.port, access_log=False)
        if args.open:
            threading.Timer(1, webbrowser.open, args=(url,)).start()
        try:
            uvicorn.Server(config).run(sockets=[sock])
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
