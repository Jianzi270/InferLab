"""Closed-loop, local-only llama-server load test for one selected GPU."""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import socket
import subprocess
import tempfile
import time
from concurrent.futures import FIRST_EXCEPTION, CancelledError, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from statistics import mean
from threading import Barrier, Event
from typing import Callable

from .gpu_energy import Measurement
from .runtime import psutil

_HOST = "127.0.0.1"
_ROUNDS, _TOKENS = 3, 32
_START_TIMEOUT, _WAVE_TIMEOUT = 240, 180


def _check(proc, cancel, deadline):
    if cancel.is_set():
        raise CancelledError
    if proc.poll() is not None:
        raise ValueError(f"llama-server 已提前退出，代码 {proc.returncode}")
    if time.monotonic() > deadline:
        raise TimeoutError("等待 llama-server 超时")


def _kill_tree(proc) -> None:
    """Terminate the spawned process and any descendant wrapper processes."""
    if psutil is not None:
        try:
            parent = psutil.Process(proc.pid)
            for child in parent.children(recursive=True):
                try:
                    child.kill()
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def _tree_listening(proc, port: int) -> bool:
    """Check whether the process or any child wrapper listens on (_HOST, port)."""
    root = psutil.Process(proc.pid)
    procs = [root]
    try:
        procs.extend(root.children(recursive=True))
    except psutil.Error:
        pass
    for item in procs:
        try:
            connections = getattr(item, "net_connections", None) or item.connections
            if any(c.status == psutil.CONN_LISTEN and c.laddr == (_HOST, port)
                   for c in connections(kind="tcp4")):
                return True
        except psutil.Error:
            continue
    return False


def _ready(proc, port, headers, cancel):
    """Never probe a service which happened to bind the reserved port first."""
    deadline = time.monotonic() + _START_TIMEOUT
    _check(proc, cancel, deadline)
    try:
        while not _tree_listening(proc, port):
            cancel.wait(0.15)
            _check(proc, cancel, deadline)
    except psutil.Error as exc:
        raise ValueError("无法确认本次 llama-server 监听的本机端口") from exc
    while True:
        _check(proc, cancel, deadline)
        with closing(HTTPConnection(_HOST, port, timeout=2)) as conn:
            conn.request("GET", "/health", headers=headers)
            with conn.getresponse() as response:
                if response.status == 200:
                    return
                if response.status != 503:
                    raise ValueError(f"llama-server 就绪检查失败，HTTP {response.status}")
        cancel.wait(0.15)


@contextmanager
def _server(server, model, device, threads, batch, slots, uuid, cancel, *, context, ubatch, kv_cache):
    with socket.socket() as sock:
        sock.bind((_HOST, 0))
        port = sock.getsockname()[1]
    # Ignore inherited server/router flags. Keep the key out of the command line.
    key = secrets.token_hex(24)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LLAMA_")}
    env.update(LLAMA_API_KEY=key, CUDA_VISIBLE_DEVICES=uuid)
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    args = [str(server), "-m", str(model), "-t", str(threads), "-dev", device, "-ngl", "999",
            "-b", str(batch), "-ub", str(ubatch), "-np", str(slots), "-c", str(context * slots),
            "--host", _HOST, "--port", str(port), "--no-webui", "--offline", "--fit", "off", "-v"]
    if kv_cache != "f16":
        args.extend(["-ctk", kv_cache, "-ctv", kv_cache, "-fa", "on"])
    with tempfile.TemporaryDirectory(prefix="inferlab-load-") as folder:
        path = Path(folder) / "server.log"
        with path.open("wb") as log:
            proc = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                try:
                    _ready(proc, port, headers, cancel)
                except (ValueError, OSError, HTTPException) as exc:
                    tail = path.read_bytes()[-320:].decode(errors="replace").replace(key, "***")
                    raise ValueError(f"{exc}。{tail.strip()}") from exc
                text = path.read_text(encoding="utf-8", errors="replace")
                offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", text)
                buffer = re.search(rf"\b{re.escape(device)}\s+model buffer size\s*=\s*([\d.]+) MiB", text)
                if (not offload or not int(offload[1]) or offload[1] != offload[2]
                        or not buffer or not float(buffer[1])):
                    raise ValueError(f"无法确认模型已完整卸载到 {device}，请检查服务端后端和显存。")
                yield proc, port, headers, int(offload[1])
            finally:
                _kill_tree(proc)


def _stream(port, headers, barrier, request_id, prompt, generation, context):
    # Token IDs avoid tokenizer-dependent lengths. Vary the leading tokens
    # across slots and rounds as well as disabling server-side prompt reuse.
    if prompt is None:
        content = f"Request {request_id:04d}. Explain how a graphics card processes a matrix in three sentences."
    else:
        content = [32 + (i + request_id) % 94 for i in range(prompt)]
        if prompt > 1:
            content[1] = 32 + (request_id // 94) % 94
    payload = json.dumps({
        "prompt": content,
        "n_predict": generation, "ignore_eos": True, "temperature": 0, "stream": True,
        "cache_prompt": False, "return_tokens": True,
    })
    first = last = None
    tokens = 0
    with closing(HTTPConnection(_HOST, port, timeout=_WAVE_TIMEOUT)) as conn:
        barrier.wait(timeout=15)
        start = time.monotonic()
        conn.request("POST", "/completion", payload, headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"llama-server 生成请求失败，HTTP {response.status}")
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = json.loads(line[5:])
                if data.get("error"):
                    raise ValueError("llama-server 流式生成失败")
                now = time.monotonic()
                if data.get("stop"):
                    if data.get("truncated"):
                        raise ValueError("并发测试的输入被截断")
                    timings = data.get("timings", {})
                    evaluated = data.get("tokens_evaluated", timings.get("prompt_n"))
                    if prompt is not None and (evaluated != prompt or timings.get("prompt_n", prompt) != prompt
                                               or timings.get("cache_n", 0) != 0):
                        raise ValueError(f"未能确认服务端完整处理了 {prompt} 个输入 Token")
                    if evaluated is not None and evaluated + generation > context:
                        raise ValueError(f"输入和生成共 {evaluated + generation} 个 Token，超出每路上下文 {context}")
                    tokens = data.get("tokens_predicted", timings.get("predicted_n", tokens))
                    if type(tokens) is not int or tokens != generation or first is None:
                        raise ValueError(f"实际返回 {tokens} 个 Token，预期 {generation} 个")
                    return start, first, last, now, tokens
                if data.get("tokens") or data.get("content"):
                    first = first or now
                    last = now
                    tokens += len(data.get("tokens") or [])
    raise ValueError("llama-server 的流式响应提前中断")


def _wave(pool, proc, cancel, port, headers, count, offset, prompt, generation, context):
    _check(proc, cancel, math.inf)
    barrier = Barrier(count)
    futures = [pool.submit(_stream, port, headers, barrier, offset + i, prompt, generation, context)
               for i in range(count)]
    deadline = time.monotonic() + _WAVE_TIMEOUT
    while True:
        done, pending = wait(futures, timeout=0.1, return_when=FIRST_EXCEPTION)
        _check(proc, cancel, deadline)
        if not pending or any(f.exception() for f in done):
            return [f.result() for f in done]


def _metrics(requests):
    latencies = sorted((end - start) * 1000 for start, _, _, end, _ in requests)
    tokens = sum(item[4] for item in requests)
    span = max(r[3] for r in requests) - min(r[0] for r in requests)
    # Nearest-rank percentiles. The small number of waves is for exploratory comparisons.
    itl_denom = tokens - len(requests)
    return dict(request_count=len(requests), generated_tokens=tokens, decode=tokens / span,
                ttft_ms=mean((first - start) * 1000 for start, first, *_ in requests),
                itl_ms=(sum((last - first) * 1000 for _, first, last, *_ in requests) / itl_denom
                        if itl_denom > 0 else 0.0),
                p95_ms=latencies[math.ceil(0.95 * len(requests)) - 1],
                p99_ms=latencies[math.ceil(0.99 * len(requests)) - 1])


def run_load(bench: Path, model: Path, device: str, threads: int, batch: int, levels: list[int],
             cancel: Event, progress: Callable[[str], None], uuid: str, *,
             prompt: int | None = None, generation: int = _TOKENS, context: int = 512,
             ubatch: int | None = None, repeats: int = _ROUNDS, kv_cache: str = "f16") -> list[dict]:
    if (prompt or 1) + generation > context:
        raise ValueError("输入和生成长度之和不能超过每路上下文")
    if ubatch is None:
        ubatch = min(batch, 512)
    server = bench.with_name("llama-server.exe" if os.name == "nt" else "llama-server")
    if not server.is_file():
        raise ValueError("未找到与 llama-bench 同目录的 llama-server，请安装同版本服务端。")
    if psutil is None:
        raise ValueError("需要 psutil 才能确认临时服务的监听端口。")
    rows = []
    for slots in levels:
        if cancel.is_set():
            raise CancelledError
        progress(f"正在启动本机 llama-server · {slots} 并发")
        row = dict(layers=999, batch=batch, devices=[uuid], concurrency=slots, error=None, decode=None,
                   context_tokens=context, prompt_tokens=prompt, ubatch=ubatch, kv_cache=kv_cache, repeats=repeats,
                   prefill=None, peak_mib=None, avg_power_w=None, peak_power_w=None, tokens_per_j=None,
                   per_gpu=[], duration_s=0)
        try:
            # Starting per level makes each VRAM measurement reflect that level's KV allocation.
            # Stop the server *before* joining the workers so cancellation interrupts stalled streams.
            with ThreadPoolExecutor(slots) as pool, _server(
                server, model, device, threads, batch, slots, uuid, cancel,
                context=context, ubatch=ubatch, kv_cache=kv_cache,
            ) as (proc, port, headers, layers):
                # Warm up the actual batch shape, including Vulkan shader compilation.
                _wave(pool, proc, cancel, port, headers, slots, 0, prompt, generation, context)
                requests = []
                with Measurement([uuid]) as meter:
                    for i in range(repeats):
                        progress(f"{slots} 并发 · 第 {i+1}/{repeats} 轮")
                        requests.extend(_wave(pool, proc, cancel, port, headers, slots, (i + 1) * slots,
                                              prompt, generation, context))
                row.update(_metrics(requests), offloaded=layers, total_layers=layers)
                row.update(meter.summary(row["generated_tokens"]))
        except (ValueError, OSError, HTTPException) as exc:
            if cancel.is_set():
                raise CancelledError from exc
            row["error"] = str(exc)[:600]
        rows.append(row)
    return rows
