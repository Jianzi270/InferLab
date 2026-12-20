"""Server Autopilot: hardware detect -> recommend -> download -> performance verify -> publish."""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Event, RLock
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .capabilities import ensure_probe_binary, inspect_bench_capabilities
from .downloader import download_preset
from .fit import FitRequest, FitRunner
from .leaderboard import LeaderboardStore, extract_from_fit
from .profiler import ProfileStore, _atomic_write_json, run_hardware_profile
from .recommend import DEFAULT_PRESETS_PATH, load_presets, recommend_plan
from .runtime import now, psutil


class AutopilotRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    preset_ids: list[str] | None = Field(default=None, max_length=8)
    include_smoke: bool = False
    device: str = Field(default="auto", pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    prompt: int | None = Field(default=None, ge=1, le=131072)
    generation: int | None = Field(default=None, ge=1, le=32768)
    threads: int | None = Field(default=None, ge=1, le=512)
    repeats: int = Field(default=3, ge=1, le=20)
    batch: int = Field(default=512, ge=1, le=8192)
    ubatch: int | None = Field(default=None, ge=1, le=8192)
    kv_cache: Literal["f16", "q8_0", "q4_0"] = "f16"
    mirror: str = Field(default="auto", min_length=1, max_length=256)
    download: bool = True
    run_profile: bool = False
    publish: bool = False

    @model_validator(mode="after")
    def check_ubatch(self):
        if self.ubatch is not None and self.ubatch > self.batch:
            raise ValueError("微批大小不能超过 Batch 大小")
        return self


def _select_presets(plan: dict, preset_ids: list[str] | None, include_smoke: bool) -> list[dict]:
    by_id = {c["id"]: c for c in plan.get("candidates") or []}
    selected: list[dict] = []

    def add(item: dict | None):
        if item and all(x["id"] != item["id"] for x in selected):
            selected.append(item)

    if preset_ids:
        for pid in preset_ids:
            if pid not in by_id:
                raise ValueError(f"未找到模型预设：{pid}")
            add(by_id[pid])
    else:
        add(plan.get("primary"))
        if include_smoke:
            add(plan.get("smoke"))

    if not selected:
        raise ValueError("没有可执行的推荐模型预设")
    return selected


class AutopilotRunner:
    """Single-flight server self-check orchestrator shared by Web UI and CLI."""

    def __init__(
        self,
        root: Path,
        output: Path,
        models_dir: Path,
        bench: Path,
        *,
        fit_runner: FitRunner | None = None,
        presets_path: Path | None = None,
        downloader: Callable = download_preset,
    ):
        self.root = root
        self.output = output
        self.models_dir = models_dir
        self.bench = bench
        self.folder = output / "autopilot"
        self.presets_path = presets_path or (root / "benchmarks" / "model_presets.json")
        self._owns_fit = fit_runner is None
        self.fit = fit_runner or FitRunner(root, output, bench)
        self._downloader = downloader
        self._lock = RLock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autopilot")
        self._cancel = Event()
        self._active_fit_id: str | None = None
        self.active: str | None = None

    def start(self, req: AutopilotRequest, hw: dict, local_paths: list[Path]) -> str:
        with self._lock:
            if self.active:
                raise RuntimeError("已有服务器自检任务正在运行")
            key = datetime.now().strftime("A-%Y%m%d-%H%M%S-%f")
            run_dir = self.folder / key
            run_dir.mkdir(parents=True, exist_ok=True)
            caps = inspect_bench_capabilities(self.bench, self.root, hw.get("gpus"))
            plan = recommend_plan(
                hw,
                caps,
                local_paths,
                presets_path=self.presets_path,
                device=req.device,
                prompt=req.prompt,
                generation=req.generation,
                batch=req.batch,
                ubatch=req.ubatch,
                kv_cache=req.kv_cache,
                mirror=req.mirror,
            )
            selected = _select_presets(plan, req.preset_ids, req.include_smoke)

            hp = plan["hardware_profile"]
            if not hp.get("bench_path"):
                raise ValueError("未找到 llama-bench，请放入 .tools/ 或配置 INFERLAB_BENCH 后重试")
            if not hp.get("backend_ready"):
                raise ValueError(hp.get("backend_action") or "当前推荐的推理设备后端未就绪，可切换 --device cpu")

            workload = dict(plan["recommended_workload"])
            workload["repeats"] = req.repeats
            if req.threads is not None:
                workload["threads"] = min(req.threads, int(hw.get("logical_threads") or req.threads))

            record = {
                "schema": 1,
                "id": key,
                "started": now(),
                "ended": None,
                "status": "running",
                "stage": "准备模型",
                "pid": os.getpid(),
                "request": req.model_dump(),
                "hardware_profile": hp,
                "workload": workload,
                "selected_presets": [
                    {
                        "id": p["id"],
                        "name": p["name"],
                        "quant": p["quant"],
                        "filename": p["filename"],
                        "size_mib": p.get("size_mib"),
                        "downloaded": p["downloaded"],
                        "local_path": p["local_path"],
                    }
                    for p in selected
                ],
                "downloads": [
                    {
                        "preset_id": p["id"],
                        "name": p["name"],
                        "quant": p["quant"],
                        "filename": p["filename"],
                        "status": "completed" if p["downloaded"] else ("pending" if req.download else "missing"),
                        "cached": p["downloaded"],
                        "pct": 100.0 if p["downloaded"] else 0.0,
                        "bytes_done": 0,
                        "bytes_total": int((p.get("size_mib") or 0) * 2**20) or None,
                        "speed_mbps": 0.0,
                        "eta_s": None,
                        "mirror": "local" if p["downloaded"] else req.mirror,
                        "path": p["local_path"],
                        "error": None,
                    }
                    for p in selected
                ],
                "fit_id": None,
                "profile_id": None,
                "published_ids": [],
                "results": [],
                "error": None,
            }
            _atomic_write_json(run_dir / "report.json", record)
            self.active = key
            self._active_fit_id = None
            self._cancel = Event()
            try:
                self._pool.submit(self._run, record, run_dir, req, selected, hw)
            except RuntimeError:
                self.active = None
                raise
            return key

    def _run(self, record: dict, run_dir: Path, req: AutopilotRequest, selected: list[dict], hw: dict):
        def save():
            with self._lock:
                _atomic_write_json(run_dir / "report.json", record)

        try:
            # Stage 1: Ensure all selected recommended models exist locally
            model_paths: list[str] = []
            for idx, preset in enumerate(selected):
                if self._cancel.is_set():
                    raise CancelledError("用户已取消")
                if preset.get("local_path") and Path(preset["local_path"]).is_file():
                    model_paths.append(preset["local_path"])
                    continue
                if not req.download:
                    raise ValueError(f"模型 {preset['filename']} 未下载且指定了跳过下载")

                record["stage"] = f"下载模型 ({idx + 1}/{len(selected)}) · {preset['name']} {preset['quant']}"
                save()

                def on_prog(info: dict, i: int = idx):
                    record["downloads"][i].update(info)
                    save()

                try:
                    dl_res = self._downloader(
                        preset,
                        self.models_dir,
                        mirror=req.mirror,
                        cancel=self._cancel,
                        on_progress=on_prog,
                    )
                except CancelledError:
                    record["downloads"][idx].update(status="cancelled", error="用户已取消")
                    save()
                    raise
                except Exception as exc:
                    record["downloads"][idx].update(status="failed", error=str(exc))
                    save()
                    raise
                record["downloads"][idx].update(dl_res)
                save()
                model_paths.append(dl_res["path"])

            if self._cancel.is_set():
                raise CancelledError("用户已取消")

            # Stage 2: Optional hardware microbenchmark
            prof_obj = None
            if req.run_profile:
                record["stage"] = "运行硬件微基准"
                save()
                ensure_probe_binary(self.root)
                prof_obj = run_hardware_profile(self.root, self.output, mode="quick")
                record["profile_id"] = prof_obj["id"]
                save()

            if self._cancel.is_set():
                raise CancelledError("用户已取消")

            # Stage 3: Real inference performance verification via FitRunner
            record["stage"] = "性能检验中"
            save()
            wl = record["workload"]
            fit_req = FitRequest(
                models=model_paths,
                device=wl["device"],
                prompt=wl["prompt"],
                generation=wl["generation"],
                threads=wl["threads"],
                repeats=wl["repeats"],
                timeout=wl["timeout"],
                batch=wl.get("batch", 512),
                ubatch=wl.get("ubatch"),
                kv_cache=wl.get("kv_cache", "f16"),
            )
            fit_id = self.fit.start(fit_req, hw)
            with self._lock:
                self._active_fit_id = fit_id
            record["fit_id"] = fit_id
            save()

            while True:
                if self._cancel.is_set():
                    self.fit.cancel(fit_id)
                rep = self.fit.get(fit_id)
                if rep:
                    record["results"] = _summarize_fit_rows(rep)
                    cur = next((r for r in rep.get("rows") or [] if r.get("status") == "running"), None)
                    if cur:
                        record["stage"] = f"实测 {cur['name']} {cur.get('quant') or ''} · {cur.get('stage', '')}"
                    save()
                    if rep.get("status") not in ("running", "queued"):
                        break
                if not self.fit.active:
                    break
                time.sleep(0.5)

            final_fit = self.fit.get(fit_id)
            if not final_fit:
                raise RuntimeError("无法读取性能检验结果")
            record["results"] = _summarize_fit_rows(final_fit)

            if self._cancel.is_set() or final_fit.get("status") == "cancelled":
                raise CancelledError("用户已取消")
            if final_fit.get("status") != "completed":
                raise RuntimeError(final_fit.get("error") or "性能检验未通过")

            # Stage 4: Optional publish to anonymized leaderboard
            if req.publish:
                record["stage"] = "脱敏发布到排行榜"
                save()
                try:
                    if prof_obj is None:
                        prof_obj = ProfileStore(self.output).latest()
                    entries = extract_from_fit(final_fit, profile=prof_obj)
                    if entries:
                        store = LeaderboardStore(self.output, self.root / "benchmarks" / "leaderboard_seed.json")
                        pub = store.publish(entries)
                        record["published_ids"] = [e["id"] for e in pub["entries"]]
                except Exception as exc:
                    # The fit result is valid even if leaderboard publishing fails.
                    record["publish_error"] = str(exc)

            record["status"] = "completed"
            record["stage"] = "已完成"
        except CancelledError:
            record["status"] = "cancelled"
            record["stage"] = "已取消"
            record["error"] = "用户已取消"
        except Exception as exc:
            record["status"] = "failed"
            record["stage"] = "失败"
            record["error"] = str(exc)
        finally:
            record["ended"] = now()
            with self._lock:
                self._active_fit_id = None
                self.active = None
                _atomic_write_json(run_dir / "report.json", record)

    def get(self, key: str) -> dict | None:
        if not re.fullmatch(r"A-\d{8}-\d{6}-\d{6}", key):
            return None
        path = self.folder / key / "report.json"
        try:
            with self._lock:
                data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("schema") != 1 or data.get("id") != key:
                return None
            if data.get("status") == "running" and self.active != key:
                pid = data.get("pid", -1)
                if pid == os.getpid() or (psutil and not psutil.pid_exists(pid)):
                    data.update(status="failed", stage="失败", error="运行进程已结束，自检中断")
            return data
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def list(self) -> list[dict]:
        if not self.folder.is_dir():
            return []
        items = []
        for sub in sorted(self.folder.glob("A-*"), reverse=True):
            rec = self.get(sub.name)
            if not rec:
                continue
            items.append({
                "id": rec["id"],
                "status": rec["status"],
                "stage": rec.get("stage"),
                "started": rec.get("started"),
                "ended": rec.get("ended"),
                "device": (rec.get("workload") or {}).get("device"),
                "tier_label": (rec.get("hardware_profile") or {}).get("tier_label"),
                "models": [f"{p['name']} {p['quant']}" for p in rec.get("selected_presets") or []],
                "fit_id": rec.get("fit_id"),
                "results": rec.get("results") or [],
                "error": rec.get("error"),
            })
        return items

    def cancel(self, key: str) -> bool:
        with self._lock:
            if not self.active or key != self.active:
                return False
            self._cancel.set()
            if self._active_fit_id:
                self.fit.cancel(self._active_fit_id)
            return True

    def close(self):
        self._cancel.set()
        with self._lock:
            if self._active_fit_id:
                self.fit.cancel(self._active_fit_id)
        self._pool.shutdown(wait=True)
        if self._owns_fit:
            self.fit.close()


def _summarize_fit_rows(report: dict) -> list[dict]:
    rows = []
    for row in report.get("rows") or []:
        rows.append({
            "name": row.get("name"),
            "quant": row.get("quant"),
            "status": row.get("status"),
            "stage": row.get("stage"),
            "actual_device": row.get("actual_device"),
            "verified": bool(row.get("verified")),
            "prefill_tps": (row.get("prefill") or {}).get("median"),
            "decode_tps": (row.get("decode") or {}).get("median"),
            "peak_ram_mib": row.get("peak_mib"),
            "peak_vram_mib": row.get("vram_peak_mib"),
            "error": row.get("error"),
        })
    return rows
