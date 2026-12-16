"""Unified repeatable InferLab toolchain CLI (`python -m backend.cli <command>`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from .capabilities import inspect_bench_capabilities
from .e001 import experiment as run_e001
from .fit import FitRequest, FitRunner, Workload, preview
from .hardware import snapshot
from .history import History
from .leaderboard import (
    DEFAULT_PRICES_CNY,
    LeaderboardStore,
    extract_from_e001,
    extract_from_fit,
    extract_from_tuning,
)
from .optimizer import Optimizer, Search, model_info, recommended_flags
from .profiler import (
    ProfileStore,
    _atomic_write_json,
    analyze_experiment,
    compare_experiments,
    compare_profiles,
    run_hardware_profile,
)
from .profiler_export import (
    render_optimization_html,
    render_optimization_markdown,
    render_profiler_html,
    render_profiler_markdown,
)
from .runtime import now
from .server import find_bench

ROOT = Path(__file__).resolve().parents[1]


def _resolve_bench(root: Path, override: Path | None) -> Path:
    return override.resolve() if override else find_bench(root)


def _resolve_model(raw: str, root: Path) -> str:
    p = Path(raw)
    if not p.is_absolute():
        cand = (root / p).resolve()
        if cand.is_file():
            return str(cand)
    return str(p.resolve())


def _run_tuning_sync(
    bench: Path, root: Path, output: Path, req: Search, *, verbose: bool = True
) -> dict:
    hw = snapshot()
    caps = inspect_bench_capabilities(bench, root, hw.get("gpus"))
    models = {m: model_info(Path(m)) for m in req.models}
    opt = Optimizer(output, bench)
    key = opt.start(req, caps, models)
    last_done = -1
    try:
        while True:
            rec = opt.get(key)
            if rec is None:
                raise RuntimeError("调优记录丢失")
            if verbose and rec["done"] != last_done:
                last_done = rec["done"]
                print(
                    f"  [{rec['done']}/{rec['total']}] {rec.get('stage') or ''} "
                    f"{rec.get('current') or ''} (r={rec.get('repeat', 0)})",
                    flush=True,
                )
            if rec["status"] not in ("running", "cancelling"):
                return rec
            time.sleep(0.25)
    except KeyboardInterrupt:
        opt.cancel(key)
        raise
    finally:
        opt.close()


def _cmd_doctor(args) -> int:
    hw = snapshot()
    bench = _resolve_bench(ROOT, args.bench)
    caps = inspect_bench_capabilities(bench, ROOT, hw.get("gpus"))
    models = sorted((ROOT / "models").rglob("*.gguf")) if (ROOT / "models").is_dir() else []
    payload = {
        "hardware": hw,
        "capabilities": caps,
        "models_in_repo": [str(m) for m in models],
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print("=== InferLab Toolchain Doctor ===")
    print(f"CPU          : {hw.get('cpu')} ({hw.get('physical_cores')}C / {hw.get('logical_threads')}T)")
    topo = hw.get("topology") or {}
    if topo.get("hybrid"):
        desc = " + ".join(
            f"{'P-Core' if i == 0 else 'E-Core'} {c['physical_cores']}C/{c['logical_threads']}T"
            for i, c in enumerate(topo.get("core_classes") or [])
        )
        print(f"Core Topology: {desc}")
    simd = hw.get("simd") or {}
    flags = [k for k, v in (simd.get("flags") or {}).items() if v]
    if flags:
        print(f"SIMD ({simd.get('simd_width_bits')}-bit) : {', '.join(flags)}")
    ms = hw.get("memory_spec") or {}
    if ms:
        print(f"Memory Spec  : {ms.get('formula')}")
    for i, g in enumerate(hw.get("gpus") or []):
        vram = f"{g['vram_bytes'] / 2**30:.1f} GiB" if g.get("vram_bytes") else "未知"
        print(f"GPU {i + 1}        : {g['name']} ({vram} · {g.get('source')})")
    print(f"Power Plan   : {hw.get('power_plan') or '未知'}")
    print(f"llama-bench  : {caps.get('bench_path') or '未找到'} (CPU DLL: {caps.get('active_cpu_dll') or '—'})")
    print(f"GPU Offload  : {'已就绪' if caps.get('gpu_offload_supported') else '仅 CPU'}")
    print(f"Native Probe : {caps['native_probe']['engine']}")
    print(f"Repo Models  : {len(models)} 个 GGUF")
    if caps.get("gpu_hint"):
        print(f"Hint         : {caps['gpu_hint']}")
    return 0


def _cmd_profile(args) -> int:
    prof = run_hardware_profile(ROOT, args.output, mode=args.mode)
    s = prof["summary"]
    if args.json:
        print(json.dumps(prof, indent=2, ensure_ascii=False))
        return 0
    print(f"Profile Saved: {prof['id']} ({prof['engine']}, {prof['duration_s']}s)")
    print(f"  理论内存带宽  : {s.get('theoretical_bw_gbs') or '—'} GB/s")
    print(f"  实测持续读带宽: {s.get('measured_read_gbs') or '—'} GB/s @ {s.get('measured_read_threads') or '—'}T"
          f" (理论 {s.get('bw_efficiency_vs_theoretical_pct') or '—'}%)")
    print(f"  实测 Triad   : {s.get('measured_triad_gbs') or '—'} GB/s")
    print(f"  实测 FP32 峰值: {s.get('peak_compute_gflops') or '—'} GFLOP/s @ {s.get('peak_compute_threads') or '—'}T")
    print(f"  Roofline 拐点: {s.get('ridge_point_flops_per_byte') or '—'} FLOP/Byte")
    return 0


def _cmd_bench(args) -> int:
    bench = _resolve_bench(ROOT, args.bench)
    logical = os.cpu_count() or 8
    threads = args.threads or [n for n in (1, 2, 4, 8) if n <= logical]
    folder = run_e001(bench, Path(_resolve_model(args.model, ROOT)), threads, args.repeats, args.output)
    print(f"Benchmark Completed: {folder.name}")
    return 0


def _run_fit(args, request):
    runner = FitRunner(ROOT, args.output, _resolve_bench(ROOT, args.bench))
    try:
        key = runner.start(request, snapshot())
        if not args.json:
            print(f"模型适配测试 {key}，共 {len(request.models)} 个文件", flush=True)
        while runner.active:
            time.sleep(0.2)
    finally:
        runner.close()
    report = runner.get(key)
    if not report or report["status"] == "running":
        raise RuntimeError("无法读取完成后的测试报告")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for row in report["rows"]:
            print(f"{row['name']} {row['quant'] or ''} · {row['stage']}")
            if row["status"] != "completed":
                print(f"  {row['status']}  {row['error']}")
                continue
            print(f"  {row['actual_device']}  输入 {row['prefill']['median']:.2f} t/s"
                  f"  生成 {row['decode']['median']:.2f} t/s  ({row['done']} 次中位数)")
            if row["meets_target"] is not None:
                print("  生成速度达标" if row["meets_target"] else "  生成速度未达标")
            for label, field in (("内存", "peak_mib"), ("显存", "vram_peak_mib")):
                value = row[field]
                print(f"  {label}峰值 {value:.1f} MiB" if value is not None else f"  {label}峰值 未知")
        print("报告", runner.folder / key / "report.json")
    return 0 if all(r["status"] == "completed" for r in report["rows"]) else 1


def _cmd_fit(args) -> int:
    settings = {}
    if args.config:
        src = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if not isinstance(src, dict) or not isinstance(src.get("config", src), dict):
            raise ValueError("请提供适配配置或完整报告 JSON")
        settings.update(src.get("config", src))
    for field in Workload.model_fields:
        value = getattr(args, field)
        if value is not None:
            settings[field] = value
    models = settings.pop("models", None)
    if args.models:
        models = args.models
    if not args.preview:
        if not models:
            raise ValueError("请用 --models 指定本地模型，或加 --preview 仅估算")
        return _run_fit(args, FitRequest(**settings, models=models))

    workload = Workload(**settings)
    paths = ([Path(p) for p in FitRequest(**settings, models=models).models]
             if models else sorted((ROOT / "models").rglob("*.gguf")))
    hw = snapshot()
    caps = inspect_bench_capabilities(_resolve_bench(ROOT, args.bench), ROOT, hw.get("gpus"))
    data = preview(paths, hw, caps, workload, ROOT / "benchmarks" / "fit_catalog.json")
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        info = data["resources"]
        def size(value):
            return f"{value} MiB" if value is not None else "未知"

        print(f"{info['cpu']}  可用内存 {size(info['available_mib'])}  后端 {info['bench_path'] or '未找到'}")
        print("检测到的显卡", "、".join(info["gpus"]) or "未知")
        for device in info["devices"]:
            print(f"{device['id']}  {device['name']}  可用显存 {size(device['free_mib'])}")
        labels = {"tight": "资源不足", "likely": "可运行", "unknown": "待检测"}
        print(f"资源估算 · {workload.device} · 输入 {workload.prompt} / 生成 {workload.generation} tokens")
        for item in data["candidates"]:
            est = item["estimate"]
            print(f"{item['name']} {item['quant'] or ''}  内存 {size(est['ram_mib'])}"
                  f"  显存 {size(est['vram_mib'])}  {labels[est['status']]}  {est['reason']}")
    return 0


def _cmd_analyze(args) -> int:
    history = History(args.output)
    exp_id = args.experiment_id
    if not exp_id:
        completed = [e for e in history.list() if e["status"] == "completed"]
        if not completed:
            raise ValueError("未找到已完成的 E001 实验，请先运行 bench")
        exp_id = completed[0]["id"]
    detail = history.get(exp_id)
    if not detail:
        raise ValueError(f"未找到实验记录 {exp_id}")

    store = ProfileStore(args.output)
    prof = store.get(args.profile) if args.profile else store.latest()
    if args.profile and prof is None:
        raise ValueError(f"未找到硬件分析记录 {args.profile}")

    hw = snapshot()
    caps = inspect_bench_capabilities(_resolve_bench(ROOT, args.bench), ROOT, hw.get("gpus"))
    analysis = analyze_experiment(detail, prof, hw, caps)

    if args.out:
        out_path = Path(args.out)
        fmt = args.format
        if not fmt:
            fmt = "html" if out_path.suffix.lower() == ".html" else ("json" if out_path.suffix.lower() == ".json" else "md")
        if fmt == "html":
            out_path.write_text(render_profiler_html(analysis, prof), encoding="utf-8")
        elif fmt == "md":
            out_path.write_text(render_profiler_markdown(analysis, prof), encoding="utf-8")
        else:
            out_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Report Written: {out_path.resolve()}")

    if args.json:
        print(json.dumps(analysis, indent=2, ensure_ascii=False))
        return 0

    c = analysis["ceiling_comparison"]
    b = analysis["bottleneck"]
    print(f"=== Analysis: {exp_id} (Profile: {analysis.get('profile_id') or 'none'}) ===")
    print(f"主要瓶颈        : {b['primary_label']}")
    print(f"理论 / 实测带宽 : {c.get('theoretical_bw_gbs') or '—'} / {c.get('measured_bw_gbs') or '—'} GB/s")
    print(f"估算 / 实际生成 : {c.get('estimated_decode_ceiling_tps') or '—'} / {c.get('actual_decode_tps') or '—'} t/s"
          f" (上限达成 {c.get('decode_ceiling_attainment_pct') or '—'}%)")
    print(f"Decode 诊断     : {b['decode_diagnosis']}")
    print(f"Prefill 诊断    : {b['prefill_diagnosis']}")
    return 0


def _cmd_diff(args) -> int:
    if args.kind == "profile":
        store = ProfileStore(args.output)
        p1, p2 = store.get(args.base_id), store.get(args.target_id)
        if not p1 or not p2:
            raise ValueError("未找到指定的硬件分析记录")
        diff = compare_profiles(p1, p2)
    else:
        history = History(args.output)
        e1, e2 = history.get(args.base_id), history.get(args.target_id)
        if not e1 or not e2:
            raise ValueError("未找到指定的实验记录")
        diff = compare_experiments(e1, e2)

    if args.json:
        print(json.dumps(diff, indent=2, ensure_ascii=False))
        return 0

    print(f"=== Diff ({args.kind}): {args.base_id} -> {args.target_id} ===")
    if args.kind == "profile":
        for k, m in diff["metrics"].items():
            pct = f"{m['delta_pct']:+.1f}%" if m["delta_pct"] is not None else "—"
            print(f"  {k:28}: {m['base']} -> {m['target']} ({pct})")
    else:
        bp, bd = diff["best_prefill"], diff["best_decode"]
        p_pct = f" ({bp['delta_pct']:+.1f}%)" if bp["delta_pct"] is not None else ""
        d_pct = f" ({bd['delta_pct']:+.1f}%)" if bd["delta_pct"] is not None else ""
        print(f"  Best Prefill : {bp['base_tps']} -> {bp['target_tps']} t/s{p_pct}")
        print(f"  Best Decode  : {bd['base_tps']} -> {bd['target_tps']} t/s{d_pct}")
        pk = diff["peak_mib"]
        print(f"  Peak RSS     : {pk['base']} -> {pk['target']} MiB")
    return 0


def _cmd_tune(args) -> int:
    bench = _resolve_bench(ROOT, args.bench)
    models = [_resolve_model(m, ROOT) for m in (args.models or [])]
    if args.model:
        m0 = _resolve_model(args.model, ROOT)
        if m0 not in models:
            models.insert(0, m0)
    if not models:
        raise ValueError("需要指定 --model 或 --models")

    logical = os.cpu_count() or 8
    threads = args.threads or list(dict.fromkeys([min(4, logical), min(8, logical), min(12, logical), logical]))
    batches = args.batches or [512, 256]
    gpu_layers = args.gpu_layers or [0]
    caches = args.caches or ["f16"]

    req = Search(
        models=models,
        threads=threads,
        batches=batches,
        gpu_layers=gpu_layers,
        caches=caches,
        objective=args.objective,
        strategy=args.strategy,
        budget=args.budget,
        repeats=args.repeats,
        max_rss_mib=args.max_rss_mib,
        min_prefill=args.min_prefill,
        min_decode=args.min_decode,
    )
    record = _run_tuning_sync(bench, ROOT, args.output, req, verbose=not args.json)
    if args.export:
        out_path = Path(args.export)
        if out_path.suffix.lower() == ".html":
            out_path.write_text(render_optimization_html(record), encoding="utf-8")
        else:
            out_path.write_text(render_optimization_markdown(record), encoding="utf-8")
        if not args.json:
            print(f"Report Written: {out_path.resolve()}")

    if args.json:
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return 0

    res = record.get("result") or {}
    flags = recommended_flags(record) or {}
    print(f"\n=== Tuning Completed: {record['id']} (status={record['status']}) ===")
    if res:
        gain = f"{res['gain_pct']:+.1f}%" if res.get("gain_pct") is not None else "—"
        print(f"最优配置   : {res['winner']} (相对基线 {gain})")
        print(f"推荐参数   : {flags.get('llama_server_flags', '—')}")
        print(f"复测命令   : {flags.get('llama_bench_cmd', '—')}")
    else:
        print("未找到满足所有约束的合格配置。")
    return 0


def run_suite_spec(spec: dict, root: Path, output: Path, bench: Path | None = None, *, verbose: bool = True) -> dict:
    """Execute a declarative JSON toolchain suite (profile -> bench -> analyze -> tune)."""
    bench_path = _resolve_bench(root, bench)
    suite_id = datetime.now().strftime("S-%Y%m%d-%H%M%S-%f")
    folder = output.resolve() / "suites" / suite_id
    folder.mkdir(parents=True, exist_ok=True)

    record: dict = {
        "id": suite_id,
        "schema": 1,
        "name": spec.get("name") or suite_id,
        "started": now(),
        "ended": None,
        "status": "running",
        "spec": spec,
        "artifacts": {},
    }
    _atomic_write_json(folder / "suite.json", record)

    profile = None
    exp_id = None
    try:
        if spec.get("profile"):
            pmode = spec["profile"].get("mode", "full")
            profile = run_hardware_profile(root, output, mode=pmode)
            record["artifacts"]["profile_id"] = profile["id"]

        if spec.get("bench"):
            b = spec["bench"]
            model_path = Path(_resolve_model(b["model"], root))
            logical = os.cpu_count() or 8
            threads = b.get("threads") or [n for n in (1, 2, 4, 8) if n <= logical]
            repeats = int(b.get("repeats", 3))
            exp_folder = run_e001(bench_path, model_path, threads, repeats, output)
            exp_id = exp_folder.name
            record["artifacts"]["experiment_id"] = exp_id

        if spec.get("analyze", bool(exp_id)):
            history = History(output)
            target_exp = exp_id or next((e["id"] for e in history.list() if e["status"] == "completed"), None)
            if target_exp:
                detail = history.get(target_exp)
                prof_obj = profile or ProfileStore(output).latest()
                hw = snapshot()
                caps = inspect_bench_capabilities(bench_path, root, hw.get("gpus"))
                analysis = analyze_experiment(detail, prof_obj, hw, caps)
                (folder / "analysis.json").write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
                (folder / "profiler_report.md").write_text(render_profiler_markdown(analysis, prof_obj), encoding="utf-8")
                (folder / "profiler_report.html").write_text(render_profiler_html(analysis, prof_obj), encoding="utf-8")
                record["artifacts"]["analysis_experiment_id"] = target_exp
                record["artifacts"]["profiler_report_html"] = str(folder / "profiler_report.html")
                record["artifacts"]["profiler_report_md"] = str(folder / "profiler_report.md")

        tune_spec = spec.get("tune") or spec.get("optimize")
        if tune_spec:
            ts = dict(tune_spec)
            ts["models"] = [_resolve_model(m, root) for m in ts.get("models", [])]
            req = Search(**ts)
            trec = _run_tuning_sync(bench_path, root, output, req, verbose=verbose)
            (folder / "tuning_report.md").write_text(render_optimization_markdown(trec), encoding="utf-8")
            (folder / "tuning_report.html").write_text(render_optimization_html(trec), encoding="utf-8")
            record["artifacts"]["tuning_id"] = trec["id"]
            record["artifacts"]["tuning_report_html"] = str(folder / "tuning_report.html")
            record["artifacts"]["tuning_report_md"] = str(folder / "tuning_report.md")

        record["status"] = "completed"
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = str(exc)
        raise
    finally:
        record["ended"] = now()
        _atomic_write_json(folder / "suite.json", record)
    return record


def _cmd_suite(args) -> int:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    record = run_suite_spec(spec, ROOT, args.output, args.bench, verbose=not args.json)
    if args.json:
        print(json.dumps(record, indent=2, ensure_ascii=False))
    else:
        print(f"Suite Completed: {record['id']}")
        for k, v in record["artifacts"].items():
            print(f"  {k}: {v}")
    return 0


def _cmd_replay(args) -> int:
    """Replay any past E001 experiment, T-* tuning run, or S-* suite verbatim."""
    target_id = args.id
    bench = _resolve_bench(ROOT, args.bench)
    if target_id.startswith("F-"):
        runner = FitRunner(ROOT, args.output, bench)
        old = runner.get(target_id)
        runner.close()
        if not old:
            raise ValueError(f"未找到适配测试 {target_id}")
        return _run_fit(args, FitRequest(**old["config"]))
    if target_id.startswith("E001-"):
        history = History(args.output)
        old = history.get(target_id)
        if not old:
            raise ValueError(f"未找到实验 {target_id}")
        new_folder = run_e001(bench, Path(old["model"]), old["threads"], old["repeats"], args.output)
        history.refresh()
        new_exp = history.get(new_folder.name)
        diff = compare_experiments(old, new_exp)
        if args.json:
            print(json.dumps({"replayed_id": new_folder.name, "diff": diff}, indent=2, ensure_ascii=False))
        else:
            bd = diff["best_decode"]
            bp = diff["best_prefill"]
            print(f"Replayed E001: {target_id} -> {new_folder.name}")
            print(f"  Prefill: {bp['base_tps']} -> {bp['target_tps']} t/s ({bp['delta_pct']:+.1f}%)" if bp["delta_pct"] is not None else f"  Prefill: {bp['base_tps']} -> {bp['target_tps']}")
            print(f"  Decode : {bd['base_tps']} -> {bd['target_tps']} t/s ({bd['delta_pct']:+.1f}%)" if bd["delta_pct"] is not None else f"  Decode : {bd['base_tps']} -> {bd['target_tps']}")
        return 0
    if target_id.startswith("T-"):
        opt = Optimizer(args.output, bench)
        old = opt.get(target_id)
        opt.close()
        if not old:
            raise ValueError(f"未找到调优记录 {target_id}")
        req = Search(**old["settings"])
        new_rec = _run_tuning_sync(bench, ROOT, args.output, req, verbose=not args.json)
        if args.json:
            print(json.dumps({"source_id": target_id, "replayed": new_rec}, indent=2, ensure_ascii=False))
        else:
            print(f"Replayed Tuning: {target_id} -> {new_rec['id']} (status={new_rec['status']})")
        return 0
    if target_id.startswith("S-"):
        suite_file = args.output / "suites" / target_id / "suite.json"
        if not suite_file.is_file():
            raise ValueError(f"未找到套件记录 {target_id}")
        old = json.loads(suite_file.read_text(encoding="utf-8"))
        rec = run_suite_spec(old["spec"], ROOT, args.output, args.bench, verbose=not args.json)
        if args.json:
            print(json.dumps(rec, indent=2, ensure_ascii=False))
        else:
            print(f"Replayed Suite: {target_id} -> {rec['id']}")
        return 0
    raise ValueError("replay 支持的编号前缀为 F- / E001- / T- / S-")


def _cmd_publish(args) -> int:
    """Sanitize and publish a completed F-* / E001-* / T-* record to the local leaderboard."""
    target_id = args.id
    bench = _resolve_bench(ROOT, args.bench)
    prof = ProfileStore(args.output).latest()
    if target_id.startswith("F-"):
        runner = FitRunner(ROOT, args.output, bench)
        rec = runner.get(target_id)
        runner.close()
        if not rec:
            raise ValueError(f"未找到模型适配记录 {target_id}")
        entries = extract_from_fit(rec, profile=prof, price_cny=args.price_cny)
    elif target_id.startswith("E001-"):
        rec = History(args.output).get(target_id)
        if not rec:
            raise ValueError(f"未找到实验记录 {target_id}")
        entries = extract_from_e001(rec, profile=prof, price_cny=args.price_cny)
    elif target_id.startswith("T-"):
        opt = Optimizer(args.output, bench)
        rec = opt.get(target_id)
        opt.close()
        if not rec:
            raise ValueError(f"未找到自动调优记录 {target_id}")
        entries = extract_from_tuning(rec, profile=prof, price_cny=args.price_cny)
    else:
        raise ValueError("publish 支持的编号前缀为 F- / E001- / T-")

    if not entries:
        raise ValueError(f"记录 {target_id} 没有可发布的完整实测结果")

    store = LeaderboardStore(args.output, ROOT / "benchmarks" / "leaderboard_seed.json")
    result = store.publish(entries, push_remote=args.push)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    print(f"Published {target_id}: +{result['added']} added, {result['updated']} updated")
    for e in result["entries"]:
        print(
            f"  {e['id']}  {e['hardware']['device_name']}  "
            f"{e['model']['name']} ({e['model']['quant']})  "
            f"decode={e['metrics']['decode_tps']:.2f} t/s  "
            f"prefill={e['metrics']['prefill_tps'] or 0:.1f} t/s"
        )
    return 0


def _cmd_leaderboard(args) -> int:
    """Query, export, or import sanitized leaderboard records."""
    store = LeaderboardStore(args.output, ROOT / "benchmarks" / "leaderboard_seed.json")
    if args.import_file:
        raw = json.loads(Path(args.import_file).read_text(encoding="utf-8-sig"))
        res = store.import_bundle(raw)
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(f"Imported {res['imported']} entries (skipped {res['skipped']}, user total {res['total_user']})")
        return 0

    if args.export_file:
        bundle = store.export_bundle(include_reference=args.include_reference)
        out_path = Path(args.export_file)
        out_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.json:
            print(json.dumps({"exported": len(bundle["entries"]), "path": str(out_path.resolve())}, ensure_ascii=False))
        else:
            print(f"Exported {len(bundle['entries'])} sanitized entries -> {out_path.resolve()}")
        return 0

    entries = store.list(include_reference=args.source == "all")
    if args.source == "local":
        entries = [e for e in entries if e["source"] == "local"]
    elif args.source == "user":
        entries = [e for e in entries if e["source"] != "reference"]
    if args.model:
        entries = [e for e in entries if args.model.lower() in e["model"]["name"].lower()]

    if args.view == "cpu":
        entries = [e for e in entries if e["hardware"]["device_type"] == "cpu"]
        entries.sort(key=lambda e: -e["metrics"]["decode_tps"])
    elif args.view == "gpu":
        entries = [e for e in entries if e["hardware"]["device_type"] == "gpu"]
        entries.sort(key=lambda e: -e["metrics"]["decode_tps"])
    elif args.view == "quant":
        entries.sort(key=lambda e: (e["model"]["bits_per_weight"] or 99, -e["metrics"]["decode_tps"]))
    elif args.view == "value":
        def _val(e):
            p = e.get("price_cny") or DEFAULT_PRICES_CNY.get(e["hardware"]["device_name"])
            return (e["metrics"]["decode_tps"] / p * 1000.0) if p else 0.0
        entries = [e for e in entries if _val(e) > 0]
        entries.sort(key=lambda e: -_val(e))
    else:
        entries.sort(key=lambda e: -e["metrics"]["decode_tps"])

    if args.json:
        print(json.dumps({"view": args.view, "count": len(entries), "entries": entries}, indent=2, ensure_ascii=False))
        return 0

    print(f"=== InferLab Leaderboard ({args.view}) · {len(entries)} 条 ===")
    for idx, e in enumerate(entries[:20], 1):
        hw = e["hardware"]
        md = e["model"]
        bk = e["backend"]
        mt = e["metrics"]
        tag = {"local": "★本机", "imported": "导入", "reference": "参考"}.get(e["source"], e["source"])
        extra = ""
        if args.view == "value":
            p = e.get("price_cny") or DEFAULT_PRICES_CNY.get(hw["device_name"])
            extra = f"  ￥{p:.0f}  {mt['decode_tps'] / p * 1000:.1f} t/s·千￥" if p else ""
        print(
            f"#{idx:02d} [{tag}] {hw['device_name']:36.36}  {md['name']:22.22} {md['quant']:7.7}  "
            f"{bk['framework']}/{bk['backend_name']:6.6}  decode={mt['decode_tps']:6.2f} t/s  "
            f"prefill={mt['prefill_tps'] or 0:7.1f} t/s{extra}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="inferlab", description="InferLab 可重复本地 AI 性能实验与自动优化工具链")
    p.add_argument("--output", type=Path, default=ROOT / "results", help="结果根目录，默认 results")
    p.add_argument("--bench", type=Path, default=None, help="指定 llama-bench 可执行文件")
    p.add_argument("--json", action="store_true", help="输出结构化 JSON（便于脚本/CI 集成）")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="检查硬件、SIMD、DDR 理论带宽、缓存与 llama-bench 能力")

    sf = sub.add_parser("fit", help="估算模型所需资源，或对本地模型做同条件实测")
    sf.add_argument("--preview", action="store_true", help="只估算，不启动模型")
    sf.add_argument("--config", type=Path, help="适配配置或已导出的报告 JSON")
    sf.add_argument("--models", nargs="+", help="一个或多个本地 GGUF 文件")
    sf.add_argument("--device", help="cpu 或后端设备 ID，例如 Vulkan0")
    sf.add_argument("--prompt", type=int, help="输入 token 数，默认 512")
    sf.add_argument("--generation", type=int, help="生成 token 数，默认 128")
    sf.add_argument("--threads", type=int)
    sf.add_argument("--repeats", type=int)
    sf.add_argument("--timeout", type=int, help="每次调用的超时秒数，默认 180")
    sf.add_argument("--min-decode", type=float, help="最低生成速度，单位 tokens/s")

    sp = sub.add_parser("profile", help="运行硬件微基准（带宽 / Cache / FP32 峰值）")
    sp.add_argument("--mode", choices=("quick", "full"), default="full")

    sb = sub.add_parser("bench", help="运行 E001 线程基准测试")
    sb.add_argument("--model", required=True)
    sb.add_argument("--threads", nargs="+", type=int)
    sb.add_argument("--repeats", type=int, default=5)

    sa = sub.add_parser("analyze", help="执行 Roofline 与瓶颈分析，可选导出离线报告")
    sa.add_argument("experiment_id", nargs="?", default=None)
    sa.add_argument("--profile", default=None)
    sa.add_argument("--format", choices=("html", "md", "json"), default=None)
    sa.add_argument("--out", default=None)

    sd = sub.add_parser("diff", help="对比两次硬件微基准或两次实验结果")
    sd.add_argument("--kind", choices=("profile", "experiment"), required=True)
    sd.add_argument("base_id")
    sd.add_argument("target_id")

    st = sub.add_parser("tune", help="运行 Phase 3 自动调优（固定初筛或贝叶斯 GP + ABBA 独立复测）")
    st.add_argument("--model", default=None)
    st.add_argument("--models", nargs="+", default=None)
    st.add_argument("--objective", choices=("decode", "prefill", "balanced"), default="decode")
    st.add_argument("--strategy", choices=("screen", "bayesian"), default="bayesian")
    st.add_argument("--budget", type=int, default=8)
    st.add_argument("--repeats", type=int, default=3)
    st.add_argument("--threads", nargs="+", type=int, default=None)
    st.add_argument("--gpu-layers", nargs="+", type=int, default=None)
    st.add_argument("--batches", nargs="+", type=int, default=None)
    st.add_argument("--caches", nargs="+", choices=("f16", "q8_0", "q4_0"), default=None)
    st.add_argument("--max-rss-mib", type=float, default=None)
    st.add_argument("--min-prefill", type=float, default=None)
    st.add_argument("--min-decode", type=float, default=None)
    st.add_argument("--export", default=None)

    ss = sub.add_parser("suite", help="按声明式 JSON 规范串行执行 profile -> bench -> analyze -> tune 全流程")
    ss.add_argument("spec", help="实验套件 JSON 路径，如 benchmarks/default_suite.json")

    sr = sub.add_parser("replay", help="按原参数复跑历史 F- / E001- / T- / S- 记录")
    sr.add_argument("id", help="历史实验编号")

    spub = sub.add_parser("publish", help="将已完成的 F- / E001- / T- 记录脱敏发布到排行榜")
    spub.add_argument("id", help="历史实验编号（F- / E001- / T-）")
    spub.add_argument("--price-cny", type=float, default=None, help="设备参考价（人民币），用于性价比计算")
    spub.add_argument("--push", action="store_true", help="同时推送到 INFERLAB_LEADERBOARD_URL")

    slb = sub.add_parser("leaderboard", help="查看排行榜，或导入 / 导出跨机脱敏 JSON 包")
    slb.add_argument("--view", choices=("cpu", "gpu", "quant", "framework", "value"), default="gpu")
    slb.add_argument("--source", choices=("all", "user", "local"), default="all")
    slb.add_argument("--model", default=None, help="按模型名称筛选")
    slb.add_argument("--export", dest="export_file", default=None, help="导出脱敏 JSON 分享包路径")
    slb.add_argument("--import", dest="import_file", default=None, help="导入跨机脱敏 JSON 分享包路径")
    slb.add_argument("--include-reference", action="store_true", help="导出时一并包含参考基准条目")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "doctor": _cmd_doctor,
        "fit": _cmd_fit,
        "profile": _cmd_profile,
        "bench": _cmd_bench,
        "analyze": _cmd_analyze,
        "diff": _cmd_diff,
        "tune": _cmd_tune,
        "suite": _cmd_suite,
        "replay": _cmd_replay,
        "publish": _cmd_publish,
        "leaderboard": _cmd_leaderboard,
    }
    try:
        return handlers[args.command](args)
    except KeyboardInterrupt:
        print("已取消。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"InferLab CLI 错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
