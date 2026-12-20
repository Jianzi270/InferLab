"""Run E001 from the repository root with python -m backend.e001."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import CancelledError
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

from .bench import CpuWorkload, benchmark_args, check_model, parse_sample
from .report import rebuild
from .runtime import environment, execute, now


def save(folder, manifest):
    temp = folder / "experiment.json.tmp"
    temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    # A Windows history reader can briefly hold the previous manifest open.
    for attempt in range(4):
        try:
            temp.replace(folder / "experiment.json")
            return
        except PermissionError:
            if os.name != "nt" or attempt == 3:
                raise
            time.sleep(0.02 * (attempt + 1))


def run_once(folder, manifest, name, kind, argv, threads=None, sample=None, cancel=None):
    run = dict(id=name, kind=kind, argv=argv, threads=threads, sample=sample, status="running")
    manifest["runs"].append(run)
    save(folder, manifest)
    try:
        execute(folder, run, cancel)
        raw = (folder / run["stdout"]).read_bytes()
        if kind == "probe":
            stderr = (folder / run["stderr"]).read_bytes()
            result = (raw + b"\n" + stderr).decode(errors="replace")
        else:
            result, info = parse_sample(raw, threads, CpuWorkload(**manifest["workload"]))
            if manifest.setdefault("backend", info) != info:
                raise ValueError("测试过程中后端、批参数或模型信息发生变化")
        run["status"] = "completed"
        return result
    except (KeyboardInterrupt, CancelledError):
        run["status"] = "cancelled"
        raise
    except Exception as exc:
        run.update(status="failed", error=str(exc))
        raise
    finally:
        save(folder, manifest)


def experiment(bench, model, threads, repeats, output, *, cancel=None, progress=None,
               workload: CpuWorkload = CpuWorkload()):
    bench, model = bench.resolve(), model.resolve()
    if not bench.is_file() or not os.access(bench, os.X_OK):
        raise ValueError(f"找不到可执行的 llama-bench 文件 {bench}")
    if os.name == "nt" and bench.suffix.lower() != ".exe":
        raise ValueError("请选择 llama-bench.exe")
    check_model(model)
    stat = model.stat()
    folder = output / datetime.now().strftime("E001-%Y%m%d-%H%M%S-%f")
    (folder / "raw").mkdir(parents=True)
    print(f"实验目录 {folder.resolve()}", flush=True)
    manifest = dict(experiment="E001", schema=1, started=now(), status="running", owner_pid=os.getpid(),
                    environment=environment(), threads=threads, repeats=repeats, workload=asdict(workload),
                    model=dict(path=str(model), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns),
                    runs=[])
    available = manifest["environment"].get("available_bytes")
    if available and available < stat.st_size:
        print("注意：当前可用内存小于模型文件，换页可能影响测速。", file=sys.stderr)
    try:
        done = 0
        if progress:
            progress(folder.name, None, done)
        help_text = run_once(folder, manifest, "help", "probe", [str(bench), "--help"], None, None, cancel)
        args = [str(bench), *benchmark_args(help_text, model, workload)]
        # Builds advertising --no-warmup warm up both phases by default.
        builtin = "--no-warmup" in help_text
        manifest["warmup"] = "backend" if builtin else "separate"
        for count in threads:
            if progress:
                progress(folder.name, count, done)
            cmd = [*args, "-t", str(count)]
            if not builtin:
                print(f"{count} 线程预热", flush=True)
                run_once(folder, manifest, f"t{count}-warmup", "warmup", cmd, count, None, cancel)
            for i in range(1, repeats + 1):
                print(f"{count} 线程 {i}/{repeats}", flush=True)
                rates = run_once(folder, manifest, f"t{count}-s{i}", "sample", cmd, count, i, cancel)
                done += 1
                if progress:
                    progress(folder.name, count, done)
                print(f"  输入 {rates['prefill']:.2f}，生成 {rates['decode']:.2f} tokens/s", flush=True)
        manifest["status"] = "completed"
    except (KeyboardInterrupt, CancelledError):
        manifest["status"] = "cancelled"
        raise
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        manifest["ended"] = now()
        save(folder, manifest)
        summary = rebuild(folder)
    print("各组中位数及范围 (tokens/s)")
    for row in summary:
        print(f"{row['threads']:>3} 线程  {row['phase']:7}  {row['median_tokens_per_s']:8.2f}"
              f"  [{row['min_tokens_per_s']:.2f}, {row['max_tokens_per_s']:.2f}]")
    return folder


def add_workload_args(parser):
    parser.add_argument("--prompt", type=int, help="输入 token 数，默认 512")
    parser.add_argument("--generation", type=int, help="生成 token 数，默认 128")
    parser.add_argument("--depth", type=int, help="每个阶段开始前预填的 token 数，默认 0")
    parser.add_argument("--batch", type=int, help="逻辑批大小，默认 2048")
    parser.add_argument("--ubatch", type=int, help="微批大小，默认取 512 与 Batch 中较小的值")


def workload_from_options(options):
    return CpuWorkload(**{f.name: options[f.name] for f in fields(CpuWorkload) if options.get(f.name) is not None})


def main(argv=None):
    parser = argparse.ArgumentParser(description="E001 · 对比 CPU 线程数，分测输入处理与生成速度")
    parser.add_argument("--bench", type=Path, help="llama-bench 可执行文件")
    parser.add_argument("--model", type=Path, help="本地 GGUF 模型文件")
    parser.add_argument("--threads", nargs="+", type=int, help="线程数列表，默认 1 2 4 8")
    parser.add_argument("--repeats", type=int, help="每组测量次数，默认 5")
    add_workload_args(parser)
    parser.add_argument("--output", type=Path, help="实验根目录，默认 results")
    parser.add_argument("--rebuild", type=Path, help="仅从指定实验目录恢复 CSV")
    opts = parser.parse_args(argv)
    try:
        if opts.rebuild:
            if any(v is not None for k, v in vars(opts).items() if k != "rebuild"):
                parser.error("--rebuild 请单独使用")
            rebuild(opts.rebuild)
            print(f"已重建 {opts.rebuild} 下的 samples.csv 和 summary.csv")
            return 0
        if not opts.bench or not opts.model:
            parser.error("需要 --bench 和 --model")
        logical = os.cpu_count() or 8
        threads = opts.threads or [n for n in (1, 2, 4, 8) if n <= logical]
        repeats = opts.repeats if opts.repeats is not None else 5
        if min(threads) < 1 or len(set(threads)) != len(threads) or repeats < 1:
            parser.error("线程数必须为不重复的正整数，重复次数必须为正整数")
        folder = experiment(opts.bench, opts.model, threads, repeats, opts.output or Path("results"),
                            workload=workload_from_options(vars(opts)))
        print(f"汇总已保存到 {folder / 'summary.csv'}")
        return 0
    except KeyboardInterrupt:
        print("已取消，保留已完成的样本。", file=sys.stderr)
        return 130
    except (ValueError, OSError, subprocess.SubprocessError, KeyError, TypeError) as exc:
        print(f"E001 失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
