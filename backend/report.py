"""Regenerate the two E001 tables using only the manifest and raw logs."""

import csv
import json
from pathlib import Path
from statistics import median

from .bench import PHASES, CpuWorkload, parse_sample


def write_csv(path, fields, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields.split())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def rebuild(folder: Path) -> list[dict]:
    manifest = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    if manifest.get("experiment") != "E001" or manifest.get("schema") != 1:
        raise ValueError("无法识别的 E001 记录版本")
    workload = CpuWorkload(**manifest.get("workload", {}))
    samples = []
    groups = {}
    for run in manifest["runs"]:
        if run["kind"] != "sample" or run["status"] != "completed":
            continue
        if run["exit_code"] != 0:
            raise ValueError(f"{run['id']} 的状态与退出码不一致")
        threads = run["threads"]
        rates, info = parse_sample((folder / run["stdout"]).read_bytes(), threads, workload)
        if info != manifest["backend"]:
            raise ValueError(f"{run['id']} 的后端或模型信息不匹配")
        for phase in PHASES.values():
            groups.setdefault((threads, phase), []).append(rates[phase])
            peak = run["peak_rss_bytes"]
            samples.append(dict(threads=threads, sample=run["sample"], phase=phase,
                                tokens_per_s=rates[phase], run=run["id"],
                                process_peak_mib=peak / 2**20 if peak else None))

    summary = []
    for (threads, phase), values in groups.items():
        baseline = groups.get((1, phase), [])
        complete = len(values) == manifest["repeats"]
        ratio = None
        if complete and len(baseline) == manifest["repeats"]:
            ratio = median(values) / median(baseline)
        summary.append(dict(threads=threads, phase=phase, count=len(values), complete=complete,
                            median_tokens_per_s=median(values), min_tokens_per_s=min(values),
                            max_tokens_per_s=max(values), speedup_vs_1=ratio))

    write_csv(folder / "samples.csv", "threads sample phase tokens_per_s run process_peak_mib", samples)
    write_csv(folder / "summary.csv",
              "threads phase count complete median_tokens_per_s min_tokens_per_s max_tokens_per_s speedup_vs_1",
              summary)
    return summary
