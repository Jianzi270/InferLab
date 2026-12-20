"""A self-contained Chinese E001 report for sharing or printing."""

import re
from datetime import datetime
from html import escape
from pathlib import PureWindowsPath

from .bench import CpuWorkload

_STYLE = """
*{box-sizing:border-box}
:root{--ink:#111d32;--line:#dce3eb;--muted:#546579;--accent:#087e75}
body{margin:0;color:var(--ink);background:#f2f5f8;font:14px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1020px;margin:28px auto;background:white;padding:4%;border-top:4px solid var(--accent)}
header,footer,.chart-head,.topline,.numbers{display:flex;align-items:baseline;justify-content:space-between;gap:8px;flex-wrap:wrap}
header,footer,p,small,dt{color:var(--muted)}
header{padding-bottom:16px;border-bottom:1px solid var(--line)}
header strong{font-size:20px;color:var(--ink);letter-spacing:-.6px}
header strong span{color:var(--accent)}
h1{font-size:clamp(24px,3.5vw,34px);margin:24px 0 2px;line-height:1.25}
h2{font-size:17px;margin:0;break-after:avoid}
p{margin:6px 0 0;overflow-wrap:anywhere}
section{margin-top:26px}
.numbers{margin-top:20px;justify-content:flex-start;gap:12px 36px}
.numbers b{font-size:20px;margin-right:6px}
small,footer,dt{font-size:12px}
.charts,dl{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
article{border:1px solid var(--line);border-radius:12px;padding:18px;break-inside:avoid}
.decode{--accent:#524ecc}
.chart-head h2,.topline b{color:var(--accent)}
.bar{margin-top:16px;break-inside:avoid}
.track{height:8px;border-radius:4px;background:#e9edf3;margin:4px 0}
.track i{display:block;height:100%;background:var(--accent);border-radius:4px}
.notice{border-left:3px solid #a8610a;padding-left:10px;margin-top:16px;color:#80510f}
dl{margin:8px 0 0;gap:0 24px}
dl div{padding:7px 0;border-top:1px solid var(--line);break-inside:avoid}
dd{margin:0;overflow-wrap:anywhere}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f5f8;color:var(--ink);padding:12px;border-radius:6px;font-size:13px}
table{margin-top:10px;border-collapse:collapse;width:100%;text-align:right}
th,td{padding:7px 6px;border-bottom:1px solid var(--line)}
th{font-weight:600;background:#f2f5f8}
th:first-child,td:first-child{text-align:left}
tbody+tbody tr:first-child td{border-top:2px solid #b7c6d6}
tr{break-inside:avoid}
footer{border-top:1px solid var(--line);margin-top:24px;padding-top:12px}
@media screen and (max-width:680px){
 main{margin:0}.charts,dl{grid-template-columns:1fr}
 th,td{padding:7px 2px;font-size:12px;overflow-wrap:anywhere}table{table-layout:fixed}
 th:nth-child(-n+2){width:13%}
}
@media print{
 @page{size:A4;margin:14mm}
 body{background:white;font-size:10pt;print-color-adjust:exact;-webkit-print-color-adjust:exact}
 main{margin:0;padding:0;border:0}section{margin-top:16px}
 h1{margin-top:12px}article{padding:12px}.bar{margin-top:10px}
 th,td{padding:4px}thead{display:table-header-group}pre{break-inside:avoid}
}
"""


def _label(value):
    """Restrict free text to short hardware/build labels, never paths."""
    if not isinstance(value, (str, int, float)) or not value or re.search(r"[\\/]", str(value)):
        return "—"
    return escape(str(value))


def _number(value, unit=""):
    return f"{value:.2f}{unit}" if type(value) in (int, float) else "—"


def _chart(rows, phase, title, tokens):
    groups = [r for r in rows if r["phase"] == phase]
    scale = max((r["median_tokens_per_s"] for r in groups), default=0) or 1
    bars = []
    for row in groups:
        value = row["median_tokens_per_s"]
        low, high = row["min_tokens_per_s"], row["max_tokens_per_s"]
        ratio = row.get("speedup_vs_1")
        note = " · 未测完" if not row["complete"] else ""
        if row["complete"] and ratio is not None:
            note = f" · 单线程的 {ratio:.2f}×"
        bars.append(f"""
          <div class="bar">
            <div class="topline"><span>{row['threads']:d} 线程</span><b>{value:.2f}</b></div>
            <div class="track" aria-hidden="true"><i style="width:{value / scale:.3%}"></i></div>
            <small>{low:.2f}–{high:.2f} · {row['count']:d} 次{note}</small>
          </div>""")
    content = "".join(bars) or "<p>无有效样本</p>"
    return f"""<article class="{phase}">
      <div class="chart-head"><h2>{title}</h2><small>{tokens} token · tokens/s</small></div>
      {content}</article>"""


def _table(samples):
    # Each llama-bench process produces a pair of rows with the same RSS.
    groups = {}
    for row in samples:
        values = groups.setdefault(row["threads"], {}).setdefault(row["sample"], {})
        values[row["phase"]] = row["tokens_per_s"]
        values["rss"] = row.get("process_peak_mib")
    if not groups:
        return "<p>没有完成的测量。</p>"
    body = []
    for threads, repeats in groups.items():
        body.append("<tbody>")
        for index, pair in repeats.items():
            body.append(f"""<tr><td>{threads:d}</td><td>{index:d}</td>
                <td>{_label(pair.get('prefill'))}</td><td>{_label(pair.get('decode'))}</td>
                <td>{_number(pair['rss'])}</td></tr>""")
        body.append("</tbody>")
    return f"""<table><thead><tr><th>线程</th><th>序号</th><th>输入处理</th>
        <th>文本生成</th><th>峰值 RSS (MiB)</th></tr></thead>{"".join(body)}</table>"""


def render_html(detail: dict) -> str:
    """Only include selected metadata. Logs, errors and argv may contain private paths."""
    env = detail.get("environment") or {}
    backend = detail.get("backend") or {}
    workload = CpuWorkload(**detail.get("workload", {}))
    started = datetime.fromisoformat(detail["started"]).isoformat(sep=" ", timespec="seconds")
    # PureWindowsPath recognises both Windows and POSIX path separators.
    model = PureWindowsPath(detail["model"]).name
    status = {"completed": "已完成", "failed": "失败", "cancelled": "已取消", "running": "进行中"}
    state = status.get(detail["status"], "状态未知")
    threads = " ".join(str(int(t)) for t in detail["threads"])
    repeats = int(detail["repeats"])
    summary = detail.get("summary", [])
    samples = detail.get("samples", [])
    warning = ""
    if detail["status"] != "completed":
        warning = '<p class="notice">本次实验未完成。仅列出已保存的有效样本，未测完的组不计算加速比。</p>'
    power = {True: "外接电源", False: "电池供电"}.get(env.get("ac_power"), "供电未知")
    # A custom Windows plan name may contain the account name.
    plan = str(env.get("power_plan", "")).lower()
    for guid, label in (("a1841308", "节能"), ("381b4222", "平衡"), ("8c5e7fda", "高性能")):
        if guid in plan:
            power += " · " + label
            break
    ram = env.get("memory_bytes")
    interval = env.get("rss_interval_ms")
    rss_note = f"峰值 RSS 采样间隔 {interval:d} 毫秒。" if type(interval) is int else ""
    build = _label(backend.get("build_number"))
    commit = _label(backend.get("build_commit"))
    metadata = [
        ("处理器", _label(env.get("cpu") or backend.get("cpu_info"))),
        ("物理核 / 逻辑线程", f"{_label(env.get('physical_cores'))} / {_label(env.get('logical_threads'))}"),
        ("系统", _label(env.get("os"))),
        ("物理内存", _number(ram / 2**30, " GiB") if type(ram) is int else "—"),
        ("llama-bench 构建号 / 提交", f"{build} / {commit}"),
        ("电源", power),
        ("推理设置", f"CPU · GPU 卸载 0 层 · 预填深度 {workload.depth} token"),
        ("Batch / 微批", f"{workload.batch} / {workload.microbatch}"),
        ("模型文件大小", f"{int(detail['model_bytes']):,} 字节"),
    ]
    info = "".join(f"<div><dt>{key}</dt><dd>{value}</dd></div>" for key, value in metadata)
    os_raw = str(env.get("os") or "").lower()
    is_posix = ("linux" in os_raw) or ("darwin" in os_raw) or ("macos" in os_raw)
    if is_posix:
        repro_intro = "在终端中将 bench 和 model 分别设为程序和模型的路径，在 InferLab 根目录执行"
        repro_cmd = f'python3 -m backend.e001 --bench "$bench" --model "$model" --threads {threads} --repeats {repeats}'
    else:
        repro_intro = "在 PowerShell 中将 $bench 和 $model 分别设为程序和模型的路径，在 InferLab 根目录执行"
        repro_cmd = f"python -m backend.e001 --bench $bench --model $model --threads {threads} --repeats {repeats}"
    repro_cmd += (f" --prompt {workload.prompt} --generation {workload.generation}"
                  f" --depth {workload.depth} --batch {workload.batch}")
    if workload.ubatch is not None:
        repro_cmd += f" --ubatch {workload.ubatch}"
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>InferLab · E001 · CPU 线程性能报告</title><style>{_STYLE}</style></head>
<body><main>
<header><strong>Infer<span>Lab</span></strong><span>E001 · {state} · {escape(started)}</span></header>
<h1>CPU 线程性能报告</h1><p>{escape(model)}</p>
{warning}
<div class="numbers"><span><b>{len(detail['threads'])}</b>组配置</span>
<span><b>{len(samples) // 2}</b>次有效测量</span>
<span><b>{_number(detail.get('peak_mib'), ' MiB')}</b>峰值常驻内存</span></div>
<section class="charts">
{_chart(summary, "prefill", "输入处理 · Prefill", workload.prompt)}
{_chart(summary, "decode", "文本生成 · Decode", workload.generation)}
</section>
<p>条形长度表示吞吐量中位数，两图各自从零起算。条形下方列出最小值、最大值和测量次数。</p>
<section><h2>实验环境与复测</h2><dl>{info}</dl>
<p>{repro_intro}</p>
<pre>{repro_cmd}</pre>
<p>每组测量前预热。输入处理与生成分别测试，生成阶段不沿用前面的输入。</p></section>
<section><h2>逐次测量</h2>
<p>吞吐量单位为 tokens/s。{rss_note}</p>
{_table(samples)}</section>
<footer><span>InferLab · 本地 AI 性能实验平台</span><span>E001 CPU 线程基准报告</span></footer>
</main></body></html>"""
