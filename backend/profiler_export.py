"""Sanitized offline HTML & Markdown report generators for Profiler & Optimizer."""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import PureWindowsPath

from .bench import CpuWorkload

_STYLE = """
*{box-sizing:border-box}
:root{--ink:#111d32;--line:#dce3eb;--muted:#546579;--accent:#514bdd;--teal:#087e75}
body{margin:0;color:var(--ink);background:#f2f5f8;font:14px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1040px;margin:28px auto;background:white;padding:4%;border-top:4px solid var(--accent)}
header,footer,.row{display:flex;align-items:baseline;justify-content:space-between;gap:12px;flex-wrap:wrap}
header,footer,p,small,dt{color:var(--muted)}
header{padding-bottom:16px;border-bottom:1px solid var(--line)}
header strong{font-size:20px;color:var(--ink)}
header strong span{color:var(--teal)}
h1{font-size:28px;margin:22px 0 6px;line-height:1.25}
h2{font-size:17px;margin:0 0 10px;break-after:avoid}
section{margin-top:26px;break-inside:avoid}
.badge{display:inline-block;padding:3px 10px;border-radius:7px;background:#ecebfd;color:var(--accent);font-size:12px;font-weight:600}
.badge.good{background:#e5f8f1;color:var(--teal)}
.badge.warn{background:#fff3db;color:#a65c08}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.card{border:1px solid var(--line);border-radius:12px;padding:16px;break-inside:avoid}
.track{height:10px;border-radius:99px;background:#e4e9f2;margin:8px 0;overflow:hidden}
.track i{display:block;height:100%;background:linear-gradient(90deg,#514bdd,#00a58c);border-radius:99px}
dl{display:grid;grid-template-columns:160px 1fr;gap:8px 16px;margin:0}
dd{margin:0;font-weight:600;color:var(--ink)}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}
th,td{padding:8px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
th{background:#f5f7fb;color:var(--muted);font-weight:600}
.insight{border-left:3px solid #7f91ac;background:#f7f9fc;padding:9px 12px;border-radius:6px;margin-top:8px}
.insight.warn{border-left-color:#d97706;background:#fff8eb}
.insight.tip{border-left-color:#087e75;background:#eaf9f5}
pre{background:#f2f5f8;padding:12px;border-radius:8px;overflow-wrap:anywhere;white-space:pre-wrap;font-size:12px}
footer{border-top:1px solid var(--line);margin-top:26px;padding-top:12px;font-size:12px}
@media print{@page{size:A4;margin:14mm}body{background:white;font-size:10pt}main{margin:0;padding:0;border:0}}
@media screen and (max-width:680px){.grid{grid-template-columns:1fr}}
"""


def _fmt(val, digits=2, unit=""):
    if val is None or not isinstance(val, (int, float)):
        return "—"
    return f"{val:.{digits}f}{unit}"


def _clean_model_name(raw: str | None) -> str:
    if not raw:
        return "未知模型"
    return PureWindowsPath(raw).name


def _workload_summary(analysis):
    workload = CpuWorkload(**analysis.get("workload", {}))
    return (f"输入 {workload.prompt} token · 生成 {workload.generation} token · 预填深度 {workload.depth} token"
            f" · Batch {workload.batch} · 微批 {workload.microbatch}")


def render_profiler_markdown(analysis: dict, profile: dict | None = None) -> str:
    """Generate a sanitized Markdown technical report for Phase 2 Profiler analysis."""
    c = analysis["ceiling_comparison"]
    b = analysis["bottleneck"]
    r = analysis["roofline"]
    m = analysis.get("model") or {}
    lines = [
        f"# InferLab 性能分析报告 · {analysis['experiment_id']}",
        "",
        f"- **模型**：`{_clean_model_name(m.get('name'))}` ({m.get('quant_type') or 'GGUF'})",
        f"- **负载** {_workload_summary(analysis)}",
        f"- **硬件微基准**：`{analysis.get('profile_id') or '未运行'}` ({analysis.get('profile_engine') or '—'})",
        f"- **主要瓶颈**：**{b['primary_label']}**",
        "",
        "## 1. 理论性能 vs 实测上限",
        "",
        "| 指标 | 数值 | 说明 |",
        "|---|---:|---|",
        f"| 理论内存带宽 | {_fmt(c.get('theoretical_bw_gbs'), 1, ' GB/s')} | {c.get('memory_formula') or '—'} |",
        f"| 实测持续读带宽 | {_fmt(c.get('measured_bw_gbs'), 2, ' GB/s')} | 理论的 {_fmt(c.get('bw_vs_theoretical_pct'), 1, '%')}（Triad {_fmt(c.get('measured_triad_gbs'), 1, ' GB/s')}） |",
        f"| 模型活跃权重 | {c['active_weight_bytes'] / 2**20:.1f} MiB | {_fmt(c.get('bits_per_weight'), 2, ' bpw')} |",
        f"| 估算生成速度上限 | {_fmt(c.get('estimated_decode_ceiling_tps'), 1, ' t/s')} | 按理论 DDR 估算 {_fmt(c.get('theoretical_decode_ceiling_tps'), 1, ' t/s')} |",
        f"| 实际生成速度 | {_fmt(c.get('actual_decode_tps'), 2, ' t/s')} | @ {c.get('actual_decode_threads') or '—'} 线程（有效带宽 {_fmt(c.get('achieved_decode_bw_gbs'), 2, ' GB/s')}） |",
        f"| 估算上限达成率 | **{_fmt(c.get('decode_ceiling_attainment_pct'), 1, '%')}** | 实际生成速度 ÷ 估算生成速度上限 |",
        f"| 实测 FP32 FMA 峰值 | {_fmt(c.get('peak_compute_gflops'), 1, ' GFLOP/s')} | Roofline 拐点 I* = {_fmt(r.get('ridge_point'), 2, ' FLOP/Byte')} |",
        "",
        "## 2. 瓶颈诊断",
        "",
        f"- **Decode**：{b['decode_diagnosis']}",
        f"- **Prefill**：{b['prefill_diagnosis']}",
    ]
    for ins in b.get("insights") or []:
        lines.append(f"- **[{ins['severity'].upper()}] {ins['title']}**：{ins['detail']}")

    lines.extend([
        "",
        "## 3. Roofline 实测点",
        "",
        "| 阶段 | 线程 | 吞吐 (t/s) | 算术强度 (FLOP/B) | 实测算力 (GFLOP/s) | Roofline 上限 | 利用率 | 有效带宽 (GB/s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pt in r.get("points") or []:
        lines.append(
            f"| {pt['phase']} | {pt['threads']} | {pt['tokens_per_s']:.2f} | {pt['arithmetic_intensity']:.2f} "
            f"| {pt['achieved_gflops']:.2f} | {_fmt(pt.get('roof_gflops'), 2)} | {_fmt(pt.get('efficiency_pct'), 1, '%')} "
            f"| {pt['effective_bw_gbs']:.2f} |"
        )

    lines.extend([
        "",
        "## 4. 多线程扩展效率与 Amdahl 串行比例",
        "",
        "| 阶段 | 线程 | 吞吐 (t/s) | 相对 1T 加速比 | 并行效率 | Amdahl 串行 f | 对应线程读带宽 (GB/s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in (analysis.get("scaling") or {}).get("rows") or []:
        lines.append(
            f"| {row['phase']} | {row['threads']} | {row['tokens_per_s']:.2f} | {_fmt(row.get('speedup_vs_1'), 2, '×')} "
            f"| {_fmt(row.get('parallel_efficiency_pct'), 1, '%')} | {_fmt(row.get('amdahl_serial_fraction'), 3)} "
            f"| {_fmt(row.get('bw_at_threads_gbs'), 2)} |"
        )

    if profile and (profile.get("summary") or {}).get("cache_levels"):
        lines.extend([
            "",
            "## 5. Cache 层级实测（单核绑定 P-Core）",
            "",
            "| 层级 | 顺序读带宽 (GB/s) | 随机指针延迟 (ns) |",
            "|---|---:|---:|",
        ])
        cl = profile["summary"]["cache_levels"]
        for key, label in (("l1", "L1 缓存"), ("l2", "L2 缓存"), ("l3", "L3 共享缓存"), ("dram", "主存 DRAM")):
            stat = cl.get(key) or {}
            lines.append(f"| {label} | {_fmt(stat.get('bw_gbs'), 1)} | {_fmt(stat.get('latency_ns'), 1)} |")

    lines.extend([
        "",
        "## 复现命令",
        "",
        "```powershell",
        "python -m backend.cli profile --mode full",
        f"python -m backend.cli analyze {analysis['experiment_id']}",
        "```",
        "",
    ])
    return "\n".join(lines)


def render_profiler_html(analysis: dict, profile: dict | None = None) -> str:
    """Generate a self-contained, path-sanitized Chinese HTML report for Phase 2 Profiler."""
    c = analysis["ceiling_comparison"]
    b = analysis["bottleneck"]
    r = analysis["roofline"]
    m = analysis.get("model") or {}
    att = c.get("decode_ceiling_attainment_pct")
    bar_w = min(100.0, max(2.0, att)) if att is not None else 0.0

    insights_html = "".join(
        f'<div class="insight {escape(ins["severity"])}"><b>{escape(ins["title"])}</b><p>{escape(ins["detail"])}</p></div>'
        for ins in (b.get("insights") or [])
    )

    roof_rows = "".join(
        f"<tr><td>{escape(pt['phase'])}</td><td>{pt['threads']}</td><td>{pt['tokens_per_s']:.2f}</td>"
        f"<td>{pt['arithmetic_intensity']:.2f}</td><td>{pt['achieved_gflops']:.2f}</td>"
        f"<td>{_fmt(pt.get('roof_gflops'), 2)}</td><td>{_fmt(pt.get('efficiency_pct'), 1, '%')}</td>"
        f"<td>{pt['effective_bw_gbs']:.2f}</td></tr>"
        for pt in (r.get("points") or [])
    )

    scale_rows = "".join(
        f"<tr><td>{escape(row['phase'])}</td><td>{row['threads']}</td><td>{row['tokens_per_s']:.2f}</td>"
        f"<td>{_fmt(row.get('speedup_vs_1'), 2, '×')}</td><td>{_fmt(row.get('parallel_efficiency_pct'), 1, '%')}</td>"
        f"<td>{_fmt(row.get('amdahl_serial_fraction'), 3)}</td><td>{_fmt(row.get('bw_at_threads_gbs'), 2)}</td></tr>"
        for row in ((analysis.get("scaling") or {}).get("rows") or [])
    )

    cache_html = ""
    if profile and (profile.get("summary") or {}).get("cache_levels"):
        cl = profile["summary"]["cache_levels"]
        crows = "".join(
            f"<tr><td>{label}</td><td>{_fmt((cl.get(k) or {}).get('bw_gbs'), 1, ' GB/s')}</td>"
            f"<td>{_fmt((cl.get(k) or {}).get('latency_ns'), 1, ' ns')}</td></tr>"
            for k, label in (("l1", "L1 缓存"), ("l2", "L2 缓存"), ("l3", "L3 共享缓存"), ("dram", "主存 DRAM"))
        )
        cache_html = f"""<section><h2>Cache 层级实测</h2>
        <table><thead><tr><th>层级</th><th>顺序读带宽</th><th>随机指针追踪延迟</th></tr></thead>
        <tbody>{crows}</tbody></table></section>"""

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>InferLab · 性能分析报告 · {escape(analysis['experiment_id'])}</title>
<style>{_STYLE}</style></head>
<body><main>
<header><strong>Infer<span>Lab</span></strong><span>Phase 2 Profiler · {escape(analysis['experiment_id'])}</span></header>
<h1>性能分析与 Roofline 诊断报告</h1>
<p>{_workload_summary(analysis)}</p>
<p>模型：{escape(_clean_model_name(m.get('name')))} · {escape(str(m.get('quant_type') or 'GGUF'))} · 微基准：{escape(str(analysis.get('profile_id') or '未运行'))}</p>
<section class="grid">
  <div class="card">
    <div class="row"><h2>瓶颈识别</h2><span class="badge">{escape(b['primary_label'])}</span></div>
    <p><b>Decode：</b>{escape(b['decode_diagnosis'])}</p>
    <p><b>Prefill：</b>{escape(b['prefill_diagnosis'])}</p>
    {insights_html}
  </div>
  <div class="card">
    <h2>理论性能 vs 实测上限</h2>
    <dl>
      <dt>理论内存带宽</dt><dd>{_fmt(c.get('theoretical_bw_gbs'), 1, ' GB/s')}</dd>
      <dt>实测持续读带宽</dt><dd>{_fmt(c.get('measured_bw_gbs'), 2, ' GB/s')}（理论 {_fmt(c.get('bw_vs_theoretical_pct'), 1, '%')}）</dd>
      <dt>模型活跃权重</dt><dd>{c['active_weight_bytes'] / 2**20:.1f} MiB（{_fmt(c.get('bits_per_weight'), 2, ' bpw')}）</dd>
      <dt>估算生成速度上限</dt><dd>{_fmt(c.get('estimated_decode_ceiling_tps'), 1, ' t/s')}</dd>
      <dt>实际生成速度</dt><dd>{_fmt(c.get('actual_decode_tps'), 2, ' t/s')} @ {escape(str(c.get('actual_decode_threads') or '—'))}T</dd>
      <dt>Roofline 拐点 I*</dt><dd>{_fmt(r.get('ridge_point'), 2, ' FLOP/Byte')}（FP32 {_fmt(c.get('peak_compute_gflops'), 1, ' GFLOP/s')}）</dd>
    </dl>
    <div style="margin-top:14px">
      <div class="row"><span>当前达到估算上限</span><strong>{_fmt(att, 1, '%')}</strong></div>
      <div class="track"><i style="width:{bar_w:.1f}%"></i></div>
    </div>
  </div>
</section>
<section><h2>Roofline 实测点明细</h2>
<table><thead><tr><th>阶段</th><th>线程</th><th>吞吐 (t/s)</th><th>算术强度</th><th>实测 GFLOP/s</th><th>上限 GFLOP/s</th><th>利用率</th><th>有效带宽 (GB/s)</th></tr></thead>
<tbody>{roof_rows}</tbody></table></section>
<section><h2>多线程扩展效率与带宽对照</h2>
<table><thead><tr><th>阶段</th><th>线程</th><th>吞吐 (t/s)</th><th>加速比</th><th>并行效率</th><th>Amdahl 串行 f</th><th>实测读带宽 (GB/s)</th></tr></thead>
<tbody>{scale_rows}</tbody></table></section>
{cache_html}
<section><h2>复现命令</h2>
<pre>python -m backend.cli profile --mode full
python -m backend.cli analyze {escape(analysis['experiment_id'])}</pre></section>
<footer><span>InferLab · 本地 AI 性能实验平台</span><span>Phase 2 Profiler</span></footer>
</main></body></html>"""


def render_optimization_markdown(record: dict) -> str:
    """Generate a sanitized Markdown report for a Phase 3 Tuning / Optimization run."""
    from .optimizer import recommended_flags

    s = record.get("settings") or {}
    res = record.get("result") or {}
    models = record.get("models") or {}
    cands = record.get("candidates") or []
    winner = next((c for c in cands if c["id"] == res.get("winner")), None)
    base = cands[0] if cands else None
    flags = recommended_flags(record) or {}
    obj = s.get("objective", "decode")
    unit = "组/s" if obj == "balanced" else "t/s"
    strategy = s.get("strategy", "screen")

    def cfg_text(c):
        if not c:
            return "—"
        cfg = c["config"]
        q = (models.get(cfg["model"]) or {}).get("quant_type") or _clean_model_name(cfg["model"])
        return f"{q} · {cfg['threads']}T · GPU {cfg['gpu_layers']} 层 · 批 {cfg['batch']} · KV {cfg['kv_cache'].upper()}"

    workload_bits = [
        f"输入 {s.get('prompt', 512)} token",
        f"生成 {s.get('generation', 128)} token",
        f"预填深度 {s.get('depth', 0)} token",
    ]
    if s.get("ubatch") is not None:
        workload_bits.append(f"微批 {s['ubatch']}")
    lines = [
        f"# InferLab 自动调优报告 · {record['id']}",
        "",
        f"- **状态**：{record.get('status')} · **策略**：`{strategy}` · **优化目标**：`{obj}` ({unit})",
        f"- **推理负载**：{' · '.join(workload_bits)}",
        f"- **组合空间**：{record.get('space')} 组 · **初筛**：{len(cands)} 组 · **独立复测**：{s.get('repeats')} 轮（ABBA 交替）",
        f"- **推荐配置**：**{winner['id']}**（{cfg_text(winner)}）" if winner else "- **推荐配置**：无合格配置",
        f"- **相对基线（C01）提升**：**{_fmt(res.get('gain_pct'), 1, '%')}**",
        "",
    ]
    if winner and winner.get("validation"):
        wv = winner["validation"]
        bv = (base.get("validation") or {}) if base else {}
        lines.extend([
            "## 1. 最优配置 vs 基线（独立复测中位数）",
            "",
            "| 指标 | 基线 C01 | 推荐配置 " + winner["id"] + " |",
            "|---|---:|---:|",
            f"| 配置 | {cfg_text(base)} | **{cfg_text(winner)}** |",
            f"| 输入处理 Prefill (t/s) | {_fmt(bv.get('prefill'), 2)} | **{_fmt(wv.get('prefill'), 2)}** |",
            f"| 文本生成 Decode (t/s) | {_fmt(bv.get('decode'), 2)} | **{_fmt(wv.get('decode'), 2)}** |",
            f"| 目标得分 ({unit}) | {_fmt(bv.get('score'), 2)} | **{_fmt(wv.get('score'), 2)}** [{_fmt(wv.get('low'), 2)}–{_fmt(wv.get('high'), 2)}] |",
            f"| 峰值常驻内存 (MiB) | {_fmt(bv.get('peak_mib'), 1)} | **{_fmt(wv.get('peak_mib'), 1)}** |",
            "",
        ])
    if res.get("overlaps"):
        lines.append(f"> 注意：推荐配置与 {', '.join(res['overlaps'])} 的复测范围存在重叠，建议增加复测轮次确认。")
        lines.append("")

    if flags:
        lines.extend([
            "## 2. 可直接复用的推理参数",
            "",
            "```powershell",
            f"# llama-cli / llama-server 参数",
            flags.get("llama_server_flags", ""),
            f"# llama-bench 复测命令",
            flags.get("llama_bench_cmd", ""),
            "```",
            "",
        ])

    lines.extend([
        "## 3. 全部候选配置实测明细",
        "",
        f"| 编号 | 量化 | 线程 | GPU层 | 批大小 | KV | 初筛 ({unit}) | 复测中位数 ({unit}) | 峰值 RSS (MiB) | 状态 |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---|",
    ])
    for c in cands:
        cfg = c["config"]
        q = (models.get(cfg["model"]) or {}).get("quant_type") or "GGUF"
        sc = c.get("screen") or {}
        va = c.get("validation") or {}
        st = "复测通过" if va.get("eligible") else (va.get("reason") or (sc.get("reason") if sc and not sc.get("eligible") else "仅初筛"))
        lines.append(
            f"| {c['id']} | {q} | {cfg['threads']} | {cfg['gpu_layers']} | {cfg['batch']} | {cfg['kv_cache']} "
            f"| {_fmt(sc.get('score'), 2)} | {_fmt(va.get('score'), 2)} | {_fmt(va.get('peak_mib') or sc.get('peak_mib'), 1)} | {st} |"
        )
    lines.extend([
        "",
        "## 复现命令",
        "",
        "```powershell",
        f"python -m backend.cli replay {record['id']}",
        "```",
        "",
    ])
    return "\n".join(lines)


def render_optimization_html(record: dict) -> str:
    """Generate a self-contained printable Chinese HTML report for a Tuning study."""
    from .optimizer import recommended_flags

    s = record.get("settings") or {}
    res = record.get("result") or {}
    models = record.get("models") or {}
    cands = record.get("candidates") or []
    winner = next((c for c in cands if c["id"] == res.get("winner")), None)
    base = cands[0] if cands else None
    flags = recommended_flags(record) or {}
    obj = s.get("objective", "decode")
    unit = "组/s" if obj == "balanced" else "t/s"
    started = record.get("started") or ""
    try:
        started = datetime.fromisoformat(started).isoformat(sep=" ", timespec="seconds")
    except ValueError:
        pass
    gain = res.get("gain_pct")
    badge_cls = "good" if (isinstance(gain, (int, float)) and gain > 0) else ""

    def cfg_desc(c):
        if not c:
            return "—"
        cfg = c["config"]
        q = (models.get(cfg["model"]) or {}).get("quant_type") or _clean_model_name(cfg["model"])
        return f"{q} · {cfg['threads']} 线程 · GPU {cfg['gpu_layers']} 层 · 批 {cfg['batch']} · KV {cfg['kv_cache'].upper()}"

    rows_html = []
    for c in cands:
        cfg = c["config"]
        q = (models.get(cfg["model"]) or {}).get("quant_type") or "GGUF"
        sc = c.get("screen") or {}
        va = c.get("validation") or {}
        st = "复测通过" if va.get("eligible") else (va.get("reason") or (sc.get("reason") if sc and not sc.get("eligible") else "仅初筛"))
        rows_html.append(
            f"<tr><td>{escape(c['id'])}</td><td>{escape(str(q))}</td><td>{cfg['threads']}</td>"
            f"<td>{cfg['gpu_layers']}</td><td>{cfg['batch']}</td><td>{escape(cfg['kv_cache'].upper())}</td>"
            f"<td>{_fmt(sc.get('score'), 2)}</td><td><b>{_fmt(va.get('score'), 2)}</b></td>"
            f"<td>{_fmt(va.get('peak_mib') or sc.get('peak_mib'), 1)}</td><td>{escape(str(st))}</td></tr>"
        )

    wv = (winner.get("validation") or {}) if winner else {}
    bv = (base.get("validation") or {}) if base else {}
    overlap_note = (
        f'<div class="insight warn"><b>复测范围重叠提示</b><p>推荐配置与 {escape("、".join(res["overlaps"]))} 存在波动重叠，建议增加复测次数。</p></div>'
        if res.get("overlaps") else ""
    )

    workload_line = (
        f"输入 {s.get('prompt', 512)} / 生成 {s.get('generation', 128)} token · 预填深度 {s.get('depth', 0)}"
        + (f" · 微批 {s['ubatch']}" if s.get("ubatch") is not None else "")
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>InferLab · 自动调优报告 · {escape(record['id'])}</title>
<style>{_STYLE}</style></head>
<body><main>
<header><strong>Infer<span>Lab</span></strong><span>Phase 3 Optimizer · {escape(record['id'])} · {escape(started)}</span></header>
<div class="row"><h1>自动调优实验报告</h1><span class="badge {badge_cls}">相对基线提升 {_fmt(gain, 1, '%')}</span></div>
<p>策略：{escape(str(s.get('strategy', 'screen')))} · 目标：{escape(obj)} ({unit}) · 空间 {record.get('space')} 组 · 初筛 {len(cands)} 组 · 独立复测 {s.get('repeats')} 轮 · {escape(workload_line)}</p>
<section class="grid">
  <div class="card">
    <h2>推荐最优配置 {escape(winner['id']) if winner else ''}</h2>
    <p><b>{escape(cfg_desc(winner))}</b></p>
    <dl style="margin-top:12px">
      <dt>基线配置 (C01)</dt><dd>{escape(cfg_desc(base))}</dd>
      <dt>输入处理 (Prefill)</dt><dd>{_fmt(bv.get('prefill'), 2)} → {_fmt(wv.get('prefill'), 2, ' t/s')}</dd>
      <dt>文本生成 (Decode)</dt><dd>{_fmt(bv.get('decode'), 2)} → {_fmt(wv.get('decode'), 2, ' t/s')}</dd>
      <dt>峰值内存 (RSS)</dt><dd>{_fmt(bv.get('peak_mib'), 1)} → {_fmt(wv.get('peak_mib'), 1, ' MiB')}</dd>
    </dl>
    {overlap_note}
  </div>
  <div class="card">
    <h2>可复用推理参数与复现</h2>
    <pre>{escape(flags.get('llama_server_flags', '无合格配置'))}</pre>
    <pre>{escape(flags.get('llama_bench_cmd', ''))}</pre>
    <pre>python -m backend.cli replay {escape(record['id'])}</pre>
  </div>
</section>
<section><h2>全部候选配置实测对比</h2>
<table><thead><tr><th>编号</th><th>量化</th><th>线程</th><th>GPU层</th><th>批大小</th><th>KV</th><th>初筛 ({unit})</th><th>复测 ({unit})</th><th>RSS (MiB)</th><th>状态</th></tr></thead>
<tbody>{"".join(rows_html)}</tbody></table></section>
<footer><span>InferLab · 本地 AI 性能实验平台</span><span>Phase 3 Auto Optimizer</span></footer>
</main></body></html>"""
