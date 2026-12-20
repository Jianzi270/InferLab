"""Sanitized offline HTML & Markdown report generators for GPU & Hybrid Profiler runs."""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import PureWindowsPath

from .profiler_export import _STYLE

_KIND_TITLES = {
    "single": "GPU 单卡性能分析报告",
    "standard": "E002 · GPU 单卡推理报告",
    "hybrid": "CPU + GPU 混合推理分析报告",
    "load": "GPU 并发压测分析报告",
    "multi": "多卡 GPU 扩展分析报告",
}

_CONF_LABELS = {"high": "高可信", "medium": "中可信", "low": "低可信"}
_STATUS_LABELS = {
    "primary": "主瓶颈",
    "secondary": "次要因素",
    "clear": "正常",
    "unmeasured": "未测量",
}


def _fmt(val, digits=2, unit=""):
    if val is None or not isinstance(val, (int, float)):
        return "—"
    return f"{val:.{digits}f}{unit}"


def _clean_model(raw: str | None) -> str:
    return PureWindowsPath(raw).name if raw else "未知模型"


def _workload(run: dict) -> str:
    config = run.get("config") or {}
    kind = run.get("kind")
    batch = config.get("batch") or next((r["batch"] for r in run.get("rows", []) if r.get("batch")), 512)
    if kind == "single":
        batch = "按档位"
    ubatch = config.get("ubatch") or ("自动" if kind == "single" else min(batch, 512))
    kv = str(config.get("kv_cache") or "f16").upper()
    if kind == "load":
        prompt = config.get("prompt") or "内置短文本"
        text = (f"每路窗口 {config.get('context', 512)} · 输入 {prompt} · 生成 {config.get('generation', 32)}"
                f" · {config.get('repeats', 3)} 轮")
    else:
        text = (f"输入 {config.get('prompt') or run.get('prompt_tokens') or 512}"
                f" · 生成 {config.get('generation') or run.get('generated_tokens') or 128}"
                f" · 预填深度 {config.get('depth', 0)}")
        if kind == "standard":
            text += f" · {run.get('repeats') or config.get('repeats') or 5} 次中位数"
    return f"{text} · Batch / 微批 {batch} / {ubatch} · KV {kv}"


def render_gpu_markdown(run: dict, analysis: dict, profile: dict | None = None) -> str:
    """Generate a path-sanitized Markdown technical report for a GPU/Hybrid run."""
    kind = run.get("kind") or "single"
    title = _KIND_TITLES.get(kind, "GPU 性能分析报告")
    dev_name = run.get("device_name") or "未知 GPU"
    model = _clean_model(run.get("model"))
    lines = [
        f"# InferLab {title} · {run.get('id', '')}",
        "",
        f"- **设备**：`{dev_name}` ({run.get('backend') or '—'})",
        f"- **模型**：`{model}`",
        f"- **测试参数**：{_workload(run)}",
        f"- **硬件快照**：`{profile['id']}` ({profile.get('engine')}, {profile.get('mode')})" if profile else "- **硬件快照**：未关联",
        f"- **时间**：{run.get('started') or '—'}",
        "",
    ]

    if kind in ("single", "standard"):
        bn = analysis.get("bottleneck") or {}
        lines.extend([
            f"## 1. GPU 性能瓶颈诊断（主瓶颈：**{bn.get('primary_label') or '—'}** · {_CONF_LABELS.get(bn.get('primary_confidence'), '—')}）",
            "",
            f"- **Decode**：{bn.get('decode_diagnosis') or '—'}",
            f"- **Prefill**：{bn.get('prefill_diagnosis') or '—'}",
            "",
            "| 瓶颈维度 | 状态 | 可信度 | 证据 |",
            "|---|---|---|---|",
        ])
        for dim in bn.get("dimensions") or []:
            lines.append(
                f"| {dim['label']} | {_STATUS_LABELS.get(dim['status'], dim['status'])} "
                f"| {_CONF_LABELS.get(dim['confidence'], dim['confidence'])} | {dim['evidence']} |"
            )

        best = analysis.get("best") or {}
        s = (profile or {}).get("summary") or {}
        lines.extend([
            "",
            "## 2. 理论上限 vs 实测性能",
            "",
            "| 指标 | 数值 |",
            "|---|---:|",
            f"| 理论显存带宽 | {_fmt(analysis.get('theoretical_bw_gbs'), 1, ' GB/s')} |",
            f"| 实测显存持续读带宽 | {_fmt(s.get('measured_read_gbs'), 1, ' GB/s')} |",
            f"| 模型活跃权重 | {analysis['active_weight_bytes'] / 2**20:.1f} MiB |",
            f"| 估算生成上限（按实测带宽） | {_fmt(analysis.get('estimated_tps'), 2, ' t/s')} |",
            f"| 实测生成速度（Batch {best.get('batch') or '—'}） | **{_fmt(analysis.get('actual_tps'), 2, ' t/s')}** |",
            f"| 估算上限达成率 | **{_fmt(analysis.get('attainment_pct'), 1, '%')}** |",
            f"| 等效显存带宽 | {_fmt(analysis.get('effective_bw_gbs'), 1, ' GB/s')} |",
            f"| 整卡峰值显存 / 平均功耗 | {_fmt(best.get('peak_mib'), 0, ' MiB')} / {_fmt(best.get('avg_power_w'), 1, ' W')} |",
            "",
            "## 3. Batch 扫描与 Roofline 工作点",
            "",
            "| Batch | Prefill (t/s) | Decode (t/s) | 显存峰值 (MiB) | 平均功耗 (W) | 能效 (Token/J) |",
            "|---:|---:|---:|---:|---:|---:|",
        ])
        for r in run.get("rows") or []:
            if r.get("error"):
                lines.append(f"| {r.get('batch')} | 失败 | {r['error']} | — | — | — |")
            else:
                lines.append(
                    f"| {r.get('batch')} | {_fmt(r.get('prefill'), 1)} | {_fmt(r.get('decode'), 2)} "
                    f"| {_fmt(r.get('peak_mib'), 0)} | {_fmt(r.get('avg_power_w'), 1)} | {_fmt(r.get('tokens_per_j'), 3)} |"
                )

    elif kind == "hybrid":
        opt = analysis.get("optimal") or {}
        ratio = analysis.get("vram_to_pcie_ratio")
        ratio_str = f"{ratio:.1f}×" if ratio else "—"
        lines.extend([
            "## 1. 混合推理分析摘要",
            "",
            f"- **推荐卸载层数**：{opt.get('offloaded') if opt else '—'} / {opt.get('total_layers') or '—'} 层（Decode {_fmt(opt.get('decode'), 2, ' t/s')}）",
            f"- **最大安全卸载层数**：{analysis.get('max_safe_layers') if analysis.get('max_safe_layers') is not None else '—'} 层",
            f"- **显存 / PCIe 带宽比**：{ratio_str}",
            "",
            "| 请求层数 | 实际卸载 | GPU 权重占比 | 生成 (t/s) | 输入 (t/s) | 相对 CPU 加速 | 显存峰值 (MiB) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in analysis.get("rows") or []:
            if r.get("error"):
                lines.append(f"| {r.get('layers')} | 失败 | — | {r['error']} | — | — | — |")
            else:
                off = f"{r.get('offloaded')}/{r.get('total_layers')}" if r.get("total_layers") else str(r.get("offloaded"))
                lines.append(
                    f"| {r.get('layers')} | {off} | {_fmt(r.get('gpu_weight_pct'), 1, '%')} "
                    f"| {_fmt(r.get('decode'), 2)} | {_fmt(r.get('prefill'), 1)} "
                    f"| {_fmt(r.get('speedup_vs_cpu'), 2, '×')} | {_fmt(r.get('peak_mib'), 0)} |"
                )

    elif kind == "load":
        lines.extend([
            "## 1. 并发压测结果",
            "",
            "| 并发数 | 总吞吐 (t/s) | 人均 (t/s) | TTFT (ms) | ITL (ms) | P95 (ms) | P99 (ms) | 显存峰值 (MiB) | 平均功耗 (W) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in run.get("rows") or []:
            if r.get("error"):
                lines.append(f"| {r.get('concurrency')} | 失败 | {r['error']} | — | — | — | — | — | — |")
            else:
                per_u = (r["decode"] / r["concurrency"]) if (r.get("decode") and r.get("concurrency")) else None
                lines.append(
                    f"| {r.get('concurrency')} | {_fmt(r.get('decode'), 2)} | {_fmt(per_u, 2)} "
                    f"| {_fmt(r.get('ttft_ms'), 1)} | {_fmt(r.get('itl_ms'), 1)} "
                    f"| {_fmt(r.get('p95_ms'), 0)} | {_fmt(r.get('p99_ms'), 0)} "
                    f"| {_fmt(r.get('peak_mib'), 0)} | {_fmt(r.get('avg_power_w'), 1)} |"
                )
    else:
        lines.extend([
            "## 1. 多卡扩展结果",
            "",
            "| 卡数 | 生成 (t/s) | 输入 (t/s) | 显存峰值 (MiB) | 平均功耗 (W) |",
            "|---:|---:|---:|---:|---:|",
        ])
        for r in run.get("rows") or []:
            lines.append(
                f"| {len(r.get('devices') or [])} | {_fmt(r.get('decode'), 2)} | {_fmt(r.get('prefill'), 1)} "
                f"| {_fmt(r.get('peak_mib'), 0)} | {_fmt(r.get('avg_power_w'), 1)} |"
            )

    if profile:
        dev = profile.get("device") or {}
        s = profile.get("summary") or {}
        pci = profile.get("pcie") or {}
        lines.extend([
            "",
            "## 硬件微基准快照",
            "",
            f"- **架构 / SM / 核心**：{dev.get('architecture') or '—'} (SM {dev.get('compute_capability') or '—'}) · "
            f"{dev.get('sm_count') or '—'} SM · {dev.get('cuda_cores') or '—'} CUDA · {dev.get('tensor_cores') or '—'} Tensor",
            f"- **显存带宽**：Read {_fmt(s.get('measured_read_gbs'), 1, ' GB/s')} / Write {_fmt(s.get('measured_write_gbs'), 1, ' GB/s')} / "
            f"Copy {_fmt(s.get('measured_copy_gbs'), 1, ' GB/s')} / Triad {_fmt(s.get('measured_triad_gbs'), 1, ' GB/s')}",
            f"- **多精度峰值**：FP32 {_fmt(s.get('peak_fp32_tflops'), 2, ' TFLOP/s')} · TF32 {_fmt(s.get('peak_tf32_tflops'), 2, ' TFLOP/s')} · "
            f"FP16 {_fmt(s.get('peak_fp16_tflops'), 2, ' TFLOP/s')} · BF16 {_fmt(s.get('peak_bf16_tflops'), 2, ' TFLOP/s')} · "
            f"INT8 {_fmt(s.get('peak_int8_tops'), 2, ' TOPS')}",
            f"- **PCIe 传输**：H2D {_fmt(pci.get('h2d_gbs'), 2, ' GB/s')} ({_fmt(pci.get('h2d_us'), 1, ' μs')}) · "
            f"D2H {_fmt(pci.get('d2h_gbs'), 2, ' GB/s')} ({_fmt(pci.get('d2h_us'), 1, ' μs')}) · 双向 {_fmt(pci.get('bidirectional_gbs'), 2, ' GB/s')}",
            "",
        ])

    lines.extend([
        "## 复现命令",
        "",
        "```bash",
        "python -m backend.cli gpu probe --mode full",
        f"python -m backend.cli gpu analyze {run.get('id', '')}",
        "```",
        "",
    ])
    return "\n".join(lines)


def render_gpu_html(run: dict, analysis: dict, profile: dict | None = None) -> str:
    """Generate a self-contained, strict-CSP, path-sanitized Chinese HTML report for GPU runs."""
    kind = run.get("kind") or "single"
    title = _KIND_TITLES.get(kind, "GPU 性能分析报告")
    dev_name = escape(str(run.get("device_name") or "未知 GPU"))
    model = escape(_clean_model(run.get("model")))
    started = run.get("started") or ""
    try:
        started = datetime.fromisoformat(started).isoformat(sep=" ", timespec="seconds")
    except ValueError:
        pass

    sections: list[str] = []

    if kind in ("single", "standard"):
        bn = analysis.get("bottleneck") or {}
        best = analysis.get("best") or {}
        s = (profile or {}).get("summary") or {}
        att = analysis.get("attainment_pct")
        att_bar = (
            f'<div class="track"><i style="width:{min(100.0, max(0.0, att)):.1f}%"></i></div>'
            if isinstance(att, (int, float)) else ""
        )
        dim_rows = "".join(
            f"<tr><td>{escape(d['label'])}</td><td>{escape(_STATUS_LABELS.get(d['status'], d['status']))}</td>"
            f"<td>{escape(_CONF_LABELS.get(d['confidence'], d['confidence']))}</td>"
            f"<td style='text-align:left'>{escape(d['evidence'])}</td></tr>"
            for d in (bn.get("dimensions") or [])
        )
        sections.append(
            f"""<section class="grid">
  <div class="card">
    <h2>理论上限 vs 实测性能</h2>
    <dl>
      <dt>理论显存带宽</dt><dd>{_fmt(analysis.get('theoretical_bw_gbs'), 1, ' GB/s')}</dd>
      <dt>实测显存读带宽</dt><dd>{_fmt(s.get('measured_read_gbs'), 1, ' GB/s')}</dd>
      <dt>模型活跃权重</dt><dd>{analysis['active_weight_bytes'] / 2**20:.1f} MiB</dd>
      <dt>估算生成上限</dt><dd>{_fmt(analysis.get('estimated_tps'), 2, ' t/s')}</dd>
      <dt>实测生成速度</dt><dd>{_fmt(analysis.get('actual_tps'), 2, ' t/s')}（等效 {_fmt(analysis.get('effective_bw_gbs'), 1, ' GB/s')}）</dd>
      <dt>估算上限达成率</dt><dd>{_fmt(att, 1, '%')}</dd>
    </dl>
    {att_bar}
  </div>
  <div class="card">
    <h2>主瓶颈诊断</h2>
    <p><span class="badge warn">{escape(bn.get('primary_label') or '—')}</span>
       <span class="badge">{escape(_CONF_LABELS.get(bn.get('primary_confidence'), '—'))}</span></p>
    <p><strong>Decode：</strong>{escape(bn.get('decode_diagnosis') or '—')}</p>
    <p><strong>Prefill：</strong>{escape(bn.get('prefill_diagnosis') or '—')}</p>
    <p>{escape(bn.get('primary_evidence') or '')}</p>
    <p><strong>建议：</strong>{escape(bn.get('primary_recommendation') or '')}</p>
  </div>
</section>
<section class="card">
  <h2>8 维度 GPU 瓶颈检查矩阵</h2>
  <table><thead><tr><th>维度</th><th>状态</th><th>可信度</th><th style="text-align:left">证据</th></tr></thead>
  <tbody>{dim_rows}</tbody></table>
</section>"""
        )
        batch_rows = "".join(
            f"<tr><td>Batch {r.get('batch')}</td><td>{_fmt(r.get('prefill'), 1)}</td><td>{_fmt(r.get('decode'), 2)}</td>"
            f"<td>{_fmt(r.get('peak_mib'), 0)}</td><td>{_fmt(r.get('avg_power_w'), 1)}</td><td>{_fmt(r.get('tokens_per_j'), 3)}</td></tr>"
            if not r.get("error") else f"<tr><td>Batch {r.get('batch')}</td><td colspan='5'>{escape(str(r['error']))}</td></tr>"
            for r in (run.get("rows") or [])
        )
        sections.append(
            f"""<section class="card"><h2>Batch 扫描结果</h2>
  <table><thead><tr><th>档位</th><th>Prefill (t/s)</th><th>Decode (t/s)</th><th>显存峰值 (MiB)</th><th>平均功耗 (W)</th><th>能效 (Token/J)</th></tr></thead>
  <tbody>{batch_rows}</tbody></table></section>"""
        )

    elif kind == "hybrid":
        rows_html = "".join(
            f"<tr><td>{r.get('layers')}</td><td>{r.get('offloaded')}/{r.get('total_layers') or '—'}</td>"
            f"<td>{_fmt(r.get('gpu_weight_pct'), 1, '%')}</td><td>{_fmt(r.get('decode'), 2)}</td>"
            f"<td>{_fmt(r.get('prefill'), 1)}</td><td>{_fmt(r.get('speedup_vs_cpu'), 2, '×')}</td>"
            f"<td>{_fmt(r.get('peak_mib'), 0)}</td></tr>"
            if not r.get("error") else f"<tr><td>{r.get('layers')}</td><td colspan='6'>{escape(str(r['error']))}</td></tr>"
            for r in (analysis.get("rows") or [])
        )
        ins_html = "".join(
            f'<div class="insight {escape(i["severity"])}"><strong>{escape(i["title"])}</strong><p>{escape(i["detail"])}</p></div>'
            for i in (analysis.get("insights") or [])
        )
        sections.append(
            f"""<section class="card"><h2>混合推理诊断</h2>{ins_html}</section>
<section class="card"><h2>卸载层数扫描表</h2>
  <table><thead><tr><th>请求层</th><th>实际卸载</th><th>GPU 权重</th><th>生成 (t/s)</th><th>输入 (t/s)</th><th>相对 CPU</th><th>显存峰值 (MiB)</th></tr></thead>
  <tbody>{rows_html}</tbody></table></section>"""
        )

    elif kind == "load":
        rows_html = "".join(
            f"<tr><td>{r.get('concurrency')} 并发</td><td>{_fmt(r.get('decode'), 2)}</td>"
            f"<td>{_fmt(r['decode'] / r['concurrency'] if r.get('decode') and r.get('concurrency') else None, 2)}</td>"
            f"<td>{_fmt(r.get('ttft_ms'), 1)}</td><td>{_fmt(r.get('itl_ms'), 1)}</td>"
            f"<td>{_fmt(r.get('p95_ms'), 0)}</td><td>{_fmt(r.get('p99_ms'), 0)}</td><td>{_fmt(r.get('peak_mib'), 0)}</td></tr>"
            if not r.get("error") else f"<tr><td>{r.get('concurrency')} 并发</td><td colspan='7'>{escape(str(r['error']))}</td></tr>"
            for r in (run.get("rows") or [])
        )
        ins_html = "".join(
            f'<div class="insight {escape(i["severity"])}"><strong>{escape(i["title"])}</strong><p>{escape(i["detail"])}</p></div>'
            for i in (analysis.get("insights") or [])
        )
        sections.append(
            f"""<section class="card"><h2>并发扩展诊断</h2>{ins_html}</section>
<section class="card"><h2>并发压测结果</h2>
  <table><thead><tr><th>并发</th><th>总吞吐 (t/s)</th><th>人均 (t/s)</th><th>TTFT (ms)</th><th>ITL (ms)</th><th>P95 (ms)</th><th>P99 (ms)</th><th>显存峰值 (MiB)</th></tr></thead>
  <tbody>{rows_html}</tbody></table></section>"""
        )

    if profile:
        dev = profile.get("device") or {}
        s = profile.get("summary") or {}
        pci = profile.get("pcie") or {}
        sections.append(
            f"""<section class="card"><h2>CUDA 硬件微基准快照（{escape(profile['id'])}）</h2>
  <dl>
    <dt>架构 / 计算能力</dt><dd>{escape(str(dev.get('architecture') or '—'))} · SM {escape(str(dev.get('compute_capability') or '—'))}</dd>
    <dt>SM / CUDA / Tensor</dt><dd>{dev.get('sm_count') or '—'} SM · {dev.get('cuda_cores') or '—'} CUDA · {dev.get('tensor_cores') or '—'} Tensor</dd>
    <dt>显存带宽 (Read/Triad)</dt><dd>{_fmt(s.get('measured_read_gbs'), 1, ' GB/s')} / {_fmt(s.get('measured_triad_gbs'), 1, ' GB/s')}（理论 {_fmt(s.get('theoretical_bw_gbs'), 1, ' GB/s')}）</dd>
    <dt>多精度峰值</dt><dd>FP32 {_fmt(s.get('peak_fp32_tflops'), 2)} · TF32 {_fmt(s.get('peak_tf32_tflops'), 2)} · FP16 {_fmt(s.get('peak_fp16_tflops'), 2)} · BF16 {_fmt(s.get('peak_bf16_tflops'), 2)} TFLOP/s · INT8 {_fmt(s.get('peak_int8_tops'), 2)} TOPS</dd>
    <dt>PCIe 传输</dt><dd>H2D {_fmt(pci.get('h2d_gbs'), 2, ' GB/s')} · D2H {_fmt(pci.get('d2h_gbs'), 2, ' GB/s')} · 双向 {_fmt(pci.get('bidirectional_gbs'), 2, ' GB/s')}</dd>
  </dl></section>"""
        )

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>InferLab · {escape(title)} · {escape(str(run.get('id', '')))}</title>
<style>{_STYLE}</style></head>
<body><main>
<header><strong>Infer<span>Lab</span></strong><span>{escape(str(run.get('id', '')))} · {escape(started)}</span></header>
<h1>{escape(title)}</h1>
<p>{dev_name} · {escape(str(run.get('backend') or '—'))} · {model}</p>
<p>{escape(_workload(run))}</p>
{"".join(sections)}
<footer><span>InferLab · GPU 性能分析平台</span><span>脱敏离线报告</span></footer>
</main></body></html>"""
