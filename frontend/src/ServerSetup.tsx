import { useEffect, useState } from 'react'
import {
  CheckCircle2,
  Copy,
  Download,
  ExternalLink,
  Play,
  RefreshCw,
  Rocket,
  Server,
  SlidersHorizontal,
  Square,
  Terminal,
  Trophy,
  X,
} from 'lucide-react'
import {
  api,
  date,
  states,
  type AutopilotRecord,
  type AutopilotSummary,
  type DownloadTask,
  type PresetCandidate,
  type RecommendationPlan,
} from './api'
import { caches, type KV } from './tuning'
import './server-setup.css'

const MIRRORS = [
  ['auto', '自动镜像 (HF-Mirror → HF)'],
  ['hf-mirror', 'HF-Mirror 国内加速'],
  ['huggingface', 'HuggingFace 官方'],
  ['modelscope', 'ModelScope 魔搭'],
] as const

function fmtMib(v: number | null | undefined) {
  if (v == null) return '—'
  return v >= 1024 ? (v / 1024).toFixed(2) + ' GiB' : v.toFixed(0) + ' MiB'
}

export function ServerSetup({
  blocked,
  activeId,
  refreshState,
}: {
  blocked: boolean
  activeId?: string | null
  refreshState: () => void
}) {
  const [device, setDevice] = useState('auto')
  const [mirror, setMirror] = useState('auto')
  const [includeSmoke, setIncludeSmoke] = useState(true)
  const [runProfile, setRunProfile] = useState(false)
  const [autoPublish, setAutoPublish] = useState(true)
  const [showParams, setShowParams] = useState(false)
  const [promptInput, setPromptInput] = useState('')
  const [genInput, setGenInput] = useState('')
  const [threadsInput, setThreadsInput] = useState('')
  const [repeats, setRepeats] = useState(3)
  const [batch, setBatch] = useState(512)
  const [ubatchInput, setUbatchInput] = useState('')
  const [kvCache, setKvCache] = useState<KV>('f16')

  const [plan, setPlan] = useState<RecommendationPlan>()
  const [downloads, setDownloads] = useState<DownloadTask[]>([])
  const [history, setHistory] = useState<AutopilotSummary[]>([])
  const [runId, setRunId] = useState(activeId || '')
  const [record, setRecord] = useState<AutopilotRecord>()
  const [loading, setLoading] = useState(true)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState('')
  const [copied, setCopied] = useState('')

  const optInt = (raw: string) => (raw.trim() === '' ? null : Number(raw))
  const promptVal = optInt(promptInput)
  const genVal = optInt(genInput)
  const threadsVal = optInt(threadsInput)
  const ubatchVal = optInt(ubatchInput)
  const maxThreads = plan?.hardware_profile.logical_threads || 512
  const paramError =
    promptVal !== null && (!Number.isInteger(promptVal) || promptVal < 1 || promptVal > 131072)
      ? '输入长度应为 1–131072 之间的整数，或留空自动推荐。'
      : genVal !== null && (!Number.isInteger(genVal) || genVal < 1 || genVal > 32768)
        ? '生成长度应为 1–32768 之间的整数，或留空自动推荐。'
        : !Number.isInteger(batch) || batch < 1 || batch > 8192
          ? 'Batch 大小应为 1–8192 之间的整数。'
          : ubatchVal !== null && (!Number.isInteger(ubatchVal) || ubatchVal < 1 || ubatchVal > batch)
            ? '微批大小应为 1–' + batch + ' 之间的整数，或留空自动适配。'
            : threadsVal !== null && (!Number.isInteger(threadsVal) || threadsVal < 1 || threadsVal > maxThreads)
              ? 'CPU 线程数应为 1–' + maxThreads + ' 之间的整数，或留空自动推荐。'
              : !Number.isInteger(repeats) || repeats < 1 || repeats > 20
                ? '重复次数应为 1–20 之间的整数。'
                : ''

  useEffect(() => {
    if (activeId && activeId !== runId) setRunId(activeId)
  }, [activeId])

  async function fetchPlan(
    dev = device,
    mir = mirror,
    p = promptVal,
    g = genVal,
    b = batch,
    ub = ubatchVal,
    kv = kvCache,
  ) {
    setLoading(true)
    try {
      const qs = new URLSearchParams({
        device: dev,
        mirror: mir,
        batch: String(b),
        kv_cache: kv,
      })
      if (p !== null) qs.set('prompt', String(p))
      if (g !== null) qs.set('generation', String(g))
      if (ub !== null) qs.set('ubatch', String(ub))
      const data = await api<RecommendationPlan>('server/recommend?' + qs.toString())
      setPlan(data)
      setError('')
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  async function fetchMeta() {
    try {
      const [dls, ap] = await Promise.all([
        api<DownloadTask[]>('server/downloads'),
        api<{ active: string | null; history: AutopilotSummary[] }>('server/autopilot'),
      ])
      setDownloads(dls)
      setHistory(ap.history)
      if (ap.active) setRunId(ap.active)
      else if (!runId && ap.history.length > 0) setRunId(ap.history[0].id)
    } catch {
      // ignore transient poll error
    }
  }

  useEffect(() => {
    if (paramError) return
    const timer = window.setTimeout(() => {
      fetchPlan(device, mirror, promptVal, genVal, batch, ubatchVal, kvCache)
    }, 200)
    return () => window.clearTimeout(timer)
  }, [device, mirror, promptVal, genVal, batch, ubatchVal, kvCache, paramError])

  useEffect(() => {
    fetchMeta()
  }, [])

  // Poll active downloads & active autopilot run
  const hasActiveDownload = downloads.some((d) => d.status === 'downloading' || d.status === 'queued')
  const isRunLive = record?.status === 'running' || !!activeId

  useEffect(() => {
    if (!runId) return
    let live = true
    let timer: number
    async function poll() {
      try {
        const rec = await api<AutopilotRecord>('server/autopilot/' + encodeURIComponent(runId))
        if (!live) return
        setRecord(rec)
        if (rec.status === 'running') {
          timer = window.setTimeout(poll, 1000)
        } else {
          fetchPlan()
          fetchMeta()
          refreshState()
        }
      } catch (e) {
        if (live) setError((e as Error).message)
      }
    }
    poll()
    return () => {
      live = false
      clearTimeout(timer)
    }
  }, [runId])

  useEffect(() => {
    if (!hasActiveDownload) return
    const timer = window.setInterval(async () => {
      try {
        const dls = await api<DownloadTask[]>('server/downloads')
        setDownloads(dls)
        if (!dls.some((d) => d.status === 'downloading' || d.status === 'queued')) {
          fetchPlan()
          refreshState()
        }
      } catch {
        // ignore
      }
    }, 1000)
    return () => clearInterval(timer)
  }, [hasActiveDownload])

  async function launchAutopilot(presetIds?: string[]) {
    if (paramError) return
    setStarting(true)
    setError('')
    try {
      const res = await api<{ id: string }>('server/autopilot', {
        preset_ids: presetIds || null,
        include_smoke: presetIds ? false : includeSmoke,
        device,
        prompt: promptVal,
        generation: genVal,
        threads: threadsVal,
        repeats,
        batch,
        ubatch: ubatchVal,
        kv_cache: kvCache,
        mirror,
        download: true,
        run_profile: runProfile,
        publish: autoPublish,
      })
      setRunId(res.id)
      refreshState()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setStarting(false)
    }
  }

  async function cancelAutopilot() {
    if (!runId) return
    try {
      await api('server/autopilot/' + encodeURIComponent(runId) + '/cancel', {})
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function startDownload(preset: PresetCandidate) {
    setError('')
    try {
      await api('server/download', { preset_id: preset.id, mirror })
      const dls = await api<DownloadTask[]>('server/downloads')
      setDownloads(dls)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function cancelDownload(presetId: string) {
    try {
      await api('server/download/' + encodeURIComponent(presetId) + '/cancel', {})
      const dls = await api<DownloadTask[]>('server/downloads')
      setDownloads(dls)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function copyScript(text: string) {
    try {
      await navigator.clipboard.writeText(text)
      setCopied('已复制')
      window.setTimeout(() => setCopied(''), 2000)
    } catch {
      setCopied('请手动复制')
    }
  }

  const hp = plan?.hardware_profile
  const wl = plan?.recommended_workload
  const primary = plan?.primary
  const dlMap = new Map(downloads.map((d) => [d.preset_id, d]))

  const linuxOneLiner = [
    '# 1. 首次部署：安装依赖、原生探针与 Linux llama-bench（已就绪可跳过）',
    './inferlab.sh bootstrap',
    '',
    '# 2. 查看新服务器硬件画像与推荐配置',
    './inferlab.sh recommend',
    '',
    '# 3. 一键下载推荐默认模型并完成性能检验（自动附带 0.5B 锚点并入榜）',
    `./inferlab.sh autopilot --mirror ${mirror} --include-smoke --publish`,
    '',
    '# 4. 导出脱敏跑分包，回传本机排行榜合并对比',
    './inferlab.sh leaderboard --export server-bench.json',
    '',
    '# 5. 浏览器远程访问：无内置鉴权，优先用 SSH 转发 ssh -L 8765:127.0.0.1:8765 user@host',
    '#    确需直接监听时加 --allow-remote；用域名访问还需 --allowed-host 域名',
    './start-server.sh --host 0.0.0.0 --port 8765 --allow-remote',
  ].join('\n')

  if (loading && !plan) {
    return <div className="card empty">正在检测服务器硬件并生成推荐模型方案…</div>
  }

  return (
    <>
      {error && <div className="error">{error}</div>}

      {hp && wl && (
        <section className="card srv-hero">
          <div className="row space wrap">
            <span className="tier-pill">
              <Server size={14} />
              {hp.tier_label}
            </span>
            <button
              className="ghost-light"
              onClick={() => fetchPlan()}
              disabled={loading || !!paramError}
              title="重新评估当前可用内存与显存"
            >
              <RefreshCw size={14} className={loading ? 'spin' : ''} />
              重新评估
            </button>
          </div>
          <h2>
            {primary
              ? `推荐主力：${primary.name} · ${primary.quant}`
              : '未匹配到可用推荐预设'}
          </h2>
          <p>
            {primary
              ? `${primary.summary}（${primary.reason}）`
              : '请检查当前系统可用内存与推理后端。'}
          </p>

          <div className="srv-hero-grid">
            <div>
              <small>计算目标</small>
              <strong title={hp.device_name}>
                {wl.device} · {hp.device_name.replace('NVIDIA GeForce ', '').replace(' Laptop GPU', '')}
              </strong>
            </div>
            <div>
              <small>{hp.mode === 'gpu' ? '可用显存 / 总显存' : '可用内存 / 总内存'}</small>
              <strong>
                {hp.mode === 'gpu'
                  ? `${fmtMib(hp.vram_free_mib)} / ${fmtMib(hp.vram_total_mib)}`
                  : `${fmtMib(hp.ram_available_mib)} / ${fmtMib(hp.ram_total_mib)}`}
              </strong>
            </div>
            <div>
              <small>推荐推理参数</small>
              <strong title={`${threadsVal ?? wl.threads}T · 卸载 ${wl.gpu_layers === 999 ? '全层' : wl.gpu_layers + ' 层'} · ${wl.prompt}/${wl.generation} · B${wl.batch} · KV ${wl.kv_cache.toUpperCase()} · ${repeats} 轮`}>
                {threadsVal ?? wl.threads}T · {wl.prompt}/{wl.generation} · B{wl.batch} · {wl.kv_cache.toUpperCase()}
              </strong>
            </div>
            <div>
              <small>主推模型状态</small>
              <strong>
                {primary?.downloaded ? '已在本地就绪' : primary ? `待下载 ${fmtMib(primary.size_mib)}` : '—'}
              </strong>
            </div>
          </div>

          {!hp.backend_ready && hp.backend_action && (
            <div className="error" style={{ marginBottom: 14 }}>
              {hp.backend_action}
            </div>
          )}

          <div className="srv-controls">
            <div className="row wrap">
              <select aria-label="目标设备" value={device} onChange={(e) => setDevice(e.target.value)}>
                <option value="auto">自动选择设备</option>
                <option value="cpu">CPU</option>
                {hp.devices.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.id} · {d.name}
                  </option>
                ))}
              </select>
              <select aria-label="下载镜像源" value={mirror} onChange={(e) => setMirror(e.target.value)}>
                {MIRRORS.map(([val, label]) => (
                  <option key={val} value={val}>
                    {label}
                  </option>
                ))}
              </select>
              <label className="srv-check">
                <input
                  type="checkbox"
                  checked={includeSmoke}
                  onChange={(e) => setIncludeSmoke(e.target.checked)}
                />
                附带 0.5B 锚点
              </label>
              <label className="srv-check">
                <input
                  type="checkbox"
                  checked={runProfile}
                  onChange={(e) => setRunProfile(e.target.checked)}
                />
                含硬件微基准
              </label>
              <label className="srv-check">
                <input
                  type="checkbox"
                  checked={autoPublish}
                  onChange={(e) => setAutoPublish(e.target.checked)}
                />
                完成后入榜
              </label>
              <button
                type="button"
                className="ghost-light"
                aria-expanded={showParams}
                onClick={() => setShowParams(!showParams)}
              >
                <SlidersHorizontal size={14} />
                {showParams ? '收起参数' : '自定义测试参数'}
              </button>
            </div>
            <button
              className="srv-cta"
              disabled={starting || blocked || isRunLive || hasActiveDownload || !hp.backend_ready || !primary || !!paramError}
              onClick={() => launchAutopilot()}
            >
              <Rocket size={16} />
              {starting ? '启动中…' : primary?.downloaded ? '一键开始性能检验' : '一键下载并检验'}
            </button>
          </div>
          {showParams && (
            <div className="srv-params">
              <label>
                输入 tokens
                <input
                  type="number"
                  min={1}
                  max={131072}
                  step={1}
                  placeholder={'自动 · ' + wl.prompt}
                  value={promptInput}
                  onChange={(e) => setPromptInput(e.target.value)}
                />
              </label>
              <label>
                生成 tokens
                <input
                  type="number"
                  min={1}
                  max={32768}
                  step={1}
                  placeholder={'自动 · ' + wl.generation}
                  value={genInput}
                  onChange={(e) => setGenInput(e.target.value)}
                />
              </label>
              <label>
                Batch 大小
                <input
                  type="number"
                  min={1}
                  max={8192}
                  step={1}
                  value={batch || ''}
                  onChange={(e) => setBatch(e.target.value === '' ? 0 : Number(e.target.value))}
                />
              </label>
              <label>
                微批大小
                <input
                  type="number"
                  min={1}
                  max={batch || 8192}
                  step={1}
                  placeholder={'自动 · ' + Math.min(batch || 512, 512)}
                  value={ubatchInput}
                  onChange={(e) => setUbatchInput(e.target.value)}
                />
              </label>
              <label>
                KV 缓存精度
                <select value={kvCache} onChange={(e) => setKvCache(e.target.value as KV)}>
                  {Object.entries(caches).map(([k, label]) => (
                    <option key={k} value={k}>
                      {label}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                CPU 线程数
                <input
                  type="number"
                  min={1}
                  max={maxThreads}
                  step={1}
                  placeholder={'自动 · ' + wl.threads}
                  value={threadsInput}
                  onChange={(e) => setThreadsInput(e.target.value)}
                />
              </label>
              <label>
                重复次数
                <input
                  type="number"
                  min={1}
                  max={20}
                  step={1}
                  value={repeats || ''}
                  onChange={(e) => setRepeats(e.target.value === '' ? 0 : Number(e.target.value))}
                />
              </label>
            </div>
          )}
          {paramError && <p className="srv-param-error" role="alert">{paramError}</p>}
        </section>
      )}

      {record && (
        <section className="card pad srv-run-card">
          <div className="row space wrap">
            <div className="row wrap">
              <h2>自检任务 · {record.id}</h2>
              <span className={'tag ' + record.status}>{states[record.status] || record.status}</span>
              <small>
                {date(record.started)} · {record.stage}
              </small>
            </div>
            <div className="row wrap">
              {history.length > 1 && (
                <select
                  className="model-select"
                  aria-label="切换历史自检记录"
                  value={runId}
                  onChange={(e) => setRunId(e.target.value)}
                >
                  {history.map((h) => (
                    <option key={h.id} value={h.id}>
                      {date(h.started)} · {states[h.status] || h.status} · {h.models.join(', ')}
                    </option>
                  ))}
                </select>
              )}
              {record.status === 'running' ? (
                <button onClick={cancelAutopilot}>
                  <Square size={14} />
                  取消自检
                </button>
              ) : (
                <>
                  {record.fit_id && (
                    <a className="btn" href={'#fit/' + record.fit_id}>
                      <ExternalLink size={15} />
                      完整适配报告
                    </a>
                  )}
                  {record.published_ids.length > 0 && (
                    <a className="btn" href="#leaderboard">
                      <Trophy size={15} />
                      查看排行榜
                    </a>
                  )}
                </>
              )}
            </div>
          </div>

          {record.error && <div className="error">{record.error}</div>}

          {record.downloads.map((d) => (
            <div key={d.preset_id} className="srv-dl-item">
              <div className="row space wrap">
                <b>
                  {d.name || d.preset_id} {d.quant || ''} · <small>{d.filename}</small>
                </b>
                <small>
                  {d.cached
                    ? '已复用本地模型'
                    : d.status === 'downloading'
                      ? `${d.mirror} · ${(d.pct ?? 0).toFixed(1)}% · ${fmtMib(d.bytes_done / 2 ** 20)} / ${fmtMib((d.bytes_total || 0) / 2 ** 20)} · ${d.speed_mbps.toFixed(1)} MB/s`
                      : d.status === 'completed'
                        ? `下载完成 (${d.mirror})`
                        : d.error || states[d.status] || d.status}
                </small>
              </div>
              {d.status === 'downloading' && <progress value={d.pct ?? 0} max={100} />}
            </div>
          ))}

          {record.results.length > 0 && (
            <div className="scroll" style={{ marginTop: 14 }}>
              <table className="mini-table">
                <thead>
                  <tr>
                    <th>模型</th>
                    <th>设备</th>
                    <th>输入 Prefill (t/s)</th>
                    <th>生成 Decode (t/s)</th>
                    <th>内存 / 显存峰值</th>
                    <th>结果</th>
                  </tr>
                </thead>
                <tbody>
                  {record.results.map((r, i) => (
                    <tr key={i}>
                      <td>
                        <b>{r.name}</b> <small>{r.quant}</small>
                      </td>
                      <td>{r.actual_device || '—'}</td>
                      <td>{r.prefill_tps != null ? r.prefill_tps.toFixed(1) : '—'}</td>
                      <td>
                        <b>{r.decode_tps != null ? r.decode_tps.toFixed(2) : '—'}</b>
                      </td>
                      <td>
                        {r.peak_ram_mib != null ? fmtMib(r.peak_ram_mib) : '—'}
                        {r.peak_vram_mib != null ? ` / ${fmtMib(r.peak_vram_mib)}` : ''}
                      </td>
                      <td>
                        <span className={'tag ' + r.status}>{states[r.status] || r.status}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {plan && (
        <>
          <div className="section-title row space wrap">
            <h2>可选预设模型 · 按本机硬件匹配</h2>
          </div>
          <div className="card table-card">
            <div className="scroll">
              <table className="srv-preset-table">
                <thead>
                  <tr>
                    <th>模型 · 量化</th>
                    <th>体积</th>
                    <th>预计内存 / 显存</th>
                    <th>适配结论</th>
                    <th>操作</th>
                  </tr>
                </thead>
                <tbody>
                  {plan.candidates.map((item) => {
                    const dl = dlMap.get(item.id)
                    const isDl = dl && (dl.status === 'downloading' || dl.status === 'queued')
                    const readyLocal = item.downloaded || dl?.status === 'completed'
                    return (
                      <tr key={item.id} className={item.fit_status === 'recommended' ? 'is-rec' : ''}>
                        <td>
                          <div className="row wrap" style={{ gap: 6 }}>
                            <b>{item.name}</b>
                            <span className="tag">{item.quant}</span>
                            {item.badge === '推荐主力' && <span className="srv-badge rec">推荐主力</span>}
                            {item.badge === '基准锚点' && <span className="srv-badge smoke">基准锚点</span>}
                            {item.badge === '高精度备选' && <span className="srv-badge quality">高精度备选</span>}
                          </div>
                          <small>{item.summary}</small>
                        </td>
                        <td>{fmtMib(item.size_mib)}</td>
                        <td>
                          <div>{fmtMib(item.estimate.ram_mib)}</div>
                          <small>{item.estimate.vram_mib ? 'VRAM ' + fmtMib(item.estimate.vram_mib) : '纯 CPU'}</small>
                        </td>
                        <td>
                          <span className={'srv-badge ' + (item.fits ? 'rec' : 'tight')}>
                            {item.fits ? '可运行' : '资源不足'}
                          </span>
                          <div>
                            <small>{item.reason}</small>
                          </div>
                        </td>
                        <td>
                          {isDl ? (
                            <div className="srv-inline-prog">
                              <progress value={dl.pct ?? 0} max={100} />
                              <small>
                                {(dl.pct ?? 0).toFixed(0)}% · {dl.speed_mbps.toFixed(1)} MB/s
                              </small>
                              <button
                                className="icon"
                                title="取消下载"
                                aria-label="取消下载"
                                onClick={() => cancelDownload(item.id)}
                              >
                                <X size={14} />
                              </button>
                            </div>
                          ) : (
                            <div className="row wrap">
                              {readyLocal ? (
                                <span className="row" style={{ color: '#047857', fontSize: 12, fontWeight: 600 }}>
                                  <CheckCircle2 size={14} />
                                  已就绪
                                </span>
                              ) : (
        <button onClick={() => startDownload(item)} disabled={isRunLive || starting}>
                                  <Download size={14} />
                                  下载
                                </button>
                              )}
                              {item.fits && (
                                <button
                                  disabled={starting || blocked || isRunLive || hasActiveDownload || !hp?.backend_ready || !!paramError}
                                  onClick={() => launchAutopilot([item.id])}
                                >
                                  <Play size={13} />
                                  {readyLocal ? '检验' : '下载并检验'}
                                </button>
                              )}
                            </div>
                          )}
                          {dl?.status === 'failed' && dl.error && (
                            <div>
                              <small style={{ color: '#c64238' }}>{dl.error}</small>
                            </div>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      <section className="card pad srv-cli-box">
        <div className="row space wrap">
          <div className="row">
            <Terminal size={17} />
            <h2>Linux 服务器命令行自检</h2>
          </div>
          <button onClick={() => copyScript(linuxOneLiner)}>
            <Copy size={14} />
            {copied || '复制命令'}
          </button>
        </div>
        <pre>{linuxOneLiner}</pre>
      </section>
    </>
  )
}
