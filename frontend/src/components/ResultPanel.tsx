import { useState } from 'react'
import type { Algorithm, ChatAction, DatasetPayload, Experiment, ExperimentResult, RRun, TuneR, Tuning } from '../api'
import type { Chat } from '../useChat'
import { METRIC_LABEL, TUNE_METHODS, TUNE_SCORE_LABEL, api, fmt, isUnsupervised } from '../api'
import { highlight } from '../highlight'
import { ChatPanel } from './ChatPanel'
import { ModelPredict } from './ModelPredict'
import { RCompareView } from './RCompareView'
import { RunProgress } from './RunProgress'

type Tab = 'summary' | 'python' | 'r' | 'compare' | 'hermes' | 'chat' | 'refs' | 'log'

interface Props {
  experiment: Experiment | null
  stale: boolean
  warnings: string[]
  preview: { python: string; r: string } | null
  previewError: string | null
  algo: Algorithm | undefined
  running: boolean
  tab: Tab
  onTab: (t: Tab) => void
  datasetId: string | null
  chat: Chat
  algoName: (id: string) => string
  onApply: (a: ChatAction) => void
  onScenario: (a: ChatAction, run: boolean) => boolean
  onAskReferences: () => void
  onShowChart: (name: string) => void // 해설 문장 → 근거 그래프
  onRRun: (expId: number, r: RRun) => void
  onTuneR: (expId: number, r: TuneR) => void
  onNotify: (msg: string) => void
  tuning: boolean
  onDataset: (p: DatasetPayload) => void // 결과 데이터를 새 데이터셋으로 불러오기
  onSelectFeatures: (features: string[]) => void // 특성 선택 결과를 피처 목록에 적용
}

export function ResultPanel(p: Props) {
  const exp = p.experiment
  const showPreview = !exp || p.stale
  const [rRunning, setRRunning] = useState<number | null>(null)
  const runR = async () => {
    if (!exp || rRunning) return
    const id = exp.id
    setRRunning(id)
    try {
      p.onRRun(id, await api.runR(id))
    } catch (e) {
      p.onNotify((e as Error).message)
    } finally {
      setRRunning(null)
    }
  }
  const pyOnly = p.algo?.r_support === false && (!exp || exp.algorithm_id === p.algo.id) // R 코드 없는 모델
  const code = showPreview ? p.preview : { python: exp.code_python, r: exp.code_r }
  const tabs: [Tab, string][] = [
    ['summary', '결과 요약'], ['python', 'Python'], ['r', 'R'], ['compare', '⇄ Python vs R'], ['hermes', '헤르메스 해설'], ['chat', '💬 헤르메스와 대화'], ['refs', '📚 레퍼런스'], ['log', '로그'],
  ]
  return (
    <section className="panel result-panel">
      <header className="panel-head">
        <span className="step">4</span>
        <h2>결과 &amp; 코드</h2>
        <div className="tabs small">
          {tabs.map(([k, label]) => (
            <button key={k} className={p.tab === k ? 'on' : ''} onClick={() => p.onTab(k)}>{label}</button>
          ))}
        </div>
        {p.stale && <span className="stale-tag">설정이 바뀌었습니다 · 다시 실행하세요</span>}
        {exp && <span className="muted exp-tag">실험 #{exp.id} · {exp.runtime_sec}s · {exp.created_at.replace('T', ' ')}</span>}
      </header>
      <div className="result-body">
        {p.warnings.length > 0 && !p.running && p.tab !== 'chat' && <div className="warn-box">{p.warnings.map((w, i) => <div key={i}>⚠ {w}</div>)}</div>}
        <ChatPanel
          chat={p.chat} datasetReady={!!p.datasetId} algoName={p.algoName} onApply={p.onApply} onScenario={p.onScenario}
          running={p.running} hidden={p.tab !== 'chat'}
        />
        {p.running && p.tab !== 'chat' && <RunProgress label={p.tuning ? '헤르메스가 하이퍼파라미터를 탐색하고 있습니다 (끝나면 최적값으로 실험을 실행합니다)' : '헤르메스가 실험 중입니다'} />}
        {!p.running && p.tab === 'summary' && <Summary exp={exp} onNotify={p.onNotify} onDataset={p.onDataset} onSelectFeatures={p.onSelectFeatures}
          rSupport={p.algo?.r_support !== false || exp?.algorithm_id !== p.algo?.id} busy={rRunning !== null} onTuneR={p.onTuneR} />}
        {!p.running && p.tab === 'summary' && exp && !p.stale && !isUnsupervised(exp.task) && exp.task !== 'forecast' && exp.task !== 'survival' && exp.task !== 'recommend' && !exp.result?.selection && <ModelPredict key={exp.id} exp={exp} running={p.running} onNotify={p.onNotify} />}
        {!p.running && (p.tab === 'python' || p.tab === 'r') && (
          <CodeView lang={p.tab} code={code?.[p.tab] ?? null} expId={showPreview || (p.tab === 'r' && pyOnly) ? undefined : exp?.id} error={showPreview ? p.previewError : null} isPreview={showPreview} onNotify={p.onNotify} />
        )}
        {!p.running && p.tab === 'compare' && (
          pyOnly ? <div className="empty"><p className="muted">{p.algo?.name}은(는) Python 전용 모델이라 R과 비교할 수 없습니다. R과 비교하려면 다층 퍼셉트론(MLP)을 쓰세요.</p></div>
            : <RCompareView exp={exp} stale={p.stale} running={rRunning === exp?.id} busy={rRunning !== null} onRun={runR} />
        )}
        {!p.running && p.tab === 'hermes' && <HermesView exp={exp} onShowChart={p.onShowChart} />}
        {!p.running && p.tab === 'refs' && <RefsView algo={p.algo} onAsk={p.onAskReferences} canAsk={!!p.datasetId} />}
        {!p.running && p.tab === 'log' && <pre className="log">{exp ? exp.log || '(출력 없음)' : '실행하면 표준 출력과 오류가 여기에 표시됩니다.'}</pre>}
      </div>
    </section>
  )
}

function Summary({ exp, onNotify, onDataset, onSelectFeatures, rSupport, busy, onTuneR }: {
  exp: Experiment | null; onNotify: (m: string) => void; onDataset: (p: DatasetPayload) => void; onSelectFeatures: (f: string[]) => void
  rSupport: boolean; busy: boolean; onTuneR: (expId: number, r: TuneR) => void
}) {
  if (!exp) return <div className="empty">설정을 마치고 <b>▶ 실행</b>을 누르면 결과가 여기에 나타납니다. 실행 전에도 Python/R 탭에서 생성될 코드를 미리 볼 수 있습니다.</div>
  if (exp.status !== 'success' || !exp.result) {
    return <div className="error-box"><b>실행 실패</b><p>{exp.error}</p><p className="muted">헤르메스 해설과 로그 탭에서 원인을 확인하세요.</p></div>
  }
  const r = exp.result
  return (
    <div className="summary">
      <div className="metrics">
        {Object.entries(r.metrics).map(([k, v]) => {
          const train = r.train_metrics?.[k]
          const base = r.baseline?.[k]
          return (
            <div className="metric" key={k}>
              <div className="m-label">{METRIC_LABEL[k] ?? k}</div>
              <div className="m-value">{fmt(v)}</div>
              {train !== undefined && <div className="m-sub">학습 {fmt(train)}</div>}
              {base !== undefined && <div className="m-sub">기준선 {fmt(base)}</div>}
            </div>
          )
        })}
        {r.model_stats && Object.entries(r.model_stats).map(([k, v]) => (
          <div className="metric alt" key={k}>
            <div className="m-label">{{ r2: '학습 R²', adj_r2: '수정 R²', aic: 'AIC', bic: 'BIC', f_pvalue: 'F검정 p', nobs: '관측치', log_likelihood: '로그우도', pseudo_r2: '유사 R²' }[k] ?? k}</div>
            <div className="m-value">{fmt(v)}</div>
          </div>
        ))}
        {r.n_train !== undefined && <div className="metric alt"><div className="m-label">{r.forecast || r.panel ? '학습 / 검증 (시점)' : r.recommend ? '학습 / 숨긴 기록' : r.rating ? '학습 / 숨긴 평점' : '학습 / 테스트'}</div><div className="m-value small">{r.n_train} / {r.n_test}</div></div>}
        {r.n_rows !== undefined && !r.survival && !r.recommend && !r.rating && !r.panel && <div className="metric alt"><div className="m-label">{r.tsa ? '시점 · 계절 주기' : '사용한 행 · 열'}</div><div className="m-value small">{r.n_rows.toLocaleString()} · {r.tsa ? r.tsa.period : r.n_encoded}</div></div>}
      </div>

      {(isUnsupervised(r.task) || r.tsa) && <Unsupervised exp={exp} r={r} onNotify={onNotify} onDataset={onDataset} />}

      {r.selection && <SelectionView r={r} onApply={onSelectFeatures} />}

      {exp?.tuning && <TuningView t={exp.tuning} expId={exp.id} rSupport={rSupport} busy={busy} onTuneR={(r) => onTuneR(exp.id, r)} onError={onNotify} />}

      {r.cv && <CvTable cv={r.cv} test={r.metrics} />}

      {r.test && <GroupTest t={r.test} />}

      {r.survival && !r.coefficients?.length && (
        <table className="tbl coef">
          <thead><tr><th>{r.survival.group_label ?? '그룹'}</th><th>행 수</th><th>사건</th><th>중앙 생존시간</th><th>95% 신뢰구간</th></tr></thead>
          <tbody>
            {r.survival.groups.map((g) => (
              <tr key={g.name}>
                <td>{g.name}</td><td>{g.n.toLocaleString()}</td><td>{g.events.toLocaleString()}</td>
                <td>{g.median == null ? '도달 안 함' : fmt(g.median)}</td><td>[{fmt(g.median_lo)}, {fmt(g.median_hi)}]</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {r.coefficients && (
        <table className="tbl coef">
          <thead><tr><th>항</th><th>계수</th><th>표준오차</th><th>p-value</th><th>95% 신뢰구간</th>{r.coefficients[0]?.odds_ratio !== undefined && <th>오즈비</th>}{r.coefficients[0]?.hazard_ratio !== undefined && <th>위험비 [95% 구간]</th>}</tr></thead>
          <tbody>
            {r.coefficients.map((c) => (
              <tr key={c.term} className={c.p_value != null && c.p_value < 0.05 ? 'sig' : ''}>
                <td>{c.term}</td><td>{fmt(c.coef)}</td><td>{fmt(c.std_err)}</td>
                <td>{fmt(c.p_value)}{c.p_value == null ? '' : c.p_value < 0.001 ? ' ***' : c.p_value < 0.01 ? ' **' : c.p_value < 0.05 ? ' *' : ''}</td>
                <td>[{fmt(c.ci_low)}, {fmt(c.ci_high)}]</td>
                {c.odds_ratio !== undefined && <td>{fmt(c.odds_ratio)}</td>}
                {c.hazard_ratio !== undefined && <td>{fmt(c.hazard_ratio)} [{fmt(c.hr_low)}, {fmt(c.hr_high)}]</td>}
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {r.versions && <p className="muted versions">실행 환경: {Object.entries(r.versions).map(([k, v]) => `${k} ${v}`).join(' · ')}</p>}
    </div>
  )
}

// ---------------------------------------------------------------- 특성 선택
function SelectionView({ r, onApply }: { r: ExperimentResult; onApply: (f: string[]) => void }) {
  const sel = r.selection!
  const max = Math.max(...sel.features.map((f) => Math.abs(f.score)), 1e-12)
  return (
    <div className="selection">
      <div className="output-actions">
        <button onClick={() => onApply(sel.selected)} disabled={!sel.selected.length}>✅ 고른 피처 {sel.selected.length}개를 피처에 적용</button>
        <span className="muted">피처 목록을 고른 피처만으로 바꾸고 모델을 랜덤포레스트로 바꿔 둡니다 — 원래 피처로 학습한 결과와 비교해 보세요.</span>
      </div>
      <table className="tbl cmp">
        <thead><tr><th>순위</th><th>피처</th><th>{sel.score_label}</th><th>선택</th></tr></thead>
        <tbody>
          {sel.features.map((f) => (
            <tr key={f.name} className={f.selected ? 'sig' : ''}>
              <td>{f.rank}</td><td>{f.name}</td>
              <td><span className="bar-cell"><span style={{ width: `${Math.max(0, f.score) / max * 100}%` }} /></span> {fmt(f.score, 4)}</td>
              <td>{f.selected ? '✓' : ''}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

// ---------------------------------------------------------------- 비지도학습 (군집 · 이상치)
const zColor = (z: number | null) => {
  if (z == null) return undefined
  const a = Math.min(Math.abs(z) / 2, 1) * 0.55
  return z > 0 ? `rgba(61,90,254,${a})` : `rgba(209,73,91,${a})`
}

function Unsupervised({ exp, r, onNotify, onDataset }: { exp: Experiment; r: ExperimentResult; onNotify: (m: string) => void; onDataset: (p: DatasetPayload) => void }) {
  const [busy, setBusy] = useState<'save' | 'load' | null>(null)
  const anomaly = r.task === 'anomaly' || !!r.tsa
  const reduction = r.task === 'reduction'
  const comps = r.reduction?.columns ?? []
  const lo = r.plots.loadings
  const prof = r.profile
  const total = prof ? prof.sizes.reduce((a, b) => a + b, 0) : 0
  const feats = (prof?.numeric ?? []).slice(0, 8)
  const save = async () => {
    setBusy('save')
    try {
      const { path } = await api.saveOutput(exp.id)
      onNotify(`결과 CSV를 저장했습니다: ${path}`)
      api.openPath(path).catch(() => {})
    } catch (e) { onNotify((e as Error).message) } finally { setBusy(null) }
  }
  const load = async () => {
    setBusy('load')
    try {
      onDataset(await api.outputDataset(exp.id))
      onNotify(anomaly ? '이상치 표시가 붙은 데이터를 새 데이터셋으로 불러왔습니다.'
        : reduction ? `${comps.join('·')} 열이 붙은 데이터를 불러왔습니다. 이 열들을 피처로 골라 두었습니다${exp.target ? ` (타겟 ${exp.target}) — 원래 피처로 학습한 결과와 비교해 보세요.` : ' — 예측할 타겟을 골라 ▶ 실행하세요.'}`
        : '군집 번호가 붙은 데이터를 불러왔습니다. 군집을 타겟으로 의사결정나무를 준비해 두었습니다 — ▶ 실행으로 군집 규칙을 확인하세요.')
    } catch (e) { onNotify((e as Error).message) } finally { setBusy(null) }
  }
  return (
    <div className="unsup">
      {reduction && lo && (
        <div className="tbl-scroll">
          <table className="tbl cmp loadings">
            <thead><tr><th>변수</th>{lo.components.map((c, j) => (
              <th key={c}>{c}{r.reduction?.explained?.[j] != null && <span className="muted"> ({(r.reduction.explained[j] * 100).toFixed(1)}%)</span>}</th>
            ))}{r.reduction?.communality && <th>공통성</th>}</tr></thead>
            <tbody>
              {lo.features.map((f, i) => {
                const ci = r.reduction?.features?.indexOf(f) ?? -1
                return (
                  <tr key={f}><td>{f}</td>
                    {lo.values[i].map((v, j) => (
                      <td key={j} style={{ background: zColor(v * 2) }} className={Math.abs(v) >= 0.4 ? 'pm' : 'muted'}>{fmt(v, 3)}</td>
                    ))}
                    {r.reduction?.communality && <td>{ci >= 0 ? fmt(r.reduction.communality[ci], 3) : '—'}</td>}
                  </tr>
                )
              })}
            </tbody>
            <tfoot><tr><td colSpan={2 + lo.components.length}>
              {r.reduction?.method === 'nmf'
                ? '성분(부품)마다 변수 구성 (0 이상, 성분마다 가장 큰 값 = 1). 굵은 값은 0.4 이상 — 그 부품을 이루는 변수들로 이름을 붙입니다.'
                : `적재량 = 변수와 각 ${({ pca: '주성분', ica: '독립성분' } as Record<string, string>)[r.reduction?.method ?? ''] ?? '요인'}의 관계 (표준화했다면 상관계수, −1~1). 굵은 값은 |0.4| 이상 — 그 축이 무엇을 뜻하는지 이 변수들로 해석합니다.`}
              {r.reduction?.communality ? ' 공통성 = 공통 요인으로 설명되는 몫 (1 − 고유분산).' : ''}
            </td></tr></tfoot>
          </table>
        </div>
      )}
      {prof && (
        <table className="tbl cmp profile">
          <thead>
            <tr><th>{anomaly ? '구분' : '군집'}</th><th>행 수</th>{feats.map((f) => <th key={f.feature} title={f.feature}>{f.feature}</th>)}
              {prof.categorical.slice(0, 2).map((c) => <th key={c.feature}>{c.feature} (최빈)</th>)}</tr>
          </thead>
          <tbody>
            {prof.groups.map((g, i) => (
              <tr key={g}>
                <td><b>{g === '-1' ? '잡음 (-1)' : anomaly ? g : `${g}번`}</b></td>
                <td>{prof.sizes[i].toLocaleString()} <span className="muted">({((prof.sizes[i] / total) * 100).toFixed(1)}%)</span></td>
                {feats.map((f) => (
                  <td key={f.feature} style={{ background: zColor(f.z[i]) }} title={`전체 평균 ${fmt(f.mean, 3)} · z ${fmt(f.z[i], 2)}`}>{fmt(f.group_mean[i], 3)}</td>
                ))}
                {prof.categorical.slice(0, 2).map((c) => {
                  const t = c.top[i]
                  return <td key={c.feature}>{t ? `${t.value} ${(t.share * 100).toFixed(0)}%` : '—'}</td>
                })}
              </tr>
            ))}
          </tbody>
          <tfoot><tr><td colSpan={2 + feats.length + Math.min(2, prof.categorical.length)}>
            칸 값 = 그 {anomaly ? '묶음' : '군집'}의 평균 · 파란색은 전체 평균보다 높음, 빨간색은 낮음 (진할수록 차이가 큼). 전체 평균과 가장 많이 다른 변수 순.
          </td></tr></tfoot>
        </table>
      )}

      {r.reference?.counts && r.reference.values && r.reference.clusters && (
        <table className="tbl cmp">
          <thead><tr><th>군집 ↓ · {r.reference.column} →</th>{r.reference.values.map((v) => <th key={v}>{v}</th>)}</tr></thead>
          <tbody>
            {r.reference.counts.map((row, i) => {
              const mx = Math.max(...row)
              return (
                <tr key={i}><td><b>{r.reference!.clusters![i] < 0 ? '잡음' : `${r.reference!.clusters![i]}번`}</b></td>
                  {row.map((v, j) => <td key={j} className={v === mx && v > 0 ? 'pm' : v === 0 ? 'muted' : ''}>{v}</td>)}</tr>
              )
            })}
          </tbody>
          <tfoot><tr><td colSpan={1 + r.reference.values.length}>정답 열과의 교차표 — 군집마다 한 칸에 몰려 있을수록 실제 구분과 잘 맞습니다 (정답은 학습에 쓰지 않음).</td></tr></tfoot>
        </table>
      )}

      {r.top_anomalies && r.top_anomalies.length > 0 && (
        <div className="top-anom">
          <h4>{r.tsa ? '가장 크게 튄 시점' : '이상 점수가 가장 높은 행'} <span className="muted">— 실제로 이상한지 직접 확인해 보세요</span></h4>
          <div className="tbl-scroll">
            <table className="tbl cmp">
              <thead><tr><th>행</th><th>{r.tsa ? '|로버스트 z|' : '이상 점수'}</th>{r.top_anomalies[0].reason && <th>{r.tsa ? '방향' : '가장 벗어난 변수'}</th>}{Object.keys(r.top_anomalies[0].values).map((k) => <th key={k}>{k}</th>)}</tr></thead>
              <tbody>
                {r.top_anomalies.map((a) => (
                  <tr key={a.row}><td>{a.row}</td><td><b>{fmt(a.score, 3)}</b></td>
                    {a.reason && <td>{r.tsa ? '' : `${a.reason.feature} `}{a.reason.dir === 'high' ? '↑ 높음' : '↓ 낮음'}</td>}
                    {Object.entries(a.values).map(([k, v], j) => <td key={j} className={a.reason?.feature === k ? 'cell-flag' : undefined}>{v == null ? '—' : typeof v === 'number' ? fmt(v, 4) : String(v)}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
          {r.reference?.positive && <p className="muted">정답 열 {r.reference.column}에서 드문 값 “{r.reference.positive}”({r.reference.n_positive}행)을 실제 이상으로 보고 비교했습니다.</p>}
        </div>
      )}

      <div className="output-actions">
        <button onClick={save} disabled={!!busy}>{busy === 'save' ? '저장 중…' : '💾 결과 CSV 저장'}</button>
        <button onClick={load} disabled={!!busy}>{busy === 'load' ? '불러오는 중…' : '📥 새 데이터셋으로 불러오기'}</button>
        <span className="muted">{reduction
          ? `원래 데이터에 ${comps.join('·')} 열을 붙인 데이터 — 불러오면 이 열들을 피처로 지도학습을 준비합니다${r.reduction?.method === 'tsne' ? ' (t-SNE 좌표는 새 데이터에 적용할 변환식이 없어 시각화용으로만 권장)' : ''}`
          : r.tsa ? '원래 데이터에 추세·계절·나머지·평소_예상·로버스트_z·이상(0/1) 열을 붙인 데이터'
          : `원래 데이터에 ${anomaly ? '이상치(0/1)·이상_점수' : '군집 번호'} 열을 붙인 데이터${anomaly ? '' : ' — 불러오면 군집을 타겟으로 의사결정나무를 학습해 군집 규칙을 볼 수 있습니다'}`}</span>
      </div>
    </div>
  )
}

const SCORE_LABEL = TUNE_SCORE_LABEL
const STATE_TEXT = { pruned: '조기 중단', failed: '학습 실패', eliminated: '적은 행에서 학습 실패', complete: '' } as const

function TuningView({ t, expId, rSupport, busy, onTuneR, onError }: {
  t: Tuning; expId: number; rSupport: boolean; busy: boolean; onTuneR: (r: TuneR) => void; onError: (m: string) => void
}) {
  const [rBusy, setRBusy] = useState(false)
  const runRTune = async () => {
    setRBusy(true)
    try { onTuneR(await api.runRTune(expId)) } catch (e) { onError((e as Error).message) } finally { setRBusy(false) }
  }
  const cur = t.trials.find((x) => x.current)?.params ?? {}
  const keys = Object.keys(t.search)
  const top = t.trials.slice(0, 10)
  const curRank = t.trials.findIndex((x) => x.current) + 1
  const curT = t.trials.find((x) => x.current)
  const methodLabel = TUNE_METHODS.find((m) => m.id === (t.method ?? 'random'))?.label ?? '무작위 탐색'
  const curMissing = curT?.state === 'pruned' ? '현재 설정은 조기 중단' : t.method === 'halving' && curT?.state === 'complete' ? '현재 설정은 앞 단계에서 탈락' : '현재 설정은 학습 실패'

  return (
    <div className="tuning">
      <div className="tuning-head">
        <b>🎯 자동 탐색</b> <span className="badge">{methodLabel}{t.prune ? ' + 조기 중단' : ''}</span> — 후보 {t.n_candidates}개 · 학습 데이터 {t.n_train}행 {t.folds}겹 교차검증 {SCORE_LABEL[t.scoring] ?? t.scoring} ·{' '}
        {t.current == null ? curMissing : <>현재 설정 {fmt(t.current)}</>} → <b>최적 {fmt(t.best)}</b>
        {t.current != null && <> ({t.best - t.current >= 0 ? '+' : ''}{fmt(t.best - t.current)})</>} · {t.runtime_sec}초
        {!!t.n_failed && <> · 실패 {t.n_failed}개 제외</>}
        {!!t.n_pruned && <> · 조기 중단 {t.n_pruned}개</>}
        <div className="muted small">탐색에는 테스트 데이터를 쓰지 않았습니다. 위 테스트 지표는 최적값으로 학습한 모델의 성능입니다.
          {t.scoring.startsWith('neg_') && ' 오차 기준은 마이너스를 붙여 0에 가까울수록(클수록) 좋습니다.'}
          {t.method === 'halving' && ' 순위는 마지막 단계(가장 많은 행)까지 살아남은 후보끼리 매겼습니다.'}
          {t.halving_note && ` ${t.halving_note}`}</div>
      </div>
      <table className="tbl cmp">
        <thead><tr><th>순위</th><th>CV {SCORE_LABEL[t.scoring]} (평균 ± 표준편차)</th>{keys.map((k) => <th key={k}>{k}</th>)}</tr></thead>
        <tbody>
          {top.map((x, i) => (
            <tr key={i} className={i === 0 ? 'sig' : x.current ? 'cur' : ''}>
              <td>{x.survived === false ? <span className="muted">{x.n_rows}행 단계 탈락</span> : x.mean == null ? '—' : <>{i + 1}{i === 0 ? ' 최적' : ''}</>}{x.current ? ' (현재)' : ''}</td>
              <td>{x.mean == null ? STATE_TEXT[x.state ?? 'failed'] || '학습 실패' : <>{fmt(x.mean)} ± {fmt(x.std)}</>}</td>
              {keys.map((k) => <td key={k} className={x.params[k] !== cur[k] ? 'changed' : 'muted'}>{typeof x.params[k] === 'number' ? fmt(x.params[k] as number, 4) : String(x.params[k])}</td>)}
            </tr>
          ))}
          {curRank > 10 && <tr className="cur"><td colSpan={2 + keys.length}>{t.current == null ? curMissing : `현재 설정은 ${curRank}위 (${fmt(t.current)})`}</td></tr>}
        </tbody>
      </table>
      {rSupport && t.code_r && (
        <div className="tune-r">
          <div className="tune-r-head">
            <b>R로 같은 후보 다시 평가</b>
            <span className="muted small"> — Python이 시험한 후보 중 상위 {Math.min(20, t.n_candidates)}개(+현재 설정)를 R의 같은 모델 코드로, 같은 교차검증 조각에서 다시 채점해 순위가 같은지 봅니다.</span>
            <button onClick={runRTune} disabled={rBusy || busy}>{rBusy ? 'R 실행 중…' : t.r ? 'R로 다시 실행' : 'R로 다시 평가'}</button>
          </div>
          {t.r && <TuneRView t={t} r={t.r} />}
        </div>
      )}
      <details className="tune-code">
        <summary>탐색 코드 보기 (Python)</summary>
        <pre className="code"><code dangerouslySetInnerHTML={{ __html: highlight(t.code, 'python') }} /></pre>
      </details>
      {t.code_r && (
        <details className="tune-code">
          <summary>탐색 코드 보기 (R — 같은 후보 다시 평가)</summary>
          <pre className="code"><code dangerouslySetInnerHTML={{ __html: highlight(t.code_r, 'r') }} /></pre>
        </details>
      )}
    </div>
  )
}

function GroupTest({ t }: { t: NonNullable<ExperimentResult['test']> }) {
  const hasMedian = t.group_stats.some((g) => g.median != null)
  const verdict = <b>{t.reject ? '귀무가설 기각' : '귀무가설 기각 못함'}</b>
  const cols = hasMedian ? 5 : 4
  return (
    <>
      <table className="tbl">
        <thead><tr><th>그룹</th><th>n</th><th>평균</th>{hasMedian && <th>중앙값</th>}<th>표준편차</th></tr></thead>
        <tbody>{t.group_stats.map((g) => (
          <tr key={g.group}><td>{g.group}</td><td>{g.n}</td><td>{fmt(g.mean)}</td>{hasMedian && <td>{g.median == null ? '—' : fmt(g.median)}</td>}<td>{fmt(g.sd)}</td></tr>
        ))}</tbody>
        <tfoot><tr><td colSpan={cols}>
          {t.method === 'anova' ? <>{t.equal_var ? '일원분산분석 (F 검정)' : 'Welch 일원분산분석'} · 유의수준 {t.alpha} · {verdict}</>
            : t.method === 'mannwhitney' ? <>Mann-Whitney U · 대립가설 {t.alternative} · 유의수준 {t.alpha} · {verdict}</>
            : <>평균 차이 {Math.round((1 - t.alpha) * 100)}% 신뢰구간 [{fmt(t.ci?.[0] ?? null)}, {fmt(t.ci?.[1] ?? null)}] · {t.equal_var ? 'Student' : 'Welch'} · 대립가설 {t.alternative} · {verdict}</>}
        </td></tr></tfoot>
      </table>
      {t.posthoc && t.posthoc.length > 0 && (
        <table className="tbl cmp">
          <thead><tr><th>Tukey 사후검정 (쌍)</th><th>평균 차이</th><th>{Math.round((1 - t.alpha) * 100)}% 신뢰구간</th><th>조정 p-value</th></tr></thead>
          <tbody>{t.posthoc.map((x) => (
            <tr key={x.pair} className={x.reject ? 'sig' : ''}>
              <td>{x.pair}</td><td>{fmt(x.diff)}</td><td>[{fmt(x.lower)}, {fmt(x.upper)}]</td>
              <td>{x.p_adj < 1e-12 ? '< 1e-12' : fmt(x.p_adj)}{x.reject ? ' *' : ''}</td>
            </tr>
          ))}</tbody>
        </table>
      )}
    </>
  )
}

function CvTable({ cv, test }: { cv: NonNullable<Experiment['result']>['cv'] & object; test: Record<string, number> }) {
  const keys = Object.keys(cv.mean)
  const folds = cv.scores.map((_, i) => i + 1)
  return (
    <div className="cv-box">
      <h4>{cv.folds}겹 교차검증 <span className="muted">— 데이터를 {cv.folds}조각으로 나눠 한 조각씩 돌아가며 검증</span></h4>
      <table className="tbl cmp">
        <thead>
          <tr><th>지표</th>{folds.map((k) => <th key={k}>조각 {k}</th>)}<th>평균 ± 표준편차</th><th>한 번 나눈 테스트</th></tr>
        </thead>
        <tbody>
          {keys.map((m) => {
            const mean = cv.mean[m], sd = cv.std[m], t = test[m]
            const out = mean != null && sd != null && t != null && sd > 0 && Math.abs(t - mean) > 1.5 * sd
            return (
              <tr key={m}>
                <td>{METRIC_LABEL[m] ?? m}</td>
                {cv.scores.map((s, i) => <td key={i}>{s[m] == null ? '—' : fmt(s[m] as number)}</td>)}
                <td><b>{mean == null ? '—' : fmt(mean)}</b>{sd != null && <span className="muted"> ± {fmt(sd)}</span>}</td>
                <td className={out ? 'd-far' : ''} title={out ? '교차검증 평균에서 많이 벗어났습니다' : ''}>{t == null ? '—' : fmt(t)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function CodeView({ lang, code, expId, error, isPreview, onNotify }: { lang: 'python' | 'r'; code: string | null; expId?: number; error: string | null; isPreview: boolean; onNotify: (m: string) => void }) {
  const [copied, setCopied] = useState(false)
  const [launching, setLaunching] = useState(false)
  if (error) return <div className="error-box"><b>코드를 만들 수 없습니다</b><p>{error}</p></div>
  if (!code) return <div className="empty">데이터·타겟·알고리즘을 고르면 코드가 생성됩니다.</div>
  const copy = async () => {
    await navigator.clipboard.writeText(code)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }
  const download = () => {
    if (expId) { window.location.href = api.codeUrl(expId, lang); return }
    const blob = new Blob([code], { type: 'text/plain;charset=utf-8' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `hermes_preview.${lang === 'python' ? 'py' : 'R'}`
    a.click()
    URL.revokeObjectURL(a.href)
  }
  const launch = async (target: 'console' | 'rstudio' = 'console') => {
    if (!expId) return
    setLaunching(true)
    try {
      if (target === 'rstudio') {
        await api.openRStudio(expId)
        onNotify('RStudio를 여는 중입니다 — 실험 폴더가 프로젝트로 열리고 experiment.R이 편집기에 뜹니다. [Source]로 실행하세요')
      } else {
        await api.openConsole(expId, lang)
        onNotify(`${lang === 'python' ? 'Python' : 'R'} 콘솔 창을 열었습니다 — 실행이 끝나면 그 창에서 변수를 이어서 다룰 수 있습니다`)
      }
    } catch (e) {
      onNotify((e as Error).message)
    } finally {
      setTimeout(() => setLaunching(false), 1500) // 연달아 눌러 창이 여러 개 뜨지 않게
    }
  }
  return (
    <div className="code-wrap">
      <div className="code-bar">
        <span className="muted">{isPreview ? '미리보기 — 실행하면 이 코드가 그대로 실행됩니다' : lang === 'python' ? '헤르메스가 실제로 실행한 코드' : 'Python과 같은 설정의 R 코드 · [⇄ Python vs R] 탭에서 실제로 실행해 비교할 수 있습니다'}</span>
        {expId && !isPreview && (
          <button className="primary" onClick={() => launch()} disabled={launching}
            title={lang === 'python' ? '새 창에서 python -i로 실행합니다. 끝나면 >>> 에서 변수(model, df …)를 이어서 쓸 수 있습니다' : '새 R 콘솔 창에서 실행합니다. 끝나면 > 에서 변수를 이어서 쓸 수 있습니다'}>
            {launching ? '여는 중…' : `▶ ${lang === 'python' ? 'Python' : 'R'} 콘솔에서 실행`}
          </button>
        )}
        {expId && !isPreview && lang === 'r' && (
          <button onClick={() => launch('rstudio')} disabled={launching}
            title="실험 폴더를 RStudio 프로젝트로 열고 experiment.R을 편집기에 띄웁니다 (데이터 파일이 같은 폴더에 있어 바로 실행 가능)">
            RStudio로 열기
          </button>
        )}
        <button onClick={copy}>{copied ? '복사됨 ✓' : '복사'}</button>
        <button onClick={download}>.{lang === 'python' ? 'py' : 'R'} 다운로드</button>
      </div>
      <pre className="code"><code dangerouslySetInnerHTML={{ __html: highlight(code, lang) }} /></pre>
    </div>
  )
}

// 해설 문장에 나온 말로 근거 그래프를 찾는다 (첫 번째로 맞는 것 하나)
// 이름이 여럿이면 앞에서부터 있는 카드를 쓴다 (이진/다중 분류, 회귀/시계열에서 카드 이름이 다름)
const CHART_HINTS: [RegExp, string][] = [
  [/임계값|기준 확률/, '임계값_탐색'], [/보정|확률을 믿/, '확률_보정'], [/PR-?AUC|정밀도|재현율/, 'PR_곡선|클래스별_성능'],
  [/AUC|ROC/, 'ROC_곡선|클래스별_ROC'], [/혼동|헷갈|오분류/, '혼동행렬'], [/잔차|오차가 (?:한쪽|커)/, '잔차_플롯|잔차_ACF'],
  [/R²|RMSE|MAE|예측이 실제/, '실제_vs_예측'], [/순열 중요도/, '순열_중요도'], [/중요도|중요한 변수|영향이 큰/, '변수_중요도'],
  [/부분의존|PDP/, '부분의존도'], [/데이터를 (?:더|늘)/, '데이터크기_학습곡선'], [/폴드|교차검증/, '교차검증_폴드'],
  [/계수|신뢰구간/, '계수_신뢰구간'], [/실루엣/, '실루엣_그림'], [/생존|위험비|로그순위/, '생존곡선'], [/계절|추세/, '시계열_분해'],
]
const chartFor = (t: string) => CHART_HINTS.find(([re]) => re.test(t))?.[1]

function HermesView({ exp, onShowChart }: { exp: Experiment | null; onShowChart: (name: string) => void }) {
  if (!exp) return <div className="empty">실행 후 헤르메스가 결과를 해석하고 다음 실험을 제안합니다.</div>
  const h = exp.hermes
  if (!h.headline) return <LegacyHermes exp={exp} />
  const li = (t: string, i: number) => <li key={i} dangerouslySetInnerHTML={{ __html: md(t) }} />
  // 결과 해석 문장에만 근거 그래프 링크 (알고리즘 설명·제안 문장에는 달지 않음)
  const liChart = (t: string, i: number) => {
    const c = chartFor(t)
    return (
      <li key={i}>
        <span dangerouslySetInnerHTML={{ __html: md(t) }} />
        {c && <button className="link-btn chart-link" onClick={() => onShowChart(c)}>→ 그래프 보기</button>}
      </li>
    )
  }
  return (
    <div className="hermes-view hx">
      <div className="hx-head">
        <div className="avatar">⚚</div>
        <div>
          <p className="hx-headline" dangerouslySetInnerHTML={{ __html: md(h.headline) }} />
          {!!h.badges?.length && (
            <div className="hx-badges">
              {h.badges.map((b) => <span key={b.label} className={`hx-badge ${b.tone}`}><small>{b.label}</small><b>{b.value}</b></span>)}
            </div>
          )}
        </div>
      </div>

      <section className="hx-card">
        <h4>📊 결과 해석</h4>
        <ul>{(h.results ?? []).map(liChart)}</ul>
      </section>

      {!!h.hyperparams?.length && (
        <section className="hx-card">
          <h4>⚙ 하이퍼파라미터의 의미</h4>
          <table className="hx-hp">
            <thead><tr><th>설정</th><th>값</th><th>무엇을 조절하나</th><th>이번 값의 효과</th></tr></thead>
            <tbody>
              {h.hyperparams.map((p) => (
                <tr key={p.key}>
                  <td><b>{p.label}</b><code>{p.key}</code></td>
                  <td className="v">{p.value}{p.tuned && <span className="hx-tuned" title="자동 탐색으로 고른 값">🎯</span>}</td>
                  <td>{p.meaning}</td>
                  <td className="c">{p.comment}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {h.why && (
        <section className="hx-card">
          <h4>💡 왜 이 모델인가</h4>
          <p className="hx-how">{h.why.how}</p>
          <div className="hx-cols">
            {!!h.why.strengths.length && <div><h5>강점</h5><ul className="ok">{h.why.strengths.map(li)}</ul></div>}
            {!!h.why.good_when.length && <div><h5>이럴 때 잘 맞아요</h5><ul className="ok">{h.why.good_when.map(li)}</ul></div>}
          </div>
          {h.why.context.map((t) => <p key={t} className="hx-ctx">{t}</p>)}
        </section>
      )}

      <section className="hx-card">
        <h4>⚠ 문제점과 개선점</h4>
        {h.issues?.length ? (
          <>
            <h5>이번 결과에서 발견</h5>
            <ul className="hx-issues">
              {h.issues.map((x, i) => (
                <li key={i}><span dangerouslySetInnerHTML={{ __html: md(x.issue) }} /><em>→ <span dangerouslySetInnerHTML={{ __html: md(x.fix) }} /></em></li>
              ))}
            </ul>
          </>
        ) : <p className="hx-none">✓ 이번 결과에서 뚜렷한 문제(과적합·분할 운·누수 의심 등)는 보이지 않습니다.</p>}
        {!!h.limits?.length && (
          <>
            <h5>이 모델의 일반적인 한계</h5>
            <ul className="hx-issues soft">
              {h.limits.map((x, i) => <li key={i}><span>{x.issue}</span><em>→ {x.fix}</em></li>)}
            </ul>
          </>
        )}
      </section>

      {!!h.tries?.length && (
        <section className="hx-card">
          <h4>🧪 해볼 만한 시도</h4>
          <ol className="hx-tries">{h.tries.map(li)}</ol>
        </section>
      )}
      <p className="muted">규칙 기반 해설이며 모든 수치는 실행 결과에서 가져옵니다. 더 깊은 질문은 [💬 헤르메스와 대화] 탭에서 할 수 있습니다.</p>
    </div>
  )
}

function LegacyHermes({ exp }: { exp: Experiment }) {
  return (
    <div className="hermes-view">
      <div className="hermes-say">
        <div className="avatar">⚚</div>
        <div>
          <ul>{exp.hermes.points.map((t, i) => <li key={i} dangerouslySetInnerHTML={{ __html: md(t) }} />)}</ul>
          {exp.hermes.suggestions.length > 0 && (
            <>
              <h4>다음 실험 제안</h4>
              <ul className="sugg">{exp.hermes.suggestions.map((t, i) => <li key={i} dangerouslySetInnerHTML={{ __html: md(t) }} />)}</ul>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

function RefsView({ algo, onAsk, canAsk }: { algo: Algorithm | undefined; onAsk: () => void; canAsk: boolean }) {
  return (
    <div className="refs">
      <h4>알고리즘 원전 · {algo?.name ?? '—'}</h4>
      <ul>
        {(algo?.references ?? []).map((r, i) => (
          <li key={i}>
            <span className="badge">{r.type === 'paper' ? '논문' : r.type === 'book' ? '도서' : '문서'}</span>{' '}
            {r.url ? <a href={r.url} target="_blank" rel="noreferrer">{r.title}</a> : r.doi ? <a href={`https://doi.org/${r.doi}`} target="_blank" rel="noreferrer">{r.title}</a> : r.title}
            {r.authors && <span className="muted"> — {r.authors}{r.year ? ` (${r.year})` : ''}</span>}
          </li>
        ))}
      </ul>
      <div className="ask-refs">
        <div>
          <b>Kaggle · GitHub · 논문에서 비슷한 문제 찾기</b>
          <p className="muted">헤르메스가 현재 데이터·타겟·알고리즘에 맞는 자료를 웹에서 찾아 링크와 바로 써볼 아이디어를 정리합니다. 검색어에는 데이터 값을 넣지 않습니다.</p>
        </div>
        <button disabled={!canAsk} onClick={onAsk}>🔎 헤르메스에게 레퍼런스 찾기</button>
      </div>
    </div>
  )
}

function md(s: string): string {
  const esc = s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
  return esc.replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
}

function TuneRView({ t, r }: { t: Tuning; r: TuneR }) {
  if (r.status !== 'success' || !r.rows) {
    return <div className="bad-text small">R 실행 실패: {r.error ?? '결과가 없습니다'}<details><summary>로그</summary><pre className="code">{r.log}</pre></details></div>
  }
  const keys = Object.keys(t.search)
  const pyBest = r.rows.reduce((b, x, i) => (x.python != null && (b < 0 || x.python > (r.rows![b].python ?? -Infinity)) ? i : b), -1)
  const rho = r.spearman
  const verdict = r.same_best == null
    ? { tone: 'warn', text: '두 언어 모두 점수가 나온 후보가 2개 미만이라 순위를 비교할 수 없습니다' }
    : r.same_best
      ? { tone: 'good', text: 'R도 같은 후보를 최적으로 골랐습니다' }
      : { tone: 'warn', text: 'R은 다른 후보를 최적으로 골랐습니다 — 상위 후보끼리 점수 차가 작으면 구현 차이(난수·알고리즘 세부)로 순서가 바뀔 수 있습니다' }
  const rVals = r.rows.map((x) => x.r).filter((v): v is number => v != null)
  const ties = rVals.length - new Set(rVals.map((v) => v.toFixed(10))).size
  const ignored = r.r_ignored ?? []
  const sameAs = r.r_same_as ?? []
  const nSame = sameAs.filter((s) => s != null).length
  return (
    <div className="tune-r-body">
      <p className={`small ${verdict.tone === 'good' ? 'good-text' : 'warn-text'}`}>
        {verdict.text}. 순위 상관(스피어만) {rho == null ? '—' : fmt(rho, 3)}{rho != null && (rho >= 0.8 ? ' (순위가 거의 같음)' : rho >= 0.5 ? ' (대체로 비슷)' : ' (순위가 꽤 다름)')}
        {' '}· R {r.runtime_sec}초{!r.same_folds && t.method !== 'halving' && ' · 조각 정보가 없어 R이 조각을 새로 나눴습니다'}
        {t.method === 'halving' && ' · Halving은 Python 점수가 마지막 단계 행 수 기준이고 R은 학습 데이터 전체 기준입니다'}
        {ties > 0 && nSame === 0 && ignored.length === 0 && ` · R 점수가 똑같은 후보가 ${ties + 1}개 이상 있습니다`}
      </p>
      {ignored.length > 0 && (
        <p className="small muted">
          R 버전이 쓰지 않는 하이퍼파라미터: {ignored.map((g) => `${g.label}(${g.key})`).join(', ')} — 값을 바꿔도 R 모델 코드가 같습니다.
          {' '}이 값만 다른 후보는 R에서 같은 모델이라 점수가 똑같고, Python과 순위가 갈리는 원인이 됩니다.
          {nSame > 0 && ` 후보 ${r.rows.length}개 중 ${nSame}개가 앞쪽 후보와 R에서 같은 모델입니다 (표의 '= 후보 N').`}
        </p>
      )}
      <table className="tbl cmp">
        <thead><tr><th>후보</th><th>Python CV</th><th>R CV (± 표준편차)</th>{keys.map((k) => <th key={k}>{k}</th>)}</tr></thead>
        <tbody>
          {r.rows.map((x, i) => (
            <tr key={i} className={i === r.r_best_index ? 'sig' : x.current ? 'cur' : ''}>
              <td>{i + 1}{i === pyBest ? ' Py 최적' : ''}{i === r.r_best_index ? ' R 최적' : ''}{x.current ? ' (현재)' : ''}
                {sameAs[i] != null && <span className="muted" title="R 모델 코드가 이 후보와 똑같습니다"> = 후보 {sameAs[i]! + 1}</span>}</td>
              <td>{fmt(x.python)}</td>
              <td>{x.r == null ? '학습 실패' : <>{fmt(x.r)} ± {fmt(x.r_sd)}</>}</td>
              {keys.map((k) => <td key={k} className="muted" style={ignored.some((g) => g.key === k) ? { textDecoration: 'line-through' } : undefined}
                title={ignored.some((g) => g.key === k) ? 'R 버전은 이 값을 쓰지 않습니다' : undefined}>{typeof x.params[k] === 'number' ? fmt(x.params[k] as number, 4) : String(x.params[k] ?? '')}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
