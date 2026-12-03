import { useState } from 'react'
import type { Algorithm, ChatAction, Experiment, ExperimentResult, RRun, Tuning } from '../api'
import type { Chat } from '../useChat'
import { METRIC_LABEL, api, fmt } from '../api'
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
  onAskResult: (question: string) => void
  onRRun: (expId: number, r: RRun) => void
  onNotify: (msg: string) => void
  tuning: boolean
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
        {!p.running && p.tab === 'summary' && <Summary exp={exp} />}
        {!p.running && p.tab === 'summary' && exp && <AskHermes key={exp.id} exp={exp} stale={p.stale} canAsk={!!p.datasetId && !p.chat.busy} onAsk={p.onAskResult} />}
        {!p.running && p.tab === 'summary' && exp && !p.stale && <ModelPredict key={exp.id} exp={exp} running={p.running} onNotify={p.onNotify} />}
        {!p.running && (p.tab === 'python' || p.tab === 'r') && (
          <CodeView lang={p.tab} code={code?.[p.tab] ?? null} expId={showPreview ? undefined : exp?.id} error={showPreview ? p.previewError : null} isPreview={showPreview} onNotify={p.onNotify} />
        )}
        {!p.running && p.tab === 'compare' && (
          <RCompareView exp={exp} stale={p.stale} running={rRunning === exp?.id} busy={rRunning !== null} onRun={runR} />
        )}
        {!p.running && p.tab === 'hermes' && <HermesView exp={exp} />}
        {!p.running && p.tab === 'refs' && <RefsView algo={p.algo} onAsk={p.onAskReferences} canAsk={!!p.datasetId} />}
        {!p.running && p.tab === 'log' && <pre className="log">{exp ? exp.log || '(출력 없음)' : '실행하면 표준 출력과 오류가 여기에 표시됩니다.'}</pre>}
      </div>
    </section>
  )
}

const ASK_OK = ['이 결과를 쉽게 해석해 줘. 좋은 결과인지, 어떤 변수가 왜 중요했는지 알려줘', '성능을 더 올리려면 무엇을 바꿔 볼까?', '과적합이나 데이터 누수가 의심되는 부분이 있는지 확인해 줘']
const ASK_FAIL = ['이 실험이 왜 실패했는지 설명하고, 고치려면 설정을 어떻게 바꿔야 하는지 알려줘']

/** 결과 아래 [헤르메스에게 더 묻기] — 질문을 누르거나 직접 입력하면 헤르메스 탭에서 이 실험에 대해 답한다 */
function AskHermes({ exp, stale, canAsk, onAsk }: { exp: Experiment; stale: boolean; canAsk: boolean; onAsk: (q: string) => void }) {
  const [text, setText] = useState('')
  const ok = exp.status === 'success' && !!exp.result
  const ask = (q: string) => {
    if (!q.trim() || !canAsk) return
    onAsk(q.trim())
    setText('')
  }
  return (
    <div className="ask-hermes">
      <div className="ask-head">
        <b>헤르메스에게 더 묻기</b>
        <span className="muted">{stale ? `지금 화면의 실험 #${exp.id} 결과에 대해 답합니다 (바뀐 설정은 아직 실행 전)` : `실험 #${exp.id} 결과를 보고 답합니다`}</span>
      </div>
      <div className="ask-chips">
        {(ok ? ASK_OK : ASK_FAIL).map((q) => (
          <button key={q} disabled={!canAsk} onClick={() => ask(q)}>{q}</button>
        ))}
      </div>
      <form className="ask-input" onSubmit={(e) => { e.preventDefault(); ask(text) }}>
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="이 결과에 대해 궁금한 점을 직접 물어보세요 (예: fare가 왜 이렇게 중요해?)" />
        <button className="primary" type="submit" disabled={!canAsk || !text.trim()}>묻기</button>
      </form>
    </div>
  )
}

function Summary({ exp }: { exp: Experiment | null }) {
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
        {r.n_train !== undefined && <div className="metric alt"><div className="m-label">학습 / 테스트</div><div className="m-value small">{r.n_train} / {r.n_test}</div></div>}
      </div>

      {exp?.tuning && <TuningView t={exp.tuning} />}

      {r.cv && <CvTable cv={r.cv} test={r.metrics} />}

      {r.test && <GroupTest t={r.test} />}

      {r.coefficients && (
        <table className="tbl coef">
          <thead><tr><th>항</th><th>계수</th><th>표준오차</th><th>p-value</th><th>95% 신뢰구간</th>{r.coefficients[0]?.odds_ratio !== undefined && <th>오즈비</th>}</tr></thead>
          <tbody>
            {r.coefficients.map((c) => (
              <tr key={c.term} className={c.p_value != null && c.p_value < 0.05 ? 'sig' : ''}>
                <td>{c.term}</td><td>{fmt(c.coef)}</td><td>{fmt(c.std_err)}</td>
                <td>{fmt(c.p_value)}{c.p_value == null ? '' : c.p_value < 0.001 ? ' ***' : c.p_value < 0.01 ? ' **' : c.p_value < 0.05 ? ' *' : ''}</td>
                <td>[{fmt(c.ci_low)}, {fmt(c.ci_high)}]</td>
                {c.odds_ratio !== undefined && <td>{fmt(c.odds_ratio)}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {r.versions && <p className="muted versions">실행 환경: {Object.entries(r.versions).map(([k, v]) => `${k} ${v}`).join(' · ')}</p>}
    </div>
  )
}

const SCORE_LABEL: Record<string, string> = { roc_auc: 'ROC-AUC', accuracy: '정확도', r2: 'R²' }

function TuningView({ t }: { t: Tuning }) {
  const cur = t.trials.find((x) => x.current)?.params ?? {}
  const keys = Object.keys(t.search)
  const top = t.trials.slice(0, 10)
  const curRank = t.trials.findIndex((x) => x.current) + 1
  return (
    <div className="tuning">
      <div className="tuning-head">
        <b>🎯 자동 탐색</b> — 후보 {t.n_candidates}개 · 학습 데이터 {t.n_train}행 {t.folds}겹 교차검증 {SCORE_LABEL[t.scoring]} ·{' '}
        {t.current == null ? '현재 설정은 학습 실패' : <>현재 설정 {fmt(t.current)}</>} → <b>최적 {fmt(t.best)}</b>
        {t.current != null && <> ({t.best - t.current >= 0 ? '+' : ''}{fmt(t.best - t.current)})</>} · {t.runtime_sec}초
        {!!t.n_failed && <> · 실패 {t.n_failed}개 제외</>}
        <div className="muted small">탐색에는 테스트 데이터를 쓰지 않았습니다. 위 테스트 지표는 최적값으로 학습한 모델의 성능입니다.</div>
      </div>
      <table className="tbl cmp">
        <thead><tr><th>순위</th><th>CV {SCORE_LABEL[t.scoring]} (평균 ± 표준편차)</th>{keys.map((k) => <th key={k}>{k}</th>)}</tr></thead>
        <tbody>
          {top.map((x, i) => (
            <tr key={i} className={i === 0 ? 'sig' : x.current ? 'cur' : ''}>
              <td>{i + 1}{i === 0 ? ' 최적' : ''}{x.current ? ' (현재)' : ''}</td>
              <td>{x.mean == null ? '학습 실패' : <>{fmt(x.mean)} ± {fmt(x.std)}</>}</td>
              {keys.map((k) => <td key={k} className={x.params[k] !== cur[k] ? 'changed' : 'muted'}>{String(x.params[k])}</td>)}
            </tr>
          ))}
          {curRank > 10 && <tr className="cur"><td colSpan={2 + keys.length}>현재 설정은 {t.current == null ? '학습 실패' : `${curRank}위 (${fmt(t.current)})`}</td></tr>}
        </tbody>
      </table>
      <details className="tune-code">
        <summary>탐색 코드 보기 (Python)</summary>
        <pre className="code"><code dangerouslySetInnerHTML={{ __html: highlight(t.code, 'python') }} /></pre>
      </details>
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

function HermesView({ exp }: { exp: Experiment | null }) {
  if (!exp) return <div className="empty">실행 후 헤르메스가 결과를 해석하고 다음 실험을 제안합니다.</div>
  const h = exp.hermes
  if (!h.headline) return <LegacyHermes exp={exp} />
  const li = (t: string, i: number) => <li key={i} dangerouslySetInnerHTML={{ __html: md(t) }} />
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
        <ul>{(h.results ?? []).map(li)}</ul>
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
            <span className="badge">{r.type === 'paper' ? '논문' : '문서'}</span>{' '}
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
