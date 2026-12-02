import type { CompareRow, Experiment } from '../api'
import { METRIC_LABEL, api, fmt } from '../api'

interface Props {
  exp: Experiment | null
  stale: boolean
  running: boolean // 이 실험의 R 실행 중
  busy: boolean // 다른 실행(Python 실험 등) 중
  onRun: () => void
}

const LEVEL = {
  match: { icon: '✓', text: '일치', cls: 'ok' },
  close: { icon: '≈', text: '거의 같음', cls: 'near' },
  differ: { icon: '≠', text: '차이 있음', cls: 'diff' },
} as const

function bold(s: string): string {
  const esc = s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
  return esc.replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>').replace(/`([^`]+)`/g, '<code>$1</code>')
}

function diffCell(row: CompareRow) {
  if (row.diff == null) return <td className="muted">—</td>
  const scale = Math.max(1, Math.abs(row.python ?? 0), Math.abs(row.r ?? 0))
  const rel = Math.abs(row.diff) / scale
  const cls = rel <= 1e-6 ? 'd-same' : rel <= 0.02 ? 'd-near' : 'd-far'
  return <td className={cls}>{rel <= 1e-6 ? '일치' : (row.diff > 0 ? '+' : '') + fmt(row.diff)}</td>
}

function Table({ rows, head }: { rows: CompareRow[]; head: string }) {
  return (
    <table className="tbl cmp">
      <thead><tr><th>{head}</th><th>Python</th><th>R</th><th>R − Python</th></tr></thead>
      <tbody>
        {rows.map((m) => (
          <tr key={m.key}>
            <td>{METRIC_LABEL[m.key] ?? m.label}{m.r_term && m.r_term !== m.key && <span className="muted"> · R: {m.r_term}</span>}</td>
            <td>{m.python == null ? '—' : fmt(m.python)}</td>
            <td>{m.r == null ? '—' : fmt(m.r)}</td>
            {diffCell(m)}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export function RCompareView({ exp, stale, running, busy, onRun }: Props) {
  if (!exp) return <div className="empty">실험을 실행하면 같은 설정의 R 코드를 실제로 돌려 Python 결과와 나란히 비교할 수 있습니다.</div>
  if (exp.status !== 'success') return <div className="empty">Python 실행이 실패한 실험은 R과 비교할 수 없습니다.</div>
  const rr = exp.r_run
  const c = rr?.comparison

  const runBar = (
    <div className="cmp-bar">
      {running ? (
        <>
          <span className="spinner" /> <span>R로 실행 중… (Rscript)</span>
          <button className="ghost" onClick={() => api.cancelRun().catch(() => {})}>■ 중지</button>
        </>
      ) : (
        <>
          <button className="primary" onClick={onRun} disabled={busy}>
            {rr ? '↻ R로 다시 실행' : '▶ R로 실행해 비교'}
          </button>
          <span className="muted">
            {rr ? `실험 #${exp.id} · R ${rr.runtime_sec}s · ${rr.created_at.replace('T', ' ')}` : `실험 #${exp.id}의 R 코드를 같은 학습/테스트 행으로 실행합니다.`}
          </span>
        </>
      )}
      {stale && <span className="stale-tag">현재 설정이 아닌 실험 #{exp.id} 기준입니다</span>}
    </div>
  )

  if (!rr) {
    return (
      <div className="r-compare">
        {runBar}
        <div className="cmp-intro">
          <p><b>왜 비교하나요?</b> 같은 설정을 두 언어의 다른 구현으로 실행해 결과가 맞는지 교차 검증합니다.</p>
          <ul>
            <li>통계 모델(OLS·로지스틱·t-검정)은 결과가 <b>일치</b>해야 정상입니다. 다르면 전처리나 설정 차이를 의심할 수 있습니다.</li>
            <li>머신러닝은 라이브러리·난수가 달라 약간 다를 수 있습니다. 차이가 작으면 <b>구현에 흔들리지 않는 안정적인 모델</b>이라는 증거가 됩니다.</li>
          </ul>
          <p className="muted">PC에 설치된 R(Rscript)과 패키지를 사용합니다. 데이터는 이 PC 밖으로 나가지 않습니다.</p>
        </div>
      </div>
    )
  }

  if (rr.status !== 'success' || !c) {
    return (
      <div className="r-compare">
        {runBar}
        <div className="error-box"><b>R 실행 실패</b><p>{rr.error}</p></div>
        {rr.log && <details><summary>R 출력 보기</summary><pre className="log">{rr.log}</pre></details>}
      </div>
    )
  }

  const lv = LEVEL[c.verdict.level]
  return (
    <div className="r-compare">
      {runBar}
      <div className={`verdict ${lv.cls}`}>
        <div className="v-badge"><span>{lv.icon}</span>{lv.text}</div>
        <ul>{c.verdict.points.map((t, i) => <li key={i} dangerouslySetInnerHTML={{ __html: bold(t) }} />)}</ul>
      </div>

      <h4>테스트 성능{c.metrics.some((m) => m.key.startsWith('ci_')) ? ' · 검정 결과' : ''}</h4>
      <Table rows={c.metrics} head="지표" />

      {c.cv?.length > 0 && (<><h4>교차검증 평균 (같은 조각)</h4><Table rows={c.cv} head="지표" /></>)}

      {c.coefficients.length > 0 && (<><h4>계수</h4><Table rows={c.coefficients} head="항" /></>)}

      {c.train_metrics.length > 0 && (
        <details>
          <summary>학습 성능 비교</summary>
          <Table rows={c.train_metrics} head="지표" />
        </details>
      )}

      {c.feature_importance.length > 0 && (
        <details>
          <summary>R 변수 중요도 상위 {Math.min(10, c.feature_importance.length)}</summary>
          <p className="muted">R은 범주형 변수를 원-핫으로 나누지 않아, Python의 중요도와 변수 단위가 다를 수 있습니다.</p>
          <table className="tbl cmp">
            <tbody>{c.feature_importance.slice(0, 10).map((f) => <tr key={f.feature}><td>{f.feature}</td><td>{fmt(f.value)}</td></tr>)}</tbody>
          </table>
        </details>
      )}

      <p className="muted versions">
        {c.n.python[1] != null && <>학습/테스트 행: Python {c.n.python[0]}/{c.n.python[1]} · R {c.n.r[0]}/{c.n.r[1]} · </>}
        R 실행 환경: {Object.entries(rr.result?.versions ?? {}).map(([k, v]) => `${k} ${v}`).join(' · ')}
      </p>
      <details><summary>R 출력 보기</summary><pre className="log">{rr.log || '(출력 없음)'}</pre></details>
    </div>
  )
}
