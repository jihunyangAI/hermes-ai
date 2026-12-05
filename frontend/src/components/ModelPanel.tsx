import type React from 'react'
import { useEffect, useState } from 'react'
import type { Algorithm, ComponentStatus, HPVal, HyperParam, Part, SearchOverride, Task, TuneKind, TuneMethod, TuneOptions } from '../api'
import { TASK_LABEL, TUNE_METHODS, TUNE_SCORING, api } from '../api'

type HPValue = number | string | boolean

interface Props {
  parts: Part[]
  partId: string
  onPart: (id: string) => void
  algoId: string
  onAlgo: (a: Algorithm) => void
  availability: (a: Algorithm) => string | null // null = 사용 가능, 문자열 = 비활성 사유
  advice: Record<string, { level: 'recommended' | 'not_recommended'; reason: string }> // 헤르메스의 목표 기준 평가
  hp: Record<string, HPValue>
  onHp: (key: string, v: HPValue) => void
  onResetHp: () => void
  task: Task
  onTune: (o: TuneOptions) => void
  tuneBlocked: string | null // null = 탐색 가능, 문자열 = 불가 사유
  tuneKind: TuneKind
}

// 파트마다 고유 색: 탭·선택된 모델 카드에 써서 지금 어느 파트를 보고 있는지 바로 구분
const PART_COLOR: Record<string, string> = {
  statistics: '#3451d1', machine_learning: '#1e8a6e', neural_network: '#7a5cd6', unsupervised: '#c26a1d',
  reduction: '#0e7c9a', feature: '#b8527a', timeseries: '#a87a1e', survival: '#c43d4e',
}

export function ModelPanel(p: Props) {
  const part = p.parts.find((x) => x.id === p.partId)
  const algo = part?.algorithms.find((a) => a.id === p.algoId) ?? p.parts.flatMap((x) => x.algorithms).find((a) => a.id === p.algoId)
  const params = (algo?.hyperparameters ?? []).filter((h) => !h.tasks || h.tasks.includes(p.task))
  const [nIter, setNIter] = useState(20)
  const [method, setMethod] = useState<TuneMethod>('random')
  const [scoring, setScoring] = useState('')
  const [prune, setPrune] = useState(false)
  const tunable = algo?.template === 'ml' && params.some((h) => h.search && h.search.length > 1)
  const scorings = TUNE_SCORING[p.tuneKind]
  const score = scorings.some((s) => s.id === scoring) ? scoring : scorings[0].id // 문제 종류가 바뀌면 기본 기준으로
  const [edits, setEdits] = useState<{ algo: string; v: Record<string, RangeEdit> }>({ algo: '', v: {} }) // 사용자가 고친 탐색 범위 (모델이 바뀌면 버림)
  const searchParams = params.filter((h) => h.search && h.search.length > 1)
  const m0 = TUNE_METHODS.find((x) => x.id === method)!
  const editKey = `${algo?.id}|${m0.range ? 'range' : 'list'}` // 목록 방식 ↔ 범위 방식을 바꾸면 고친 내용은 버림 (입력 모양이 다름)
  const ed = edits.algo === editKey ? edits.v : {}
  const built = buildOverride(searchParams, ed, !!m0.range, p.hp)
  const listLen = (h: HyperParam) => (built.override?.[h.key] && Array.isArray(built.override[h.key]) ? (built.override[h.key] as HPVal[]).length : h.search?.length ?? 1)
  const gridSize = searchParams.reduce((n, h) => n * listLen(h), 1)
  const GRID_MAX = 500
  const m = TUNE_METHODS.find((x) => x.id === method)!
  const tuneOff = p.tuneBlocked ?? built.error ?? (method === 'grid' && gridSize > GRID_MAX ? `격자 조합이 ${gridSize.toLocaleString()}개로 너무 많습니다 (최대 ${GRID_MAX}). 다른 방식을 고르세요.` : null)
  const setEdit = (k: string, e: RangeEdit | null) => {
    const v = { ...ed }
    if (e) v[k] = e
    else delete v[k]
    setEdits({ algo: editKey, v })
  }

  return (
    <section className="panel model-panel">
      <header className="panel-head">
        <span className="step">2</span>
        <h2>모델</h2>
      </header>

      <div className="tabs part-tabs">
        {p.parts.map((x) => (
          <button key={x.id} className={x.id === p.partId ? 'on' : ''} onClick={() => p.onPart(x.id)} title={x.description}
            style={{ '--c': PART_COLOR[x.id] ?? 'var(--signal)' } as React.CSSProperties}>
            {x.name}{x.algorithms.some((a) => p.advice[a.id]?.level === 'recommended' && !p.availability(a)) && <span className="star"> ★</span>}
          </button>
        ))}
        <button className="add" disabled title="파트 추가 (비지도·시계열·딥러닝은 다음 단계)">+</button>
      </div>
      {part && <p className="muted part-desc">{part.description}</p>}

      <ul className="algo-list" style={{ '--c': PART_COLOR[p.partId] ?? 'var(--signal)' } as React.CSSProperties}>
        {part?.algorithms.map((a) => {
          const reason = p.availability(a)
          const adv = reason ? undefined : p.advice[a.id]
          const cls = adv?.level === 'not_recommended' ? ' dim' : adv?.level === 'recommended' ? ' rec' : ''
          return (
            <li key={a.id}>
              <button
                className={`algo ${a.id === p.algoId ? 'on' : ''}${cls}`}
                disabled={!!reason}
                onClick={() => p.onAlgo(a)}
                title={reason ?? (adv ? `헤르메스: ${adv.reason}` : a.description)}
              >
                <span className="algo-name">{adv?.level === 'recommended' && <span className="star">★ </span>}{a.name}</span>
                <span className="algo-tasks">
                  {a.template === 'ts_anomaly' ? <span className="badge t-anomaly">시계열 이상 탐지</span> : a.tasks.map((t) => <span key={t} className={`badge t-${t}`}>{TASK_LABEL[t]}</span>)}
                </span>
                {reason && <span className="algo-why">{reason}</span>}
                {adv && <span className={`algo-adv ${adv.level}`}>{adv.level === 'recommended' ? '추천' : '비추천'} · {adv.reason}</span>}
              </button>
            </li>
          )
        })}
      </ul>

      <header className="panel-head sub">
        <span className="step">3</span>
        <h2>하이퍼파라미터</h2>
        {params.length > 0 && <button className="link" onClick={p.onResetHp}>기본값으로</button>}
      </header>
      {algo && <p className="muted">{algo.description}</p>}
      {algo?.requires?.map((c) => <RequiresBox key={`${algo.id}-${c}`} id={c} />)}
      {algo?.r_support === false && <p className="muted py-only">ⓘ Python 전용 모델 — R 코드와 Python vs R 비교는 없습니다.</p>}
      {tunable && (
        <div className="tune-box" title={tuneOff ?? '학습 데이터 교차검증으로 후보 조합을 비교한 뒤, 가장 좋은 값으로 실험을 실행합니다'}>
          <div>
            <b>🎯 자동 탐색</b>
            <span className="muted"> — 여러 조합을 교차검증으로 비교해 최적값으로 실행</span>
          </div>
          <label className="tune-field">
            <span>방식</span>
            <select value={method} onChange={(e) => setMethod(e.target.value as TuneMethod)}>
              <optgroup label="후보 목록에서">
                {TUNE_METHODS.filter((x) => !x.range).map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}
              </optgroup>
              <optgroup label="범위 안에서 (Optuna)">
                {TUNE_METHODS.filter((x) => x.range).map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}
              </optgroup>
            </select>
          </label>
          <p className="muted small tune-help">{m.help}</p>
          <label className="tune-field">
            <span>기준</span>
            <select value={score} onChange={(e) => setScoring(e.target.value)}>
              {scorings.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
            </select>
          </label>
          {m.range && (
            <label className="check tune-prune" title="폴드마다 중간 점수를 보고, 다른 조합보다 확연히 나쁘면 나머지 폴드를 건너뜁니다 (Hyperband). 중단된 조합은 순위에서 빠집니다.">
              <input type="checkbox" checked={prune} onChange={(e) => setPrune(e.target.checked)} /> 가망 없는 조합은 일찍 중단 (Hyperband)
            </label>
          )}
          <details className="tune-ranges">
            <summary>탐색 범위 {Object.keys(ed).length ? <b>· {Object.keys(ed).length}개 고침</b> : <span className="muted">· 기본값</span>}</summary>
            <p className="muted small">{m.range ? '수치는 최소~최대 사이에서, 선택형은 체크한 값 중에서 고릅니다.' : '쉼표로 구분한 후보 값 중에서 고릅니다.'} 제어판과 같은 허용 범위를 벗어나면 실행 전에 알려 줍니다.</p>
            {searchParams.map((h) => (
              <RangeRow key={h.key} h={h} range={!!m.range} cur={p.hp[h.key] ?? h.default} edit={ed[h.key]} onEdit={(e) => setEdit(h.key, e)} />
            ))}
            {Object.keys(ed).length > 0 && <button className="link small" onClick={() => setEdits({ algo: '', v: {} })}>기본 범위로 되돌리기</button>}
          </details>
          <div className="tune-row">
            {method === 'grid' ? (
              <span className={`tune-grid ${gridSize > GRID_MAX ? 'bad-text' : 'muted'}`}>모든 조합 {gridSize.toLocaleString()}개</span>
            ) : (
              <select value={nIter} onChange={(e) => setNIter(+e.target.value)} aria-label="조합 수">
                <option value={10}>빠르게 ({method === 'halving' ? '30후보' : '10조합'})</option>
                <option value={20}>보통 ({method === 'halving' ? '60후보' : '20조합'})</option>
                <option value={40}>넓게 ({method === 'halving' ? '120후보' : '40조합'})</option>
              </select>
            )}
            <button disabled={!!tuneOff} onClick={() => p.onTune({ nIter, method, scoring: score, prune: prune && !!m.range, override: built.override })}>탐색 후 실행</button>
          </div>
          {tuneOff && !p.tuneBlocked && <p className="bad-text small">{tuneOff}</p>}
        </div>
      )}
      <div className="hp-list">
        {params.map((h) => <HpControl key={h.key} h={h} value={p.hp[h.key] ?? h.default} onChange={(v) => p.onHp(h.key, v)} />)}
        {algo && params.length === 0 && <p className="muted">조정할 하이퍼파라미터가 없습니다.</p>}
      </div>
    </section>
  )
}

function HpControl({ h, value, onChange }: { h: HyperParam; value: HPValue; onChange: (v: HPValue) => void }) {
  const num = typeof value === 'number' ? value : Number(value)
  const outOfRange = (h.type === 'int' || h.type === 'float') && ((h.min !== undefined && num < h.min) || (h.max !== undefined && num > h.max))
  return (
    <div className={`hp ${outOfRange ? 'bad' : ''}`} title={h.help}>
      <div className="hp-label">
        <span>{h.label}</span>
        <code>{h.key}</code>
      </div>
      {h.type === 'bool' && (
        <label className="toggle">
          <input type="checkbox" checked={Boolean(value)} onChange={(e) => onChange(e.target.checked)} />
          <span>{value ? '켜짐' : '꺼짐'}</span>
        </label>
      )}
      {h.type === 'enum' && (
        <div className="seg">
          {h.options!.map((o) => (
            <button key={o} className={value === o ? 'on' : ''} onClick={() => onChange(o)}>{o}</button>
          ))}
        </div>
      )}
      {(h.type === 'int' || h.type === 'float') && (
        <div className="hp-num">
          {h.widget === 'slider' && (
            <input type="range" min={h.min} max={h.max} step={h.step ?? (h.type === 'int' ? 1 : 0.01)} value={num}
              onChange={(e) => onChange(+e.target.value)} />
          )}
          <input type="number" min={h.min} max={h.max} step={h.step ?? (h.type === 'int' ? 1 : 0.01)} value={num}
            onChange={(e) => onChange(h.type === 'int' ? Math.trunc(+e.target.value) : +e.target.value)} />
        </div>
      )}
      {h.help && <div className="hp-help">{h.help}</div>}
      {outOfRange && <div className="hp-err">허용 범위: {h.min} ~ {h.max}</div>}
    </div>
  )
}

/** 선택 설치 구성요소(PyTorch 등)가 필요한 모델: 설치 상태를 보여 주고 [설치] 버튼으로 헤르메스 전용 환경에 설치 */
function RequiresBox({ id }: { id: string }) {
  const [st, setSt] = useState<ComponentStatus | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    let alive = true
    let timer: number | undefined
    const poll = async () => {
      try {
        const s = (await api.components())[id]
        if (!alive) return
        setSt(s)
        if (s?.installing) timer = window.setTimeout(poll, 2000)
      } catch (e) {
        if (!alive) return
        setErr((e as Error).message)
        timer = window.setTimeout(poll, 5000) // 엔진 재시작 등으로 실패해도 계속 확인
      }
    }
    poll()
    return () => { alive = false; window.clearTimeout(timer) }
  }, [id, st?.installing])
  if (!st) return err ? <div className="requires-box bad">{err}</div> : null
  if (st.installed) return <p className="muted">✓ {st.name} {st.version} 설치됨</p>
  const install = async () => {
    setErr(null)
    try {
      await api.installComponent(id)
      setSt({ ...st, installing: true, error: null })
    } catch (e) {
      setErr((e as Error).message)
    }
  }
  const lastLine = st.log.trim().split(/\r?\n/).pop() ?? ''
  return (
    <div className="requires-box">
      <div><b>{st.name}이(가) 필요합니다</b> <span className="muted">— 처음 한 번만 설치합니다 ({st.size}, 인터넷 필요)</span></div>
      {st.installing ? (
        <div className="requires-progress"><span className="spinner" /> 설치 중… <span className="muted">{err ? `(상태 확인 실패: ${err})` : lastLine.slice(0, 80)}</span></div>
      ) : (
        <button className="primary" onClick={install}>{st.name} 설치</button>
      )}
      {(st.error || err) && <div className="bad">{st.error || err}</div>}
    </div>
  )
}


// ---------------------------------------------------------- 자동 탐색 범위 편집
type RangeEdit = { list?: string; low?: string; high?: string; picks?: string[] }
const isNum = (h: HyperParam) => h.type === 'int' || h.type === 'float'
/** '0 = 제한 없음' 같은 특수값이 있는 정수는 범위 방식에서도 후보 목록으로 (서버 tune_space와 같은 규칙) */
const zeroSpecial = (h: HyperParam) => (h.search ?? []).includes(0) && (h.type === 'int' || /0\s?=/.test(h.label))
const fmtV = (v: HPVal) => String(v)

/** 고친 항목만 서버로 (안 고친 하이퍼파라미터는 레지스트리 후보 그대로). 잘못 쓴 값은 버튼을 막고 이유를 보여 준다. */
/** 범위 방식의 기본 최소~최대 = 후보 목록 + 현재 값 (서버 tune_space와 같게: 첫 시험인 현재 설정이 범위 안에 들도록) */
function defaultRange(h: HyperParam, cur: HPVal | undefined): [number, number] {
  const xs = [...(h.search as number[]), ...(typeof cur === 'number' ? [cur] : [])]
  return [Math.max(Math.min(...xs), h.min ?? -Infinity), Math.min(Math.max(...xs), h.max ?? Infinity)]
}

function buildOverride(hs: HyperParam[], ed: Record<string, RangeEdit>, range: boolean, hp: Record<string, HPVal>): { override?: SearchOverride; error?: string } {
  const out: SearchOverride = {}
  for (const h of hs) {
    const e = ed[h.key]
    if (!e) continue
    if (!isNum(h)) {
      const picks = e.picks ?? (h.search ?? []).map(fmtV)
      const vals = (h.search ?? []).filter((v) => picks.includes(fmtV(v)))
      if (vals.length < 2) return { error: `${h.label}: 후보를 2개 이상 고르세요.` }
      out[h.key] = vals
    } else if (range && !zeroSpecial(h)) {
      if (e.low?.trim() === '' || e.high?.trim() === '') return { error: `${h.label}: 최솟값과 최댓값을 모두 넣으세요.` }
      const [dlo, dhi] = defaultRange(h, hp[h.key] ?? h.default)
      const lo = Number(e.low ?? dlo), hi = Number(e.high ?? dhi)
      if (!Number.isFinite(lo) || !Number.isFinite(hi) || !(lo < hi)) return { error: `${h.label}: 최솟값이 최댓값보다 작은 숫자여야 합니다.` }
      if ((h.min != null && lo < h.min) || (h.max != null && hi > h.max)) return { error: `${h.label}: 허용 범위 ${h.min ?? '-∞'} ~ ${h.max ?? '∞'} 안에서 정하세요.` }
      if (h.type === 'int' && (!Number.isInteger(lo) || !Number.isInteger(hi))) return { error: `${h.label}: 정수만 쓸 수 있습니다.` }
      out[h.key] = { low: lo, high: hi }
    } else {
      const parts = (e.list ?? '').split(/[,\s]+/).filter(Boolean)
      const nums = parts.map(Number)
      if (nums.some((x) => !Number.isFinite(x))) return { error: `${h.label}: 숫자를 쉼표로 구분해 쓰세요.` }
      if (h.type === 'int' && nums.some((x) => !Number.isInteger(x))) return { error: `${h.label}: 정수만 쓸 수 있습니다.` }
      if (nums.some((x) => (h.min != null && x < h.min) || (h.max != null && x > h.max))) return { error: `${h.label}: 허용 범위 ${h.min ?? '-∞'} ~ ${h.max ?? '∞'} 안의 값만 쓸 수 있습니다.` }
      const uniq = [...new Set(nums)]
      if (uniq.length < 2) return { error: `${h.label}: 서로 다른 값을 2개 이상 넣으세요.` }
      out[h.key] = uniq
    }
  }
  return Object.keys(out).length ? { override: out } : {}
}

function RangeRow({ h, range, cur, edit, onEdit }: { h: HyperParam; range: boolean; cur: HPVal; edit?: RangeEdit; onEdit: (e: RangeEdit | null) => void }) {
  const s = h.search ?? []
  if (!isNum(h)) {
    const picks = edit?.picks ?? s.map(fmtV)
    return (
      <div className="range-row">
        <span title={`${h.label}${h.help ? ` — ${h.help}` : ''}`}>{h.label}</span>
        <span className="range-picks">
          {s.map((v) => (
            <label key={fmtV(v)} className="check">
              <input type="checkbox" checked={picks.includes(fmtV(v))}
                onChange={(e) => onEdit({ picks: e.target.checked ? [...picks, fmtV(v)] : picks.filter((x) => x !== fmtV(v)) })} />
              {fmtV(v)}
            </label>
          ))}
        </span>
      </div>
    )
  }
  const nums = s as number[]
  const bounds = `허용 ${h.min ?? '-∞'} ~ ${h.max ?? '∞'}`
  return (
    <div className="range-row" title={bounds}>
      <span title={`${h.label}${h.help ? ` — ${h.help}` : ''}`}>{h.label}</span>
      {range && !zeroSpecial(h) ? (
        <span className="range-lohi">
          <input type="number" aria-label={`${h.label} 최솟값`} value={edit?.low ?? String(defaultRange(h, cur)[0])} step={h.type === 'int' ? 1 : 'any'}
            onChange={(e) => onEdit({ ...edit, low: e.target.value })} />
          ~
          <input type="number" aria-label={`${h.label} 최댓값`} value={edit?.high ?? String(defaultRange(h, cur)[1])} step={h.type === 'int' ? 1 : 'any'}
            onChange={(e) => onEdit({ ...edit, high: e.target.value })} />
        </span>
      ) : (
        <input type="text" aria-label={`${h.label} 후보`} value={edit?.list ?? nums.join(', ')} onChange={(e) => onEdit({ ...edit, list: e.target.value })} />
      )}
      {edit && <button className="link small" title="이 항목을 기본 범위로" onClick={() => onEdit(null)}>↺</button>}
    </div>
  )
}
