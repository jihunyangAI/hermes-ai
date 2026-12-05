import type React from 'react'
import { useEffect, useState } from 'react'
import type { Algorithm, ComponentStatus, HyperParam, Part, Task, TuneKind, TuneMethod, TuneOptions } from '../api'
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
  const gridSize = params.filter((h) => h.search && h.search.length > 1).reduce((n, h) => n * (h.search?.length ?? 1), 1)
  const GRID_MAX = 500
  const m = TUNE_METHODS.find((x) => x.id === method)!
  const tuneOff = p.tuneBlocked ?? (method === 'grid' && gridSize > GRID_MAX ? `격자 조합이 ${gridSize.toLocaleString()}개로 너무 많습니다 (최대 ${GRID_MAX}). 다른 방식을 고르세요.` : null)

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
            <button disabled={!!tuneOff} onClick={() => p.onTune({ nIter, method, scoring: score, prune: prune && !!m.range })}>탐색 후 실행</button>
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
