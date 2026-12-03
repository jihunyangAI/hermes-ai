import { useRef, useState, type ReactNode } from 'react'
import type { Column, DatasetPayload, Example, Task } from '../api'
import { TASK_LABEL } from '../api'

interface Props {
  examples: Example[]
  payload: DatasetPayload | null
  loading: boolean
  onUpload: (f: File) => void
  onExample: (id: string) => void
  target: string
  onTarget: (t: string) => void
  task: Task
  onTask: (t: Task) => void
  groupMode: boolean
  group: string | null
  onGroup: (g: string) => void
  features: string[]
  onFeatures: (f: string[]) => void
  testSize: number
  onTestSize: (v: number) => void
  seed: number
  onSeed: (v: number) => void
  cvFolds: number
  onCvFolds: (v: number) => void
  groupLevels: [number, number]
  goalChat: ReactNode // 헤르메스에게 분석 목표 말하기
}

const KIND_BADGE: Record<Column['kind'], string> = {
  numeric: '수치',
  categorical: '범주',
  boolean: '참/거짓',
  datetime: '날짜',
}

export function DataPanel(p: Props) {
  const fileRef = useRef<HTMLInputElement>(null)
  const [drag, setDrag] = useState(false)
  const cols = p.payload?.profile.columns ?? []
  const targetCol = cols.find((c) => c.name === p.target)
  const n = p.payload?.profile.n_rows ?? 0

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDrag(false)
    const f = e.dataTransfer.files?.[0]
    if (f) p.onUpload(f)
  }

  const toggle = (name: string) =>
    p.onFeatures(p.features.includes(name) ? p.features.filter((x) => x !== name) : [...p.features, name])

  return (
    <section className="panel data-panel">
      <header className="panel-head">
        <span className="step">1</span>
        <h2>데이터</h2>
      </header>

      <div
        className={`dropzone ${drag ? 'drag' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={onDrop}
        onClick={() => fileRef.current?.click()}
        role="button"
        tabIndex={0}
      >
        <strong>CSV 업로드</strong>
        <span>파일을 끌어 놓거나 클릭 · UTF-8/CP949 · , ; 탭 자동 감지</span>
        <input
          ref={fileRef}
          type="file"
          accept=".csv,.tsv,.txt"
          hidden
          onChange={(e) => { const f = e.target.files?.[0]; if (f) p.onUpload(f); e.target.value = '' }}
        />
      </div>

      <label className="field">
        <span>예제 불러오기</span>
        <select value={p.payload?.example?.id ?? ''} onChange={(e) => e.target.value && p.onExample(e.target.value)}>
          <option value="">— 예제 선택 —</option>
          {p.examples.map((ex) => (
            <option key={ex.id} value={ex.id}>{ex.name} ({TASK_LABEL[ex.task]})</option>
          ))}
        </select>
      </label>

      {p.loading && <div className="muted">데이터를 읽는 중…</div>}

      {p.payload && (
        <>
          <div className="ds-card">
            <div className="ds-name" title={p.payload.profile.dataset.name}>{p.payload.profile.dataset.name}</div>
            <div className="ds-meta">
              {n.toLocaleString()}행 × {p.payload.profile.n_cols}열 · {p.payload.profile.dataset.encoding} · 구분자 “{p.payload.profile.dataset.sep === '\t' ? '탭' : p.payload.profile.dataset.sep}”
            </div>
            {p.payload.example && <div className="ds-desc">{p.payload.example.description}<br /><em>출처: {p.payload.example.source}</em></div>}
          </div>

          <div className="hermes-note">
            <div className="avatar sm">⚚</div>
            <ul>{p.payload.hermes.points.map((t, i) => <li key={i}>{t.replace(/`/g, '')}</li>)}</ul>
          </div>

          <div className="goal-box">
            <div className="goal-head">💬 헤르메스에게 분석 목표 말하기</div>
            {p.goalChat}
          </div>

          <label className="field">
            <span>{p.groupMode ? '비교할 값 (수치형)' : '타겟 (예측할 변수)'}</span>
            <select value={p.target} onChange={(e) => p.onTarget(e.target.value)}>
              {cols.map((c) => (
                <option key={c.name} value={c.name}>{c.name} · {KIND_BADGE[c.kind]}</option>
              ))}
            </select>
          </label>

          {p.groupMode ? (
            <label className="field">
              <span>그룹 변수 ({p.groupLevels[0] === p.groupLevels[1] ? `수준 ${p.groupLevels[0]}개` : `수준 ${p.groupLevels[0]}~${p.groupLevels[1]}개`})</span>
              <select value={p.group ?? ''} onChange={(e) => p.onGroup(e.target.value)}>
                <option value="">— 선택 —</option>
                {cols.filter((c) => c.unique >= p.groupLevels[0] && c.unique <= p.groupLevels[1] && c.name !== p.target).map((c) => (
                  <option key={c.name} value={c.name}>{c.name}{p.groupLevels[1] > 2 ? ` · ${c.unique}개 그룹` : ''}</option>
                ))}
              </select>
            </label>
          ) : (
            <label className="field">
              <span>문제 유형 {targetCol && <em className="muted">(자동 판별: {TASK_LABEL[targetCol.task]})</em>}</span>
              <div className="seg">
                {(['classification', 'regression'] as Task[]).map((t) => (
                  <button
                    key={t}
                    className={p.task === t ? 'on' : ''}
                    disabled={t === 'regression' && targetCol?.kind !== 'numeric'}
                    onClick={() => p.onTask(t)}
                  >{TASK_LABEL[t]}</button>
                ))}
              </div>
            </label>
          )}

          {!p.groupMode && (
            <div className="field">
              <span>
                피처 ({p.features.length}/{cols.length - 1})
                <button className="link" onClick={() => p.onFeatures(cols.filter((c) => c.name !== p.target).map((c) => c.name))}>전체</button>
                <button className="link" onClick={() => p.onFeatures([])}>해제</button>
              </span>
              <ul className="col-list">
                {cols.filter((c) => c.name !== p.target).map((c) => (
                  <li key={c.name} className={c.id_like ? 'idlike' : ''}>
                    <label>
                      <input type="checkbox" checked={p.features.includes(c.name)} onChange={() => toggle(c.name)} />
                      <span className="col-name" title={c.name}>{c.name}</span>
                      <span className={`badge k-${c.kind}`}>{KIND_BADGE[c.kind]}</span>
                      {c.missing > 0 && <span className="badge miss" title="결측치">결측 {c.missing / n < 0.01 ? '<1' : ((c.missing / n) * 100).toFixed(0)}%</span>}
                      {c.id_like && <span className="badge idb">ID?</span>}
                    </label>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {!p.groupMode && (
            <details className="field split">
              <summary>전처리 · 분할 설정 <span className="muted">— 테스트 {Math.round(p.testSize * 100)}% · {p.cvFolds ? `${p.cvFolds}겹 교차검증` : '교차검증 끔'}</span></summary>
              <label>
                테스트 비율 <b>{Math.round(p.testSize * 100)}%</b>
                <input type="range" min={0.1} max={0.5} step={0.05} value={p.testSize} onChange={(e) => p.onTestSize(+e.target.value)} />
              </label>
              <label>
                랜덤 시드
                <input type="number" value={p.seed} onChange={(e) => p.onSeed(Math.trunc(+e.target.value))} />
              </label>
              <label>
                교차검증
                <select value={p.cvFolds} onChange={(e) => p.onCvFolds(+e.target.value)}>
                  <option value={0}>끔</option>
                  <option value={3}>3겹</option>
                  <option value={5}>5겹 (추천)</option>
                  <option value={10}>10겹</option>
                </select>
              </label>
              {p.cvFolds > 0 && (
                <p className="muted">
                  데이터를 {p.cvFolds}조각으로 나눠 한 조각씩 돌아가며 검증합니다. 점수의 평균 ± 표준편차로 성능이 분할 운에 얼마나 흔들리는지 봅니다.
                  모델을 {p.cvFolds}번 더 학습하므로 실행 시간이 늘어납니다.
                </p>
              )}
              <p className="muted">결측치: 수치형은 중앙값, 범주형은 최빈값으로 대체 (머신러닝) / 해당 행 제외 (통계 모델). 범주형은 원-핫(더미) 인코딩.</p>
            </details>
          )}
        </>
      )}
    </section>
  )
}
