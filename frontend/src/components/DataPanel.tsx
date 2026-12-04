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
  unsupTask: Task | null // 비지도학습(군집·이상치)이면 그 과제, 아니면 null
  reference: string
  onReference: (r: string) => void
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
  const unsup = !!p.unsupTask
  const excluded = unsup ? p.reference : p.target // 피처 목록에서 빠지는 열
  const exampleGroups = (['classification', 'regression', 'test', 'clustering', 'anomaly', 'reduction'] as Task[])
    .map((t) => [t, p.examples.filter((ex) => ex.task === t)] as const).filter(([, xs]) => xs.length > 0)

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
          {exampleGroups.map(([t, xs]) => (
            <optgroup key={t} label={TASK_LABEL[t]}>
              {xs.map((ex) => <option key={ex.id} value={ex.id}>{ex.name}</option>)}
            </optgroup>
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

          {unsup ? (
            <>
              <div className="unsup-note">
                <b>{TASK_LABEL[p.unsupTask!]} · 비지도학습</b> — 예측할 타겟 없이 선택한 피처만으로 {p.unsupTask === 'reduction' ? '변수 여러 개를 몇 개의 축(주성분·요인·2D 지도)으로 요약' : p.unsupTask === 'anomaly' ? '다른 행과 동떨어진 이상한 행을 찾' : '비슷한 행끼리의 묶음(군집)을 찾'}습니다.
              </div>
              <label className="field">
                <span>정답 비교 열 <em className="muted">(선택 · 학습에는 안 씀)</em></span>
                <select value={p.reference} onChange={(e) => p.onReference(e.target.value)}>
                  <option value="">— 없음 —</option>
                  {cols.filter((c) => (p.unsupTask === 'anomaly' ? c.unique === 2 : c.unique <= 50) && !c.id_like).map((c) => (
                    <option key={c.name} value={c.name}>{c.name} · {c.unique}가지</option>
                  ))}
                </select>
                <em className="muted small">
                  {p.unsupTask === 'reduction' ? '실제 범주(품종·숫자·세포 유형 등)가 있으면 골라 두세요. 지도에 그 값으로 색을 칠하고, 줄인 공간에서 그룹이 얼마나 갈라지는지(실루엣) 알려 줍니다.'
                    : p.unsupTask === 'anomaly' ? '실제 이상 여부(값 2가지)가 있으면 골라 두세요. 찾은 이상치가 실제와 얼마나 맞는지(AUC·정밀도·재현율) 알려 줍니다.'
                    : '실제 범주(품종·세그먼트 등)가 있으면 골라 두세요. 찾은 군집이 실제 구분과 얼마나 맞는지(ARI) 알려 줍니다.'}
                </em>
              </label>
            </>
          ) : (
            <label className="field">
              <span>{p.groupMode ? '비교할 값 (수치형)' : '타겟 (예측할 변수)'}</span>
              <select value={p.target} onChange={(e) => p.onTarget(e.target.value)}>
                {cols.map((c) => (
                  <option key={c.name} value={c.name}>{c.name} · {KIND_BADGE[c.kind]}</option>
                ))}
              </select>
            </label>
          )}

          {unsup ? null : p.groupMode ? (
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
                피처 ({p.features.length}/{cols.filter((c) => c.name !== excluded).length})
                <button className="link" onClick={() => p.onFeatures(cols.filter((c) => c.name !== excluded && !c.id_like).map((c) => c.name))}>전체</button>
                <button className="link" onClick={() => p.onFeatures([])}>해제</button>
              </span>
              <ul className="col-list">
                {cols.filter((c) => c.name !== excluded).map((c) => (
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

          {unsup && (
            <details className="field split">
              <summary>전처리 설정 <span className="muted">— 전체 {n.toLocaleString()}행 사용 · 시드 {p.seed}</span></summary>
              <label>
                랜덤 시드
                <input type="number" value={p.seed} onChange={(e) => p.onSeed(Math.trunc(+e.target.value))} />
              </label>
              <p className="muted">비지도학습은 정답이 없어 학습/테스트로 나누지 않고 전체 행을 씁니다. 결측치: 수치형은 중앙값, 범주형은 최빈값으로 대체.
                범주형은 원-핫으로 바꾸고, 거리를 재므로 수치형은 표준화(평균 0, 표준편차 1)합니다.</p>
            </details>
          )}

          {!p.groupMode && !unsup && (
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
