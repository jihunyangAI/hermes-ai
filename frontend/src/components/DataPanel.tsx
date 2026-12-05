import { useRef, useState, type ReactNode } from 'react'
import type { Column, DatasetPayload, Example, ImputeMethod, Task } from '../api'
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
  tsMode: boolean // 시계열: 값 열 + 시간 열(선택)
  noSplit?: boolean // 시계열 이상 탐지: 검증 구간 없이 전체를 분해
  exogMode: boolean // 수요예측: 시계열 + 영향 변수(선택)
  seriesMode: boolean // 여러 시계열: 시계열을 나누는 열(0~2개)
  svMode: boolean // 생존분석: 시간 열 + 사건 여부 열 + 그룹(KM)·설명 변수(Cox)
  recMode: boolean // 추천: 상품 열 + 사용자 열 + 시간 열(선택)
  ratingMode?: boolean // 평점 예측: 세 번째 열 = 평점 열(필수, 수치형)
  kmMode: boolean // 카플란-마이어: 피처 대신 그룹 열 하나(선택)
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
  deep: boolean
  onDeep: (v: boolean) => void
  deepAvailable: boolean
  impute: ImputeMethod
  onImpute: (v: ImputeMethod) => void
  missingFlag: boolean
  onMissingFlag: (v: boolean) => void
  hasMissing: boolean // 고른 피처에 빈 칸이 있나
  groupLevels: [number, number]
  unsupTask: Task | null // 비지도학습(군집·이상치)이면 그 과제, 아니면 null
  reference: string
  onReference: (r: string) => void
  goalChat: ReactNode // 헤르메스에게 분석 목표 말하기
}

const IMPUTE_SHORT: Record<ImputeMethod, string> = { median: '중앙값', knn: 'KNN', iterative: '반복 대체' }
const IMPUTE_HELP: Record<ImputeMethod, string> = {
  median: '빈 칸을 열의 중앙값으로 채웁니다. 빠르고 안정적이지만 모든 빈 칸이 같은 값이 됩니다.',
  knn: '다른 열 값이 가장 비슷한 학습 행 5개의 평균으로 채웁니다 (열마다 표준화한 거리). 열끼리 관련이 있을 때 중앙값보다 그럴듯한 값이 됩니다.',
  iterative: '빈 칸이 있는 열을 다른 수치 열로 선형회귀 예측해 채우고, 채운 값으로 다시 예측하기를 최대 10번 반복합니다. 열끼리 선형 관계가 강할 때 좋습니다.',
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
  const isFeat = (c: Column) => c.name !== excluded && !((p.svMode || p.exogMode || p.seriesMode) && c.name === p.group) // 생존분석은 사건 여부 열, 수요예측은 시간 열도 뺌
  const exampleGroups = (['classification', 'regression', 'test', 'clustering', 'anomaly', 'reduction', 'forecast', 'survival', 'recommend'] as Task[])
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
              <span>{p.groupMode ? '비교할 값 (수치형)' : p.tsMode ? '예측할 값 (수치형 시계열)' : p.svMode ? '생존시간 (사건까지 또는 관찰 끝까지)' : p.recMode ? '상품 열 (무엇을 추천할지 — 상품명·상품 ID)' : '타겟 (예측할 변수)'}</span>
              <select value={p.target} onChange={(e) => p.onTarget(e.target.value)}>
                {cols.map((c) => (
                  <option key={c.name} value={c.name}>{c.name} · {KIND_BADGE[c.kind]}</option>
                ))}
              </select>
            </label>
          )}

          {unsup ? null : p.recMode ? (
            <>
              <label className="field">
                <span>사용자 열 <em className="muted">(누가 샀는지 — 고객 ID 등)</em></span>
                <select value={p.group ?? ''} onChange={(e) => p.onGroup(e.target.value)}>
                  <option value="">— 선택 —</option>
                  {cols.filter((c) => c.name !== p.target).map((c) => (
                    <option key={c.name} value={c.name}>{c.name} · {c.unique.toLocaleString()}명</option>
                  ))}
                </select>
              </label>
              {p.ratingMode ? (
              <label className="field">
                <span>평점 열 <em className="muted">(필수 · 사용자가 준 점수)</em></span>
                <select value={p.features[0] ?? ''} onChange={(e) => p.onFeatures(e.target.value ? [e.target.value] : [])}>
                  <option value="">— 선택 —</option>
                  {cols.filter((c) => c.name !== p.target && c.name !== p.group && c.kind === 'numeric').map((c) => (
                    <option key={c.name} value={c.name}>{c.name} · {KIND_BADGE[c.kind]}</option>
                  ))}
                </select>
                <em className="muted small">평점 일부를 무작위로 숨기고, 나머지로 학습해 숨긴 평점을 얼마나 가깝게 맞히는지(RMSE) 봅니다.</em>
              </label>
              ) : (
              <label className="field">
                <span>시간 열 <em className="muted">(선택 · 구매 일시)</em></span>
                <select value={p.features[0] ?? ''} onChange={(e) => p.onFeatures(e.target.value ? [e.target.value] : [])}>
                  <option value="">— 없음 (무작위로 일부 상품을 숨겨 검증) —</option>
                  {cols.filter((c) => c.name !== p.target && c.name !== p.group).map((c) => (
                    <option key={c.name} value={c.name}>{c.name} · {KIND_BADGE[c.kind]}</option>
                  ))}
                </select>
                <em className="muted small">시간 열이 있으면 사용자마다 마지막 구매를 숨기고 그 전 기록으로 맞히는지 봅니다 (실제 추천과 같은 조건). 같은 사용자·같은 시점의 구매를 장바구니 하나로 봅니다.</em>
              </label>
              )}
            </>
          ) : p.svMode ? (
            <>
              <label className="field">
                <span>사건 여부 열 <em className="muted">(값 두 가지: 1/0 · 참/거짓 · 이탈/유지 등)</em></span>
                <select value={p.group ?? ''} onChange={(e) => p.onGroup(e.target.value)}>
                  <option value="">— 선택 —</option>
                  {cols.filter((c) => c.name !== p.target && c.unique === 2).map((c) => (
                    <option key={c.name} value={c.name}>{c.name} · {KIND_BADGE[c.kind]}</option>
                  ))}
                </select>
                <em className="muted small">사건이 일어난 행(1·참·사망·이탈·고장 등)과, 관찰이 끝날 때까지 사건이 없던 행(중도절단)을 구분하는 열입니다. 중도절단 행도 버리지 않고 씁니다.</em>
              </label>
              {p.kmMode && (
                <label className="field">
                  <span>그룹 열 <em className="muted">(선택 · 값 10종류 이하)</em></span>
                  <select value={p.features[0] ?? ''} onChange={(e) => p.onFeatures(e.target.value ? [e.target.value] : [])}>
                    <option value="">— 없음 (전체 곡선 하나) —</option>
                    {cols.filter((c) => isFeat(c) && c.unique >= 2 && c.unique <= 10).map((c) => (
                      <option key={c.name} value={c.name}>{c.name} · {c.unique}개 그룹</option>
                    ))}
                  </select>
                </label>
              )}
            </>
          ) : p.tsMode ? (
            <label className="field">
              <span>시간 열 <em className="muted">(선택 · 순서 확인·그래프 축·계절 주기 추정)</em></span>
              <select value={p.group ?? ''} onChange={(e) => p.onGroup(e.target.value)}>
                <option value="">— 없음 (행 순서 그대로) —</option>
                {cols.filter((c) => c.name !== p.target).map((c) => (
                  <option key={c.name} value={c.name}>{c.name} · {KIND_BADGE[c.kind]}</option>
                ))}
              </select>
              <em className="muted small">행이 오래된 시점부터 한 시점에 한 행씩 있어야 합니다. 시간 간격(월·일·시간)으로 계절 주기를 자동으로 잡습니다.</em>
            </label>
          ) : p.groupMode ? (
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

          {!p.groupMode && (!p.tsMode || p.exogMode || p.seriesMode) && !p.kmMode && !p.recMode && (
            <div className="field">
              <span>
                {p.svMode ? '설명 변수' : p.seriesMode ? '시계열을 나누는 열 (매장·상품 등, 0~2개)' : p.exogMode ? '영향 변수 (선택 — 날씨·휴일·가격 등)' : '피처'} ({p.features.filter((f) => f !== p.group || !(p.svMode || p.exogMode || p.seriesMode)).length}/{cols.filter(isFeat).length})
                {!p.seriesMode && <button className="link" onClick={() => p.onFeatures(cols.filter((c) => isFeat(c) && !c.id_like).map((c) => c.name))}>전체</button>}
                <button className="link" onClick={() => p.onFeatures([])}>해제</button>
              </span>
              <ul className="col-list">
                {cols.filter(isFeat).map((c) => (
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

          {p.tsMode && !p.noSplit && (
            <details className="field split">
              <summary>검증 구간 설정 <span className="muted">— 마지막 {Math.round(p.testSize * 100)}%로 검증</span></summary>
              <label>
                검증 비율 (마지막 구간) <b>{Math.round(p.testSize * 100)}%</b>
                <input type="range" min={0.1} max={0.5} step={0.05} value={p.testSize} onChange={(e) => p.onTestSize(+e.target.value)} />
              </label>
              {p.seriesMode ? <p className="muted">여러 시계열은 <b>백테스트</b>로 검증합니다: 마지막 구간과 그 앞 구간들(백테스트 횟수만큼)에서
                각각 그 전까지로 학습해 다음 구간을 예측하고, 오차를 판매량 합으로 나눈 WAPE를 '직전 주기 그대로' 예측과 비교합니다.
                기록이 없는 (시계열, 시점) 칸은 판매 0으로 채웁니다. 그다음 전체 기간으로 다시 학습해 미래를 예측합니다.</p> :
              <p className="muted">시계열은 섞어 나누면 미래 정보가 학습에 새므로, 앞부분으로 학습하고 <b>마지막 구간</b>을 예측해 검증합니다.
                그다음 전체 데이터로 다시 학습해 미래를 예측합니다. 중간의 빈 값은 앞뒤 값을 직선으로 이어 채웁니다.</p>}
            </details>
          )}

          {p.recMode && (
            <details className="field split">
              <summary>검증 설정 <span className="muted">— {p.ratingMode ? `평점 ${Math.round(p.testSize * 100)}%를 무작위로 숨김` : p.features[0] ? '사용자마다 마지막 구매를 숨김' : `사용자마다 상품 ${Math.round(p.testSize * 100)}%를 무작위로 숨김`}</span></summary>
              {(p.ratingMode || !p.features[0]) && (
                <>
                  <label>
                    숨길 비율 <b>{Math.round(p.testSize * 100)}%</b>
                    <input type="range" min={0.1} max={0.5} step={0.05} value={p.testSize} onChange={(e) => p.onTestSize(+e.target.value)} />
                  </label>
                  <label>
                    랜덤 시드
                    <input type="number" value={p.seed} onChange={(e) => p.onSeed(Math.trunc(+e.target.value))} />
                  </label>
                </>
              )}
              {p.ratingMode ? <p className="muted">평점 예측은 평점 행을 무작위로 숨기고 나머지로 학습해, 숨긴 평점과 예측의 차이(RMSE·MAE)를 봅니다.
                모든 모델을 '누구에게나 전체 평균 평점을 예측'한 기준선과 비교합니다. 학습에 없던 사용자·상품은 평균(과 아는 쪽의 편향)으로 예측합니다.</p> :
              <p className="muted">추천은 행을 무작위로 섞어 나누지 않고, 사용자마다 <b>나중 구매</b>를 숨긴 뒤 그 전 기록으로 상위 K개를 추천해 맞히는지 봅니다.
                정답은 숨긴 구매 중 그 사용자가 처음 산 상품이고, 이미 산 상품은 추천에서 뺍니다. 모든 모델을 '인기 상품 추천'과 같은 조건으로 비교합니다.</p>}
            </details>
          )}

          {p.svMode && (
            <p className="muted small field">생존분석은 데이터를 나누지 않고 전체 행을 씁니다 (사용하는 열에 빈 값이 있는 행은 제외).
              {p.kmMode ? ' 그룹별 생존곡선을 로그순위 검정으로 비교합니다.' : ' 범주형 변수는 첫 수준(가나다·알파벳 순)을 기준으로 위험비를 구합니다.'}</p>
          )}

          {!p.groupMode && !unsup && !p.tsMode && !p.svMode && !p.recMode && (
            <details className="field split">
              <summary>전처리 · 분할 설정 <span className="muted">— 테스트 {Math.round(p.testSize * 100)}% · {p.cvFolds ? `${p.cvFolds}겹 교차검증` : '교차검증 끔'}{p.deepAvailable && p.deep ? ' · 심화 진단' : ''}{p.deepAvailable && p.impute !== 'median' ? ` · 결측 ${IMPUTE_SHORT[p.impute]}` : ''}{p.deepAvailable && p.missingFlag ? ' · 결측 표시' : ''}</span></summary>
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
              {p.deepAvailable && (
                <>
                  <label className="check">
                    <input type="checkbox" checked={p.deep} onChange={(e) => p.onDeep(e.target.checked)} />
                    심화 진단 <span className="muted">— 순열 중요도 · 부분의존도 · 데이터 크기별 학습 곡선</span>
                  </label>
                  {p.deep && <p className="muted">모델을 여러 번 더 학습·예측하므로 실행 시간이 2~5배 늘어납니다. 결과는 시각화의 '모델 결과' 탭 '무엇이 영향을 주나'에 나옵니다.</p>}
                </>
              )}
              {p.deepAvailable ? (
                <>
                  <label>
                    결측 채우기 (수치형)
                    <select value={p.impute} onChange={(e) => p.onImpute(e.target.value as ImputeMethod)}>
                      <option value="median">중앙값 (기본)</option>
                      <option value="knn">KNN — 비슷한 행 5개의 평균</option>
                      <option value="iterative">반복 대체 — 다른 열로 예측</option>
                    </select>
                  </label>
                  <p className="muted">{IMPUTE_HELP[p.impute]} 어느 방식이든 학습 데이터에서만 배워 테스트 행 정보가 섞이지 않고, 범주형은 최빈값으로 채웁니다.</p>
                  <label className="check">
                    <input type="checkbox" checked={p.missingFlag} onChange={(e) => p.onMissingFlag(e.target.checked)} />
                    결측 표시 열 추가 <span className="muted">— 열마다 '비어 있었나'(1/0)를 피처로</span>
                  </label>
                  {p.missingFlag && <p className="muted">{p.hasMissing ? "빈 칸이 있는 피처마다 'missingindicator_열이름' 피처가 붙습니다. 데이터 점검에서 '비어 있는 행은 타겟이 다름'이 나왔을 때 효과가 큽니다." : '고른 피처에 빈 칸이 없어 붙일 표시 열이 없습니다.'}</p>}
                </>
              ) : (
                <p className="muted">결측치: 해당 행을 제외합니다 (통계 모델). 범주형은 원-핫(더미) 인코딩.</p>
              )}
            </details>
          )}
        </>
      )}
    </section>
  )
}
