import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { Algorithm, ChatAction, DatasetPayload, Example, Experiment, ExperimentSpec, ExperimentSummary, ImputeMethod, Part, RRun, Task, TuneKind, TuneOptions, TuneR } from './api'
import { TASK_LABEL, api, fmt, isUnsupervised } from './api'
import { DataPanel } from './components/DataPanel'
import { ModelPanel } from './components/ModelPanel'
import { ResultPanel } from './components/ResultPanel'
import { SettingsDialog } from './components/SettingsDialog'
import { ChatPanel } from './components/ChatPanel'
import { VizPanel } from './components/VizPanel'
import { latestAdvice, useChat } from './useChat'
import './index.css'
import ModelPicker from './components/ModelPicker'

type HPValue = number | string | boolean
type VizTab = 'data' | 'model' | 'compare'
type ResTab = 'summary' | 'python' | 'r' | 'compare' | 'hermes' | 'chat' | 'refs' | 'log'

const defaultsOf = (a: Algorithm) => Object.fromEntries(a.hyperparameters.map((h) => [h.key, h.default])) as Record<string, HPValue>

export default function App() {
  const [parts, setParts] = useState<Part[]>([])
  const [examples, setExamples] = useState<Example[]>([])
  const [env, setEnv] = useState<{ python: string; rscript: string | null } | null>(null)
  const [engineDown, setEngineDown] = useState(false)

  const [payload, setPayload] = useState<DatasetPayload | null>(null)
  const [loading, setLoading] = useState(false)
  const [target, setTarget] = useState('')
  const [reference, setReference] = useState('') // 비지도학습: 정답 비교 열 ('' = 없음)
  const [task, setTask] = useState<Task>('classification')
  const [features, setFeatures] = useState<string[]>([])
  const [group, setGroup] = useState<string | null>(null)
  const [testSize, setTestSize] = useState(0.2)
  const [seed, setSeed] = useState(42)
  const [cvFolds, setCvFolds] = useState(0)
  const [deep, setDeep] = useState(false) // 심화 진단: 기본 끔 (실행 시간이 2~5배)
  const [impute, setImpute] = useState<ImputeMethod>('median') // 수치형 결측 대체 (머신러닝)
  const [missingFlag, setMissingFlag] = useState(false) // 결측 표시 열 추가

  const [partId, setPartId] = useState('machine_learning')
  const [algoId, setAlgoId] = useState('random_forest')
  const [hp, setHp] = useState<Record<string, HPValue>>({})

  const [preview, setPreview] = useState<{ python: string; r: string } | null>(null)
  const [previewError, setPreviewError] = useState<string | null>(null)
  const [warnings, setWarnings] = useState<string[]>([])
  const [experiment, setExperiment] = useState<Experiment | null>(null)
  const [expSpecKey, setExpSpecKey] = useState('')
  const [history, setHistory] = useState<ExperimentSummary[]>([])
  const [running, setRunning] = useState(false)
  const [tuning, setTuning] = useState(false)
  const [toast, setToast] = useState<string | null>(null)
  const [vizTab, setVizTab] = useState<VizTab>('data')
  const [resTab, setResTab] = useState<ResTab>('summary')
  const [showSettings, setShowSettings] = useState(false)

  const datasetRef = useRef<string | null>(null) // 현재 데이터셋 (늦게 도착한 응답 무시용)
  const leakChecked = useRef<Set<string>>(new Set()) // 누수 의심 열 자동 제외를 이미 한 '데이터|타겟'
  const previewSeq = useRef(0)

  const allAlgos = useMemo(() => parts.flatMap((p) => p.algorithms), [parts])
  const algo = allAlgos.find((a) => a.id === algoId)
  const groupMode = algo?.input_mode === 'group'
  const unsupervised = algo?.input_mode === 'unsupervised'
  const tsMode = algo?.input_mode === 'timeseries' // 시계열: 값 열 + 시간 열(group 자리), 피처 없음
  const exogMode = tsMode && !!algo?.exog // 수요예측: 시계열 + 영향 변수(피처, 선택)
  const seriesMode = tsMode && !!algo?.series // 여러 시계열: 피처 자리 = 시계열을 나누는 열(매장·상품, 0~2개)
  const svMode = algo?.input_mode === 'survival' // 생존분석: 시간 열(target) + 사건 여부 열(group) + 그룹(KM)·설명 변수(Cox)
  const recMode = algo?.input_mode === 'recommend' // 추천: 상품 열(target) + 사용자 열(group) + 시간 열(피처 0~1개)
  const ratingMode = recMode && !!algo?.rating // 평점 예측: 피처 자리 = 평점 열(필수, 수치형)
  const effectiveTask: Task = groupMode ? 'test' : unsupervised ? algo.tasks[0] : tsMode ? 'forecast' : svMode ? 'survival' : recMode ? 'recommend' : task
  const cols = payload?.profile.columns ?? []
  const targetCol = cols.find((c) => c.name === target)

  // 이상치 탐지의 정답 비교 열은 값이 2가지(정상/이상)여야 한다 → 맞지 않으면 비움
  useEffect(() => {
    if (effectiveTask !== 'anomaly' || !reference) return
    if (cols.find((c) => c.name === reference)?.unique !== 2) setReference('')
  }, [effectiveTask, reference, cols])

  // ---------------------------------------------------------- 초기 로드
  useEffect(() => {
    Promise.all([api.registry(), api.examples(), api.health()])
      .then(([r, ex, h]) => {
        setParts(r.parts)
        setExamples(ex)
        setEnv(h)
        const rf = r.parts.flatMap((p) => p.algorithms).find((a) => a.id === 'random_forest')
        if (rf) setHp(defaultsOf(rf))
      })
      .catch(() => setEngineDown(true))
  }, [])

  const notify = (msg: string) => {
    setToast(msg)
    window.setTimeout(() => setToast((t) => (t === msg ? null : t)), 6000)
  }

  const selectAlgo = useCallback((a: Algorithm) => {
    setAlgoId(a.id)
    setPartId(a.part)
    setHp(defaultsOf(a))
  }, [])

  // 시계열 모델: 시간 열이 비었거나 맞지 않으면 날짜형·시간 이름 열을 자동으로 고른다
  const keepGroup = useRef(false) // 저장된 실험·시나리오가 정한 시간 열(없음 포함)은 자동 선택으로 덮지 않음
  const prevTs = useRef<{ ts: boolean; payload: unknown }>({ ts: false, payload: null })
  useEffect(() => {
    // 시계열 모델로 바꿨거나 데이터셋이 바뀐 때만 고른다 (사용자가 '없음'을 고른 뒤 다른 설정을 바꿔도 그대로 둠)
    const entering = tsMode && (!prevTs.current.ts || prevTs.current.payload !== payload)
    prevTs.current = { ts: tsMode, payload }
    if (!entering) { if (!tsMode) keepGroup.current = false; return }
    if (keepGroup.current) { keepGroup.current = false; return }
    if (!payload) return
    const cs = payload.profile.columns
    const cur = cs.find((c) => c.name === group)
    if (cur && cur.name !== target && (cur.kind === 'datetime' || cur.unique === payload.profile.n_rows)) return
    const timeName = /^(date|time|datetime|timestamp|day|week|month|quarter|year|hour|ds|날짜|일자|시간|연도|월)$/i
    const pick = cs.find((c) => c.name !== target && c.kind === 'datetime') ?? cs.find((c) => c.name !== target && timeName.test(c.name))
    setGroup(pick?.name ?? null)
  }, [tsMode, payload]) // eslint-disable-line react-hooks/exhaustive-deps

  // 수요예측 모델로 바꾸면 영향 변수를 비운다: 업로드한 데이터의 '모든 열'이 같은 시점 영향 변수로 들어가면
  // 값 열에서 파생된 열(합계의 일부 등)이 새어 검증 점수가 부풀 수 있음. 예제·실험·시나리오가 정한 값은 그대로 둠
  const keepExog = useRef(false)
  const prevExog = useRef<{ on: boolean; payload: unknown }>({ on: false, payload: null })
  useEffect(() => {
    const entering = exogMode && (!prevExog.current.on || prevExog.current.payload !== payload)
    prevExog.current = { on: exogMode, payload }
    if (!entering) return
    if (keepExog.current) { keepExog.current = false; return }
    setFeatures([])
  }, [exogMode, payload]) // eslint-disable-line react-hooks/exhaustive-deps

  // 여러 시계열 모델: 시계열을 나누는 열(매장·상품)을 범주형 열에서 2개까지 고른다 (예제·실험·시나리오가 정한 값은 그대로)
  const keepSeries = useRef<string | null>(null)
  const prevSeries = useRef<{ on: boolean; payload: unknown }>({ on: false, payload: null })
  useEffect(() => {
    const entering = seriesMode && (!prevSeries.current.on || prevSeries.current.payload !== payload)
    prevSeries.current = { on: seriesMode, payload }
    if (!entering || !payload) { if (!seriesMode) keepSeries.current = null; return }
    if (keepSeries.current) { const kept = keepSeries.current === algo?.id; keepSeries.current = null; if (kept) return }
    const keyName = /(store|shop|item|product|sku|region|branch|category|매장|지점|상품|제품|품목|지역|카테고리)/i
    const ok = payload.profile.columns.filter((c) => c.name !== target && c.name !== group && c.kind !== 'datetime' && c.kind !== 'numeric' && c.unique <= 500)
    setFeatures(ok.filter((c) => keyName.test(c.name)).slice(0, 2).map((c) => c.name)) // 이름이 매장·상품 같은 열만 (프로모션·요일처럼 시점마다 바뀌는 열을 고르면 시계열이 쪼개짐)
  }, [seriesMode, payload]) // eslint-disable-line react-hooks/exhaustive-deps

  // 생존분석 모델: 사건 여부 열이 비었거나 맞지 않으면 값이 두 가지인 열(참/거짓·event·status 같은 이름 우선)을 고른다
  const prevSv = useRef<{ sv: boolean; payload: unknown }>({ sv: false, payload: null })
  const keepEvent = useRef(false) // 저장된 실험·시나리오가 정한 사건 여부 열은 그대로 둠
  useEffect(() => {
    const entering = svMode && (!prevSv.current.sv || prevSv.current.payload !== payload)
    prevSv.current = { sv: svMode, payload }
    if (!entering || !payload) { if (!svMode) keepEvent.current = false; return }
    const cs = payload.profile.columns
    const ok = (c: { name: string; unique: number }) => c.name !== target && c.unique === 2
    const evName = /(event|status|dead|death|died|churn|fail|failed|censor|사망|이탈|고장|사건|상태)/i
    const cur = cs.find((c) => c.name === group)
    // 다른 모델(예: t-검정의 처리 그룹)에서 넘어온 두 값 열을 사건으로 오해하지 않도록, 사건다운 열일 때만 유지
    if (cur && ok(cur) && (keepEvent.current || evName.test(cur.name) || cur.kind === 'boolean')) { keepEvent.current = false; return }
    keepEvent.current = false
    const pick = cs.find((c) => ok(c) && evName.test(c.name)) ?? cs.find((c) => ok(c) && c.kind === 'boolean') ?? cs.find(ok)
    setGroup(pick?.name ?? null)
  }, [svMode, payload]) // eslint-disable-line react-hooks/exhaustive-deps

  // 추천 모델: 상품·사용자·시간 열을 이름과 종류로 고른다 (예제·실험·시나리오가 정한 값은 그대로)
  const prevRec = useRef<{ on: boolean; payload: unknown; rating: boolean }>({ on: false, payload: null, rating: false })
  const keepRec = useRef<string | null>(null) // 예제·실험·시나리오가 열을 정한 추천 모델 id (그 모델로 들어올 때 한 번만 자동 선택을 건너뜀)
  useEffect(() => {
    const swapOnly = recMode && prevRec.current.on && prevRec.current.payload === payload && prevRec.current.rating !== ratingMode
    const entering = recMode && (!prevRec.current.on || prevRec.current.payload !== payload || swapOnly)
    prevRec.current = { on: recMode, payload, rating: ratingMode }
    if (!entering || !payload) { if (!recMode) keepRec.current = null; return }
    if (keepRec.current) { const kept = keepRec.current === algo?.id; keepRec.current = null; if (kept) return }
    const cs = payload.profile.columns
    const ratingName = /(rating|score|stars?|평점|별점|점수|만족)/i
    const pickRating = (item?: string, user?: string | null) => {
      const ok = (c: { name: string; kind: string }) => c.name !== item && c.name !== user && c.kind === 'numeric'
      return cs.find((c) => ok(c) && ratingName.test(c.name)) ?? cs.find(ok)
    }
    if (swapOnly) { // 같은 데이터에서 시간 열 모델 ↔ 평점 모델로 바꿈: 상품·사용자 열은 두고 세 번째 열만 다시 고름
      const timeName = /(date|time|timestamp|datetime|ordered|일시|날짜|일자|시간|시각)/i
      const free = (c: { name: string }) => c.name !== target && c.name !== group
      const third = ratingMode ? pickRating(target, group) : cs.find((c) => free(c) && c.kind === 'datetime') ?? cs.find((c) => free(c) && timeName.test(c.name))
      setFeatures(third ? [third.name] : [])
      return
    }
    const itemName = /(item|product|sku|stock|article|movie|title|book|restaurant|place|상품|제품|아이템|품목|도서|영화|식당|가게)/i
    const userName = /(user|customer|client|member|visitor|buyer|shopper|account|사용자|고객|회원|구매자)/i
    const item = cs.find((c) => itemName.test(c.name) && c.kind !== 'datetime') ?? cs.find((c) => c.name === target)
    const user = cs.find((c) => c.name !== item?.name && userName.test(c.name)) ?? cs.find((c) => c.name !== item?.name && c.id_like)
    const timeName = /(date|time|timestamp|datetime|ordered|일시|날짜|일자|시간|시각)/i
    const free = (c: { name: string }) => c.name !== item?.name && c.name !== user?.name
    const time = ratingMode ? pickRating(item?.name, user?.name) : cs.find((c) => free(c) && c.kind === 'datetime') ?? cs.find((c) => free(c) && timeName.test(c.name))
    if (item) setTarget(item.name)
    setGroup(user?.name ?? null)
    setFeatures(time ? [time.name] : [])
  }, [recMode, ratingMode, payload]) // eslint-disable-line react-hooks/exhaustive-deps

  // 카플란-마이어는 그룹 열 0~1개: 다른 모델에서 넘어오며 피처가 여럿이면 비움
  useEffect(() => {
    if (algo?.id !== 'kaplan_meier' || !payload) return
    const f = payload.profile.columns.find((c) => c.name === features[0])
    const valid = features.length === 1 && f && f.name !== target && f.name !== group && f.unique >= 2 && f.unique <= 10
    if (features.length && !valid) setFeatures([]) // 화면의 '그룹 열' 선택지에 없는 피처가 몰래 남지 않게
  }, [algo?.id, payload]) // eslint-disable-line react-hooks/exhaustive-deps

  const onRRun = useCallback((expId: number, r_run: RRun) => {
    setExperiment((e) => (e && e.id === expId ? { ...e, r_run } : e)) // 그 사이 다른 실험을 열었으면 무시
  }, [])
  const onTuneR = useCallback((expId: number, r: TuneR) => {
    setExperiment((e) => (e && e.id === expId && e.tuning ? { ...e, tuning: { ...e.tuning, r } } : e))
  }, [])

  const refreshHistory = useCallback((datasetId: string) => {
    api.experiments(datasetId)
      .then((h) => { if (datasetRef.current === datasetId) setHistory(h) })
      .catch(() => { if (datasetRef.current === datasetId) setHistory([]) })
  }, [])

  const applyDataset = useCallback((p: DatasetPayload) => {
    datasetRef.current = p.profile.dataset.id
    setPayload(p)
    setExperiment(null)
    setHistory([])
    setVizTab('data')
    setResTab('summary')
    const ex = p.example
    const kept = p.cleaned // 데이터 점검의 정리한 사본: 정리 전 화면 설정(타겟·문제 유형·피처·모델)을 이어 감
    const columns = p.profile.columns
    const t = ex?.target ?? kept?.target ?? p.hermes.suggested_target
    const col = columns.find((c) => c.name === t)
    const task0 = ex?.task ?? kept?.task ?? undefined
    const unsup = isUnsupervised(task0)
    setTarget(t)
    if (kept || p.from_experiment || ex?.features) leakChecked.current.add(`${p.profile.dataset.id}|${t}`)
    setReference(unsup ? ex?.target ?? kept?.target ?? '' : '')
    setTask(task0 === 'classification' || task0 === 'regression' ? task0 : col?.task ?? 'classification')
    const derived = ['군집', '군집_확률', '이상치', '이상_점수', '추세', '계절', '나머지', '평소_예상', '로버스트_z', '이상'] // 실험 결과로 붙은 열은 기본 피처에서 뺌
    setFeatures(ex?.features ?? (kept?.features.length ? kept.features : null) ?? columns.filter((c) => c.name !== t && !c.id_like && c.name !== ex?.group
      && !(p.from_experiment && derived.includes(c.name))).map((c) => c.name))
    setGroup(ex?.group ?? null)
    keepExog.current = !!ex?.features && !!allAlgos.find((x) => x.id === ex.algorithm)?.exog // 수요예측 예제가 정한 영향 변수는 그대로
    keepSeries.current = ex?.features && allAlgos.find((x) => x.id === ex.algorithm)?.series ? ex.algorithm ?? null : null // 여러 시계열 예제가 정한 열은 그대로
    keepRec.current = ex?.task === 'recommend' ? ex.algorithm ?? null : null // 추천 예제가 정한 상품·사용자·시간 열은 그대로
    // 실험 결과로 만든 데이터셋: 군집 번호를 타겟으로 지도학습 (군집 규칙 설명)
    const fe = p.from_experiment
    if (fe && fe.task === 'reduction' && fe.components?.length) {
      // 차원축소 결과: 줄인 차원 열(PC1… 등)을 피처로, 정답 비교 열이 있으면 그것을 타겟으로 지도학습
      const refCol = columns.find((c) => c.name === fe.reference)
      if (refCol) { setTarget(refCol.name); setTask(refCol.task) } else {
        // 정답 열이 없으면 줄인 차원 열(서로 상관없음)이 타겟으로 잡히지 않게: 원래 열 중에서 고름
        const alt = columns.find((c) => c.name === p.hermes.suggested_target && !fe.components!.includes(c.name))
          ?? columns.find((c) => !fe.components!.includes(c.name) && !c.id_like)
        if (alt) { setTarget(alt.name); setTask(alt.task) }
      }
      setFeatures(fe.components.filter((f) => columns.some((c) => c.name === f) && f !== refCol?.name))
      const a = allAlgos.find((x) => x.id === 'linear_model') // 적은 수의 축으로 선형 모델이 얼마나 맞히는지
        ?? allAlgos.find((x) => x.id === p.hermes.recommended_algorithm)
      if (a) selectAlgo(a)
      refreshHistory(p.profile.dataset.id)
      return
    }
    if (fe && fe.task === 'clustering' && columns.some((c) => c.name === fe.column)) {
      setTarget(fe.column)
      setTask('classification')
      setFeatures(fe.features.filter((f) => columns.some((c) => c.name === f))) // 군집을 만든 피처로 규칙 설명
      const dt = allAlgos.find((x) => x.id === 'decision_tree')
      if (dt) selectAlgo(dt)
      refreshHistory(p.profile.dataset.id)
      return
    }
    const a = allAlgos.find((x) => x.id === (ex?.algorithm ?? kept?.algorithm ?? p.hermes.recommended_algorithm))
    if (a) {
      selectAlgo(a)
      if (ex?.hyperparams) setHp({ ...defaultsOf(a), ...ex.hyperparams })
    }
    if (ex?.test_size) setTestSize(ex.test_size)
    refreshHistory(p.profile.dataset.id)
  }, [allAlgos, selectAlgo, refreshHistory])

  const loadExample = (id: string) => {
    setLoading(true)
    api.loadExample(id).then(applyDataset).catch((e) => notify(e.message)).finally(() => setLoading(false))
  }
  const upload = (f: File) => {
    setLoading(true)
    api.upload(f).then(applyDataset).catch((e) => notify(`업로드 실패: ${e.message}`)).finally(() => setLoading(false))
  }

  const changeTarget = (t: string) => {
    const old = target
    const oldCol = cols.find((c) => c.name === old)
    setTarget(t)
    const col = cols.find((c) => c.name === t)
    if (col) setTask(col.task)
    setFeatures((fs) => {
      const next = fs.filter((f) => f !== t)
      // 추천은 피처 자리가 시간 열(0~1개)이라 예전 상품 열을 피처로 옮기지 않음
      return !recMode && old && oldCol && !oldCol.id_like && !next.includes(old) ? [...next, old] : next
    })
  }

  const availability = (a: Algorithm): string | null => {
    if (!payload) return null
    if (a.max_rows && payload.profile.n_rows > a.max_rows) return `${a.max_rows.toLocaleString()}행 이하 전용`
    if (a.input_mode === 'unsupervised') return null // 타겟 없이 피처만 씀
    if (!targetCol) return null
    if (a.input_mode === 'timeseries') return targetCol.kind !== 'numeric' ? '수치형 값 열 필요' : null
    if (a.input_mode === 'recommend') return cols.length < 2 ? '사용자·상품 열 필요' : null
    if (a.input_mode === 'survival') {
      if (targetCol.kind !== 'numeric') return '수치형 시간 열 필요'
      return cols.some((c) => c.name !== target && c.unique === 2) ? null : '사건 여부(두 값) 열 없음'
    }
    if (a.input_mode === 'group') {
      if (targetCol.kind !== 'numeric') return '수치형 타겟 필요'
      const [lo, hi] = a.group_levels ?? [2, 2]
      if (!cols.some((c) => c.name !== target && c.unique >= lo && c.unique <= hi)) {
        return lo === hi ? `수준이 ${lo}개인 그룹 변수 없음` : `수준이 ${lo}~${hi}개인 그룹 변수 없음`
      }
      return null
    }
    if (!a.tasks.includes(task)) return `${TASK_LABEL[task]}에는 사용 불가`
    if (a.binary_only && targetCol.unique !== 2) return '클래스 2개인 타겟 전용'
    return null
  }

  // ---------------------------------------------------------- 스펙 & 코드 미리보기
  const spec: ExperimentSpec | null = useMemo(() => {
    if (!payload || !algo || (!target && !unsupervised)) return null
    return {
      dataset_id: payload.profile.dataset.id, algorithm_id: algo.id, target: unsupervised ? reference : target, task: effectiveTask,
      features: groupMode || (tsMode && !exogMode && !seriesMode) ? [] : exogMode || seriesMode ? features.filter((f) => f !== target && f !== group) : recMode ? features.filter((f) => f !== target && f !== group).slice(0, 1) : features, group: groupMode || tsMode || svMode || recMode ? group : null, hyperparams: hp, test_size: testSize, seed,
      cv_folds: unsupervised || tsMode || svMode || recMode ? 0 : cvFolds,
      deep_diagnostics: algo.template === 'ml' && deep,
      impute: algo.template === 'ml' ? impute : 'median', missing_flag: algo.template === 'ml' && missingFlag,
    }
  }, [payload, target, reference, algo, unsupervised, tsMode, exogMode, seriesMode, svMode, recMode, effectiveTask, groupMode, features, group, hp, testSize, seed, cvFolds, deep, impute, missingFlag])
  const chat = useChat(payload?.profile.dataset.id ?? null, experiment?.id ?? null, spec ?? {})
  const advice = useMemo(() => latestAdvice(chat.msgs), [chat.msgs])
  const specKey = spec ? JSON.stringify(spec) : ''
  const stale = !!experiment && specKey !== expSpecKey
  const specKeyRef = useRef(specKey)
  specKeyRef.current = specKey

  useEffect(() => {
    if (!spec) { setPreview(null); setPreviewError(null); return }
    const seq = ++previewSeq.current
    const h = window.setTimeout(() => {
      api.preview(spec)
        .then((r) => { if (seq === previewSeq.current) { setPreview(r.code); setPreviewError(null); setWarnings(r.warnings) } })
        .catch((e) => { if (seq === previewSeq.current) { setPreview(null); setPreviewError(e.message); setWarnings([]) } })
    }, 250)
    return () => window.clearTimeout(h)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [specKey])

  // ---------------------------------------------------------- 실행
  const runSpec = useCallback(async (spec: ExperimentSpec | null) => {
    if (!spec || running) return
    setRunning(true)
    try {
      const exp = await api.run(spec)
      if (datasetRef.current !== spec.dataset_id) return // 실행 중 데이터셋이 바뀜 → 결과는 기록에만 남김
      setExperiment(exp)
      setExpSpecKey(JSON.stringify(spec))
      setResTab(exp.status === 'success' ? 'summary' : 'hermes')
      if (exp.status === 'success') setVizTab('model')
      else notify(`실행 실패: ${exp.error}`)
      if (exp.saved_files && exp.status === 'success') {
        const short = (p: string) => p.split(/[\\/]/).slice(-3).join('/')
        notify(`소스 저장됨: ${short(exp.saved_files.python)} · ${short(exp.saved_files.r)}${exp.saved_files.data_python ? ' (데이터 CSV 포함)' : ''}`)
      }
      refreshHistory(spec.dataset_id)
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setRunning(false)
    }
  }, [running, refreshHistory])
  const run = useCallback(() => runSpec(spec), [runSpec, spec])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.ctrlKey && e.key === 'Enter') run() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [run])

  const pickExperiment = async (id: number) => {
    try {
      showExperiment(await api.experiment(id))
    } catch (e) {
      notify((e as Error).message)
    }
  }
  // 실험의 설정을 제어판에 그대로 불러오고 결과를 보여 준다 (기록 선택, 자동 탐색 후)
  const showExperiment = (exp: Experiment) => {
    const a = allAlgos.find((x) => x.id === exp.algorithm_id)
    if (a) { setAlgoId(a.id); setPartId(a.part) }
    setHp(exp.hyperparams)
    if (isUnsupervised(exp.task)) setReference(exp.target)
    else setTarget(exp.target)
    if (exp.task === 'classification' || exp.task === 'regression') setTask(exp.task)
    setFeatures(exp.features)
    keepExog.current = true
    keepGroup.current = true
    keepEvent.current = true
    keepRec.current = exp.task === 'recommend' ? exp.algorithm_id : null
    keepSeries.current = exp.algorithm_id
    setGroup(exp.group_col)
    setTestSize(exp.test_size)
    setSeed(exp.seed)
    setCvFolds(exp.cv_folds ?? 0)
    const isMl = allAlgos.find((a) => a.id === exp.algorithm_id)?.template === 'ml'
    const [expImpute, expFlag] = [(exp.impute ?? 'median').split('+')[0] as ImputeMethod, (exp.impute ?? '').includes('+flag')]
    if (isMl) { setDeep(!!exp.deep); setImpute(expImpute); setMissingFlag(expFlag) } // 예전 실험(NULL) = 심화 진단 없이 · 중앙값
    setExperiment(exp)
    setExpSpecKey(JSON.stringify({
      dataset_id: exp.dataset_id, algorithm_id: exp.algorithm_id, target: exp.target, task: exp.task,
      features: exp.task === 'test' || (exp.task === 'forecast' && !a?.exog && !a?.series) ? [] : exp.features,
      group: exp.task === 'test' || exp.task === 'forecast' || exp.task === 'survival' || exp.task === 'recommend' ? exp.group_col : null,
      hyperparams: exp.hyperparams, test_size: exp.test_size, seed: exp.seed, cv_folds: exp.cv_folds ?? 0,
      deep_diagnostics: !!exp.deep,
      impute: isMl ? expImpute : 'median', missing_flag: isMl && expFlag,
    }))
    setVizTab('model')
  }

  // ---------------------------------------------------------- 자동 탐색: 탐색 → 최적값으로 실행 (엔진이 한 번에)
  const tune = async (opts: TuneOptions) => {
    if (!spec || running) return
    const submitted = specKey
    setRunning(true)
    setTuning(true)
    try {
      const exp = await api.tune(spec, opts)
      if (datasetRef.current !== spec.dataset_id) return
      if (specKeyRef.current === submitted) {
        showExperiment(exp) // 최적값을 제어판에 반영
      } else {
        // 탐색 중에 사용자가 설정을 바꿨으면 그 설정은 두고 결과만 보여 준다 (결과에는 '설정이 바뀌었습니다' 표시)
        setExperiment(exp)
        setExpSpecKey('')
        setVizTab('model')
      }
      setResTab(exp.status === 'success' ? 'summary' : 'hermes')
      const t = exp.tuning
      if (t) notify(`자동 탐색 완료: 교차검증 ${t.current == null ? '현재 설정 비교 불가' : fmt(t.current)} → ${fmt(t.best)}. 최적값으로 실험 #${exp.id}을 실행했습니다.`)
      refreshHistory(spec.dataset_id)
    } catch (e) {
      notify((e as Error).message)
    } finally {
      setRunning(false)
      setTuning(false)
    }
  }
  const tuneBlocked = running ? '실행 중입니다' : unsupervised ? (effectiveTask === 'reduction' ? '차원축소는 자동 탐색 대신 결과의 스크리 그래프·이웃 보존도를 참고하세요' : '비지도학습은 자동 탐색 대신 결과의 군집 수 비교 그래프를 참고하세요') : algo?.template === 'select' ? '특성 선택은 자동 탐색 대신 고를 피처 수를 바꿔 기준 모델 성능을 비교하세요' : tsMode ? '시계열은 ARIMA의 [차수 자동 탐색]을 켜거나 검증 RMSE로 설정을 비교하세요' : svMode ? '생존분석은 하이퍼파라미터 탐색 대상이 아닙니다 — 변수 구성을 바꿔 일치도·AIC를 비교하세요' : recMode ? '추천은 자동 탐색 대신 설정을 바꿔 가며 NDCG@K를 비교하세요 (실험 비교 탭)' : previewError ?? (!spec ? '데이터와 모델을 먼저 고르세요' : null)

  const targetUnique = cols.find((c) => c.name === target)?.unique ?? 0
  const tuneKind: TuneKind = effectiveTask === 'regression' ? 'regression' : targetUnique === 2 ? 'binary' : 'multiclass'

  // 누수 의심 열(타겟과 거의 똑같이 움직임)은 데이터·타겟마다 한 번 피처에서 자동으로 뺀다. 사용자가 다시 넣으면 그대로 둔다.
  const featuresRef = useRef(features)
  featuresRef.current = features
  const datasetId = payload?.profile.dataset.id ?? null
  const predictive = !!datasetId && !!target && !unsupervised && !tsMode && !svMode && !recMode
    && (effectiveTask === 'classification' || effectiveTask === 'regression')
  useEffect(() => {
    if (!predictive || !datasetId) return
    const key = `${datasetId}|${target}`
    if (leakChecked.current.has(key)) return
    let alive = true
    api.explore(datasetId, 'quality', { a: target, b: effectiveTask }).then((q) => {
      if (!alive || datasetRef.current !== datasetId) return
      leakChecked.current.add(key)
      const leak = new Set(q.issues.filter((i) => (i.id === 'leakage' || i.id === 'missing_target') && i.level === 'bad').flatMap((i) => i.columns))
      const drop = featuresRef.current.filter((f) => leak.has(f)) // 응답이 온 시점의 피처 기준
      if (!drop.length) return
      setFeatures((fs) => fs.filter((f) => !leak.has(f)))
      notify(`누수 의심 열을 피처에서 뺐습니다: ${drop.join(', ')} — 정답(타겟 '${target}')을 알고 나서야 생기는 값으로 보입니다. 예측 시점에 알 수 있는 값이 확실하면 피처에 다시 넣으세요.`)
    }).catch(() => { /* 점검 실패는 무시 (데이터 탐색 카드가 따로 알려 줌) */ })
    return () => { alive = false }
  }, [predictive, datasetId, target, effectiveTask])

  const closeSettings = useCallback(() => setShowSettings(false), [])
  const algoName = (id: string) => allAlgos.find((a) => a.id === id)?.name ?? id

  // ---------------------------------------------------------- 헤르메스 대화
  const applyAction = (a: ChatAction) => {
    if (a.type === 'set_features' && a.features) {
      setFeatures(a.features)
    } else if (a.algorithm_id) {
      const target = allAlgos.find((x) => x.id === a.algorithm_id)
      if (!target) return
      if (target.id !== algoId || a.type === 'set_algorithm') {
        setAlgoId(target.id)
        setPartId(target.part)
        setHp({ ...defaultsOf(target), ...(a.hyperparams ?? {}) })
      } else {
        setHp((h) => ({ ...h, ...(a.hyperparams ?? {}) }))
      }
    }
    notify('헤르메스의 제안을 적용했습니다. ▶ 실행으로 결과를 확인하세요.')
  }
  // 특성 선택 결과 → 고른 피처만 남기고 예측 모델(랜덤포레스트)로 바꿔 둠 (타겟·문제 유형은 그대로)
  const applySelection = (feats: string[]) => {
    setFeatures(feats)
    const rf = allAlgos.find((x) => x.id === 'random_forest')
    if (rf) { setAlgoId(rf.id); setPartId(rf.part); setHp(defaultsOf(rf)) }
    notify(`고른 피처 ${feats.length}개를 피처로 지정하고 모델을 랜덤포레스트로 바꿨습니다. ▶ 실행해 원래 피처의 결과와 비교해 보세요.`)
  }
  const applyScenario = (a: ChatAction, andRun: boolean): boolean => {
    const al = allAlgos.find((x) => x.id === a.algorithm_id)
    const isUnsup = al?.input_mode === 'unsupervised'
    if (!al || !payload || (!a.target && !isUnsup)) return false
    if (andRun && running) { notify('다른 실험이 실행 중입니다. 끝난 뒤 다시 누르세요.'); return false }
    const isSv = al.input_mode === 'survival' || al.input_mode === 'recommend' // 생존분석·추천: 두 번째 열(group)과 피처를 함께 씀
    const isRec = al.input_mode === 'recommend'
    const isGroup = al.input_mode === 'group' || al.input_mode === 'timeseries' // 두 번째 열(그룹·시간)을 쓰고 피처는 없음
    const supTask: Task = isGroup || isSv || isUnsup || !a.task || isUnsupervised(a.task) || a.task === 'test' ? task : a.task
    const nextTask: Task = isUnsup ? al.tasks[0] : supTask
    const nextHp = { ...defaultsOf(al), ...(a.hyperparams ?? {}) }
    const exogTs = al.input_mode === 'timeseries' && (!!al.exog || !!al.series) // 수요예측은 시나리오의 영향 변수를 씀
    const feats = isGroup && !exogTs ? features : (a.features ?? []).filter((f) => (!isUnsup && !exogTs && !isRec) || (f !== a.target && f !== a.group))
    setAlgoId(al.id)
    setPartId(al.part)
    setHp(nextHp)
    if (isUnsup) setReference(a.target ?? '')
    else setTarget(a.target!)
    setTask(supTask)
    setFeatures(feats)
    if (exogTs) keepExog.current = true
    if (isGroup) keepGroup.current = true
    if (al.input_mode === 'survival') keepEvent.current = true
    if (isRec) keepRec.current = al.id
    if (al.series) keepSeries.current = al.id
    setGroup(isGroup || isSv ? a.group ?? null : group)
    setCvFolds(isUnsup || isSv || al.input_mode === 'timeseries' ? 0 : a.cv_folds ?? 0)
    if (andRun) {
      // 상태 반영을 기다리지 않고 같은 내용의 스펙으로 바로 실행 (키 순서는 spec useMemo와 동일)
      runSpec({
        dataset_id: payload.profile.dataset.id, algorithm_id: al.id, target: isUnsup ? a.target ?? '' : a.target!,
        task: al.input_mode === 'timeseries' ? 'forecast' : isRec ? 'recommend' : isSv ? 'survival' : isGroup ? 'test' : nextTask,
        features: isGroup && !exogTs ? [] : feats, group: isGroup || isSv ? a.group ?? null : null, hyperparams: nextHp,
        test_size: testSize, seed, cv_folds: isUnsup || isSv || al.input_mode === 'timeseries' ? 0 : a.cv_folds ?? 0,
        deep_diagnostics: al.template === 'ml' && deep,
        impute: al.template === 'ml' ? impute : 'median', missing_flag: al.template === 'ml' && missingFlag,
      })
    } else {
      notify(`시나리오 '${a.title}' 설정을 적용했습니다. ▶ 실행으로 결과를 확인하세요.`)
    }
    return true
  }
  const askChart = (msg: string) => {
    setResTab('chat')
    if (chat.busy) { notify('헤르메스가 답변 중입니다. 답변이 끝난 뒤 다시 눌러 주세요.'); return }
    chat.send(msg)
  }
  /** 해설 문장의 '→ 그래프 보기': 모델 결과 탭으로 바꾸고 그 카드로 스크롤 */
  const showChart = (name: string) => {
    setVizTab('model')
    setTimeout(() => {
      const el = name.split('|').map((n) => document.querySelector<HTMLElement>(`.viz-panel .card[data-chart^="${n}"]`)).find(Boolean)
      if (!el) { notify('이 실험에는 해당 그래프가 없습니다.'); return }
      el.scrollIntoView({ behavior: 'smooth', block: 'center' })
      el.classList.add('flash')
      setTimeout(() => el.classList.remove('flash'), 1600)
    }, 120)
  }
  const askReferences = () => {
    setResTab('chat')
    if (chat.busy) { notify('헤르메스가 답변 중입니다. 답변이 끝난 뒤 다시 눌러 주세요.'); return }
    chat.send(
      `이 실험과 비슷한 문제를 다룬 레퍼런스를 찾아줘. Kaggle(대회·노트북·데이터셋), GitHub 저장소, 논문을 각각 2~3개씩. `
        + `각 자료마다 링크, 이 실험과의 관련성, 바로 시도해 볼 만한 아이디어(피처 엔지니어링·알고리즘·하이퍼파라미터 범위)를 정리하고, `
        + `적용할 만한 설정 변경이 있으면 제안해줘. 현재: ${algo?.name ?? ''}, ${unsupervised ? `피처 ${features.length}개` : `타겟 ${target}`}, ${TASK_LABEL[effectiveTask]}.`,
    )
  }
  const canRun = !!spec && !previewError && !running

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <img src="/favicon.svg" alt="" />
          <div>
            <b>HERMES</b>
            <span>AI 데이터과학자</span>
          </div>
        </div>
        <div className="env">
          {engineDown ? <span className="bad">● 엔진 연결 안 됨</span> : env && (
            <>
              <span className="ok">● Python {env.python}</span>
              <span className={env.rscript ? 'ok' : 'warn'}>● R {env.rscript ? '감지됨' : '없음 (코드 생성만)'}</span>
            </>
          )}
        </div>
        <ModelPicker status={chat.status} busy={chat.busy} onSelect={chat.selectModel} onRefresh={chat.refreshStatus} />
        <div className="history">
          {history.length > 0 && (
            <select value={experiment?.id ?? ''} onChange={(e) => e.target.value && pickExperiment(+e.target.value)}>
              <option value="">실험 기록 ({history.length})</option>
              {groupByDay(history).map(([day, items]) => (
                <optgroup key={day} label={day}>
                  {items.map((h) => (
                    <option key={h.id} value={h.id}>{h.created_at.slice(11, 16)} · #{h.id} {algoName(h.algorithm_id)} · {isUnsupervised(h.task) ? TASK_LABEL[h.task] + (h.target ? ` (정답 ${h.target})` : '') : h.target}{h.tuned ? ' · 🎯탐색' : ''} {h.status === 'error' ? '· 실패' : ''}</option>
                  ))}
                </optgroup>
              ))}
            </select>
          )}
        </div>
        <button className="icon-btn" onClick={() => setShowSettings(true)} title="설정 (저장 폴더 등)">⚙</button>
        {running ? (
          <button className="run stop" onClick={() => api.cancelRun().catch(() => {})} title="실행 중인 실험을 중지합니다">
            <span className="spinner light" /> 실험 중… ■ 중지
          </button>
        ) : (
          <button className="run" disabled={!canRun} onClick={run} title={previewError ?? 'Ctrl+Enter'}>▶ 실행</button>
        )}
      </header>

      {engineDown && (
        <div className="banner">헤르메스 엔진에 연결할 수 없습니다. <code>start.bat</code>으로 실행했는지 확인하세요.</div>
      )}

      <main className="main">
        <DataPanel
          examples={examples} payload={payload} loading={loading} onUpload={upload} onExample={loadExample}
          target={target} onTarget={changeTarget} task={task} onTask={setTask}
          groupMode={groupMode} tsMode={tsMode} noSplit={algo?.template === 'ts_anomaly'} exogMode={exogMode} seriesMode={seriesMode} svMode={svMode} recMode={recMode} ratingMode={ratingMode} kmMode={algo?.id === 'kaplan_meier'} group={group} onGroup={(g) => setGroup(g || null)}
          unsupTask={unsupervised ? effectiveTask : null} reference={reference}
          onReference={(r) => { setReference(r); if (r) setFeatures((fs) => fs.filter((f) => f !== r)) }}
          features={features} onFeatures={setFeatures}
          testSize={testSize} onTestSize={setTestSize} seed={seed} onSeed={setSeed} cvFolds={cvFolds} onCvFolds={setCvFolds} deep={deep} onDeep={setDeep} deepAvailable={algo?.template === 'ml'}
          impute={impute} onImpute={setImpute} missingFlag={missingFlag} onMissingFlag={setMissingFlag}
          hasMissing={!!payload?.profile.columns.some((c) => features.includes(c.name) && c.missing > 0)} groupLevels={algo?.group_levels ?? [2, 2]}
          goalChat={
            <ChatPanel compact chat={chat} datasetReady={!!payload} algoName={algoName} onApply={applyAction}
              onScenario={applyScenario} running={running} />
          }
        />
        <ModelPanel
          parts={parts} partId={partId} onPart={setPartId} algoId={algoId} onAlgo={selectAlgo}
          availability={availability} advice={advice} hp={hp} onHp={(k, v) => setHp((h) => ({ ...h, [k]: v }))}
          onResetHp={() => algo && setHp(defaultsOf(algo))} task={effectiveTask} onTune={tune} tuneBlocked={tuneBlocked} tuneKind={tuneKind}
        />
        <VizPanel
          payload={payload} target={unsupervised ? reference : target} task={effectiveTask} experiment={experiment} history={history} algoName={algoName}
          tab={vizTab} onTab={setVizTab} onPick={pickExperiment} onAsk={askChart} onNotify={notify} onDataset={applyDataset} keep={{ task: effectiveTask, features, algorithm: algo?.id ?? null }}
          onDropFeature={predictive ? (c) => setFeatures((fs) => fs.filter((f) => f !== c)) : undefined}
        />
        <ResultPanel
          experiment={experiment} stale={stale} preview={preview} previewError={previewError} warnings={warnings}
          algo={algo} running={running} tab={resTab} onTab={setResTab}
          datasetId={payload?.profile.dataset.id ?? null} chat={chat} algoName={algoName}
          onApply={applyAction} onScenario={applyScenario} onAskReferences={askReferences} onShowChart={showChart}
          onRRun={onRRun} onTuneR={onTuneR} onNotify={notify} tuning={tuning} onDataset={applyDataset} onSelectFeatures={applySelection}
        />
      </main>

      {showSettings && <SettingsDialog onClose={closeSettings} onSaved={notify} />}
      {toast && <div className="toast" onClick={() => setToast(null)}>{toast}</div>}
    </div>
  )
}


/** 실험 기록을 날짜별로 묶는다 (created_at은 이 PC의 현지 시각 'YYYY-MM-DDTHH:MM:SS'). 최신순 유지 */
function groupByDay<T extends { created_at: string }>(items: T[]): [string, T[]][] {
  const ymd = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
  const now = new Date()
  const today = ymd(now)
  const yesterday = ymd(new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1))
  const label = (day: string) => {
    const [y, m, d] = day.split('-').map(Number)
    const wd = '일월화수목금토'[new Date(y, m - 1, d).getDay()]
    const md = `${m}월 ${d}일 (${wd})`
    if (day === today) return `오늘 · ${md}`
    if (day === yesterday) return `어제 · ${md}`
    return y === now.getFullYear() ? md : `${y}년 ${md}`
  }
  const groups = new Map<string, T[]>()
  for (const it of items) {
    const key = label(it.created_at.slice(0, 10))
    const g = groups.get(key)
    if (g) g.push(it)
    else groups.set(key, [it])
  }
  return [...groups]
}
