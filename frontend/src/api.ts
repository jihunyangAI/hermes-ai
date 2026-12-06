// 헤르메스 엔진 API 클라이언트와 타입

export type Task = 'regression' | 'classification' | 'test' | 'clustering' | 'anomaly' | 'reduction' | 'forecast' | 'survival' | 'recommend'
export const isUnsupervised = (t: Task | undefined | null) => t === 'clustering' || t === 'anomaly' || t === 'reduction'

export interface HyperParam {
  search?: (number | string | boolean)[] // 자동 탐색 후보
  key: string
  label: string
  type: 'int' | 'float' | 'bool' | 'enum'
  widget: 'slider' | 'number' | 'select' | 'toggle'
  default: number | string | boolean
  min?: number
  max?: number
  step?: number
  options?: string[]
  help?: string
  tasks?: Task[]
}

export interface Reference {
  type: string
  title: string
  url?: string
  authors?: string
  year?: number
  doi?: string
}

export interface Algorithm {
  id: string
  part: string
  template: string
  requires?: string[] // 선택 설치 구성요소 (예: torch)
  r_support?: boolean // false = Python 전용 (R 코드 없음)
  name: string
  tasks: Task[]
  input_mode: 'features' | 'group' | 'unsupervised' | 'timeseries' | 'survival' | 'recommend'
  max_rows?: number // 이 행 수를 넘으면 쓸 수 없음 (메모리·시간)
  group_levels?: [number, number]
  binary_only: boolean
  exog?: boolean // 시계열 + 영향 변수(피처) — 수요예측
  series?: boolean // 여러 시계열 (피처 = 시계열을 나누는 열)
  rating?: boolean // 추천 중 평점 예측: 피처 자리 = 평점 열
  needs_text?: boolean // 상품 열이 이름·설명 같은 글이어야 함 (콘텐츠 기반)
  description: string
  hyperparameters: HyperParam[]
  references?: Reference[]
}

export interface Part {
  id: string
  name: string
  description: string
  algorithms: Algorithm[]
}

export interface Column {
  name: string
  kind: 'numeric' | 'categorical' | 'boolean' | 'datetime'
  dtype: string
  missing: number
  unique: number
  id_like: boolean
  task: Task
  stats?: { mean: number; std: number; min: number; median: number; max: number }
  hist?: { counts: number[]; edges: number[] }
  /** 오른쪽 꼬리가 긴 양수 열: 로그 구간 히스토그램 (edges는 원래 단위) */
  hist_log?: { counts: number[]; edges: number[] }
  box?: BoxStats | null
  /** 값 종류가 15개 이하인 수치형: 값별 개수 */
  values?: { value: number; count: number }[]
  top?: { value: string; count: number }[]
  date_like?: boolean
}

/** 상자그림 다섯 숫자 요약 + IQR(1.5배) 밖 개수 */
export interface BoxStats { n: number; q1: number; median: number; q3: number; mean: number; lowerfence: number; upperfence: number; outliers: number }

// ---------------------------------------------------------------- 데이터 탐색 집계 (/datasets/{id}/explore)
export interface AssocRow { feature: string; value: number; method: '|r|' | 'η' | 'V'; kind: Column['kind']; mi: number | null }
export interface Association { target: string; target_type: 'categorical' | 'numeric'; rows: AssocRow[]; n_used: number }
export type Relation = { x: string; target: string; strength: number | null; method: string } & (
  | { kind: 'num_by_class'; edges: number[]; groups: { level: string; box: BoxStats | null; density: number[]; n: number }[] }
  | { kind: 'cat_by_class'; x_levels: string[]; y_levels: string[]; counts: number[][] }
  | { kind: 'num_num'; points: { x: number[]; y: number[] }; n: number; trend: { x: number[]; y: (number | null)[] } | null; pearson: number | null; spearman: number | null }
  | { kind: 'target_by_cat'; groups: { level: string; box: BoxStats }[] }
)
export interface PairData {
  x: string; y: string; n: number; sampled: boolean; points: { x: number[]; y: number[] }
  trend: { x: number[]; y: (number | null)[] } | null; pearson: number | null
  color?: { name: string; type: 'numeric'; values: (number | null)[] } | { name: string; type: 'categorical'; values: string[]; levels: string[] }
}
export interface TrendData { date: string; value: string | null; unit: string; x: string[]; count: number[]; mean?: (number | null)[] }
export interface AssocMatrix {
  columns: string[]; kinds: Column['kind'][]; matrix: (number | null)[][]; methods: string[][]; signed: boolean[][]
  cluster_order: number[]; truncated: boolean
}
export interface MissingPattern {
  columns: string[]; missing: number[]; patterns: { columns: string[]; count: number }[]
  complete_rows: number; corr: (number | null)[][] | null; n_rows: number
}
// 데이터 점검: 비정상 항목(심각도·설명·관련 열) + 열별 이상치 요약 + 분류 타겟 분포
export type QualityLevel = 'bad' | 'warn' | 'info'
export type QualityFix = 'hidden_na' | 'inf' | 'numeric_text' | 'sentinel' | 'labels' | 'constant' | 'duplicates'
export type MissingMode = 'keep' | 'drop' | 'impute' | 'impute_flag'
// 정리한 사본에서도 이어 갈 화면 설정
export interface CleanKeep { task: Task; features: string[]; algorithm: string | null }
export interface QualityIssue { id: string; level: QualityLevel; title: string; detail: string; columns: string[]; count: number; fix: QualityFix | null; optional?: boolean }
export interface Quality {
  n_rows: number; issues: QualityIssue[]; target: string | null
  outliers: { column: string; n: number; mild: number; extreme: number; log: boolean; lo: number; hi: number }[]
  target_info: { n_classes: number; minority: string; minority_share: number; majority_share: number; rare: string[] } | null
}
type ExploreKind = { association: Association; relation: Relation; pair: PairData; trend: TrendData; matrix: AssocMatrix; missing: MissingPattern; quality: Quality }

export interface Dataset {
  id: string
  name: string
  source: 'upload' | 'example'
  file_name: string
  encoding: string
  sep: string
  n_rows: number
  n_cols: number
}

export interface Example {
  id: string
  name: string
  file: string
  task: Task
  target: string | null // 비지도학습: 정답 비교 열 (없으면 null)
  group?: string
  features?: string[]
  hyperparams?: Record<string, number | string | boolean>
  test_size?: number // 검증 비율 (없으면 지금 값 유지)
  algorithm: string
  description: string
  source: string
}

export interface DatasetPayload {
  profile: {
    dataset: Dataset
    n_rows: number
    n_cols: number
    columns: Column[]
    correlation: { columns: string[]; matrix: (number | null)[][] } | null
    suggested_target: string
  }
  preview: { columns: string[]; data: unknown[][] }
  hermes: { points: string[]; recommended_algorithm: string; suggested_target: string; task: Task }
  example?: Example
  // 실험 결과로 만든 데이터셋 (차원축소: components = 줄인 차원 열, reference = 정답 비교 열)
  from_experiment?: { id: number; task: Task; column: string; features: string[]; components?: string[]; reference?: string }
  // 데이터 점검에서 정리한 사본: 무엇을 했는지
  cleaned?: { from: string; log: string[]; n_before: number; n_after: number; target: string | null; task: Task | null; features: string[]; algorithm: string | null }
}

export interface Commentary {
  points: string[]
  suggestions: string[]
  // 새 형식 (섹션별 해설). 예전 실험은 열 때 엔진이 다시 만들어 준다
  headline?: string
  badges?: { label: string; value: string; tone: 'good' | 'ok' | 'bad' }[]
  results?: string[]
  hyperparams?: { key: string; label: string; value: string; meaning: string; comment: string; tuned: boolean }[]
  why?: { how: string; strengths: string[]; good_when: string[]; context: string[] }
  issues?: { issue: string; fix: string }[]
  limits?: { issue: string; fix: string }[]
  tries?: string[]
}

export interface ExperimentResult {
  task: Task
  metrics: Record<string, number>
  train_metrics?: Record<string, number>
  baseline?: Record<string, number>
  model_stats?: Record<string, number>
  coefficients?: { term: string; coef: number; std_err: number | null; p_value: number | null; ci_low: number | null; ci_high: number | null; odds_ratio?: number; hazard_ratio?: number; hr_low?: number; hr_high?: number }[]
  feature_importance?: { feature: string; value: number }[]
  classes?: string[]
  n_train?: number
  n_test?: number
  test?: {
    alpha: number
    method?: 'anova' | 'mannwhitney'
    alternative?: string
    equal_var?: boolean
    groups: string[]
    ci?: (number | null)[]
    reject: boolean
    group_stats: { group: string; n: number; mean: number; median?: number; sd: number }[]
    posthoc?: { pair: string; diff: number; p_adj: number; lower: number; upper: number; reject: boolean }[]
  }
  plots: {
    confusion_matrix?: { labels: string[]; matrix: number[][] }
    roc_curve?: { fpr: number[]; tpr: number[]; auc: number; positive_class: string }
    pr_curve?: { precision: number[]; recall: number[]; ap: number; base_rate: number; positive_class: string }
    // 테스트 예측확률 표본(최대 2,000행): y = 클래스 번호, p = 이진이면 양성 확률, 다중이면 클래스별 확률
    proba_sample?: { y: number[]; p: number[] | number[][]; n_test: number }
    residual_by_feature?: { feature: string; x: (number | null)[] }[]
    silhouette?: { groups: { cluster: number; n: number; mean: number; values: number[] }[]; mean: number; n: number }
    actual_vs_pred?: { actual: number[]; predicted: number[] }
    residuals?: { predicted: number[]; residual: number[] }
    groups?: Record<string, number[]>
    loss_curve?: { loss: number[]; val_score: number[] | null; val_metric: string }
    // 비지도학습
    scatter?: { x: number[]; y: number[]; explained?: number[]; group?: number[]; score?: number[] }
    // 차원축소: 줄인 공간의 지도 (group = 정답 비교 열 값), 스크리, 적재량
    embed?: { x: number[]; y: number[]; group?: (string | null)[]; axes: string[] }
    scree?: { ratio: number[]; cumulative: number[] }
    loadings?: { features: string[]; components: string[]; values: number[][]; numeric?: boolean[] }
    score_hist?: { counts: number[]; edges: number[]; threshold: number | null; signed?: boolean }
    outlier_columns?: { kind: 'column' | 'main'; features: string[]; high: number[]; low: number[]; bounds?: ([number, number] | null)[] }
    k_scan?: { k: number[]; silhouette: (number | null)[]; inertia?: number[]; bic?: number[] }
    dendrogram?: { icoord: number[][]; dcoord: number[][]; labels: string[]; cut: number }
    kdist?: { rank: number[]; dist: number[]; eps: number; suggest: number }
  }
  n_rows?: number
  n_features?: number
  n_encoded?: number
  profile?: {
    groups: string[]
    sizes: number[]
    numeric: { feature: string; mean: number; group_mean: (number | null)[]; z: (number | null)[] }[]
    categorical: { feature: string; top: ({ value: string; share: number } | null)[] }[]
  }
  reference?: { column: string; clusters?: number[]; values?: string[]; counts?: number[][]; positive?: string; n_positive?: number; n_levels?: number }
  reduction?: { method: string; columns: string[]; explained?: number[]; cumulative?: number[]; features?: string[]; communality?: number[]; uniqueness?: number[] }
  // 특성 선택: 원래 피처마다 점수·순위와 고른 피처
  // 시계열 예측: 실제 값, 검증 구간 예측(마지막 n_test시점), 미래 예측 (95% 구간), 잔차 자기상관
  forecast?: {
    x: (string | number)[]; y: number[]; n_train: number; period: number; log: boolean
    test_pred: number[]; test_lo: number[]; test_hi: number[]
    x_future: (string | number)[]; future: number[]; future_lo: number[]; future_hi: number[]
    resid_acf: number[]; acf_bound: number; order?: number[]; seasonal_order?: number[]
    resid_pacf?: number[]
    decomp?: { trend: number[]; seasonal: number[]; resid: number[]; log: boolean; strength_seasonal: number } | null
    interval?: 'model' | 'empirical' // 예측 구간: 모형 이론 / 과거 오차로 정한 경험적 폭 (LightGBM 수요예측)
    // 수요예측 영향 변수: 미래 값 가정 방법과 (SARIMAX) 변수별 효과
    exog?: { features: string[]; columns: string[]; assumption: string | null
      effects: { term: string; coef: number; p_value: number | null; ci_low: number | null; ci_high: number | null; pct: number | null }[] }
  }
  // 생존분석: 그룹별(KM) 또는 위험 점수 1/3 구간별(Cox) 카플란-마이어 곡선과 중앙 생존시간
  survival?: {
    time_label: string; group_label: string | null
    groups: { name: string; n: number; events: number; median: number | null; median_lo: number | null; median_hi: number | null
      times: number[]; surv: number[]; lower: (number | null)[]; upper: (number | null)[]; t_max?: number
      at_risk?: { t: number[]; n: number[] } }[]
    logrank: { chi2: number; df: number; p_value: number } | null
  }
  // 추천: 상위 K개 지표 곡선(모델·인기 기반), 사용자별 예시, 인기 분포, (연관 규칙) 규칙 표, (아이템 CF) 비슷한 상품
  recommend?: {
    k: number; split: string; time_col: string | null
    curve: { k: number[]; precision: number[]; recall: number[]; ndcg: number[]; hit_rate: number[]; baseline_recall?: number[]; baseline_ndcg?: number[] }
    examples: { user: string; history: string[]; truth: string[]; recs: { item: string; hit: boolean }[] }[]
    popularity: number[]; rec_counts: number[]; top20_share: number
    n_interactions: number; n_train: number; n_test: number; cold_items: number
    rules?: { antecedent: string; consequent: string; support: number; confidence: number; lift: number; count: number }[]
    n_rules?: number; n_baskets?: number; rule_users?: number; support_used?: number; basket_size?: number
    similar?: { item: string; neighbors: { item: string; sim: number }[] }[]
  }
  // 평점 예측: 숨긴 평점의 실제·예측 (최대 2000개), 사용자별 추천 예시, 상품 편향 상·하위
  rating?: {
    scale: [number, number]; mean: number; n_cold: number; levels: number[] | null
    test_actual: number[]; test_pred: number[]
    examples: { user: string; history: { item: string; rating: number }[]; recs: { item: string; pred: number; actual: number | null }[] }[]
    item_bias: { item: string; bias: number; n: number }[]; item_bias_low: { item: string; bias: number; n: number }[]
    user_bias_sd: number; item_bias_sd: number
  }
  // 시계열 이상 탐지(STL): 실제 값·평소 예상(추세 + 계절)·분해 성분·로버스트 z
  tsa?: {
    x: (string | number)[]; y: number[]; expected: number[]; period: number; log: boolean
    trend: number[]; seasonal: number[]; resid: number[]; z: number[]; threshold: number; anomalies: number[]
  }
  // 여러 시계열 수요예측: 시계열별 실제·검증 예측·미래 예측(상위 200개, 판매량 순), 백테스트, 수요 유형
  panel?: {
    x: (string | number)[]; x_future: (string | number)[]; n_test: number; period: number; folds: number; keys: string[]; filled: number
    series: { name: string; y: number[]; pred: number[]; future: number[]; lo: number[]; hi: number[]; wape: number | null
      total: number; zero_share: number; adi: number | null; cv2: number | null; type: string }[]
    n_series: number; types: Record<string, number>
    backtest: { origins: (string | number)[]; wape: (number | null)[]; naive_wape: (number | null)[]; by_step: (number | null)[] }
    method?: string
  }
  selection?: { method: string; score_label: string; features: { name: string; score: number; rank: number; selected: boolean }[]; selected: string[] }
  top_anomalies?: { row: number; score: number; values: Record<string, string | number | boolean | null>; reason?: { feature: string; dir: 'high' | 'low' } | null }[]
  coef_nonzero?: { nonzero: number; total: number }
  // 심화 진단 (켰을 때만): 순열 중요도, 상위 3개 변수의 부분의존도(+ICE), 데이터 크기별 학습 곡선
  explain?: {
    scoring: string
    permutation: { feature: string; mean: number; std: number }[]
    pdp: { feature: string; categorical: boolean; grid: (number | string)[]; label: string; average?: number[]; by_class?: Record<string, number[]>; ice?: number[][] }[]
    learning_curve?: { sizes: number[]; train_mean: number[]; train_std: number[]; valid_mean: number[]; valid_std: number[] }
  }
  versions?: Record<string, string>
  cv?: {
    folds: number
    scores: Record<string, number | null>[]
    mean: Record<string, number | null>
    std: Record<string, number | null>
  }
}

export interface Experiment {
  id: number
  dataset_id: string
  algorithm_id: string
  part: string
  task: Task
  target: string
  features: string[]
  group_col: string | null
  hyperparams: Record<string, number | string | boolean>
  test_size: number
  seed: number
  cv_folds?: number | null
  deep?: number | null
  impute?: string | null // 'knn', 'iterative+flag' … (NULL = 예전 실험 = 중앙값)
  status: 'success' | 'error'
  error: string | null
  result: ExperimentResult | null
  code_python: string
  code_r: string
  hermes: Commentary
  log: string
  runtime_sec: number
  created_at: string
  saved_files?: { python: string; r: string; data_python?: string } // 실행 직후 응답에만 포함
  has_model?: boolean // 학습된 모델 파일이 있어 [모델 저장]·[예측하기]를 쓸 수 있음
  r_run?: RRun | null
  tuning?: Tuning | null
}

export type HPVal = number | string | boolean
/** 하이퍼파라미터 자동 탐색 결과 (학습 데이터 교차검증으로 비교한 후보 조합) */
export type TuneMethod = 'random' | 'grid' | 'halving' | 'sobol' | 'tpe' | 'gp' | 'cmaes'
export type TuneKind = 'binary' | 'multiclass' | 'regression'
export type SearchOverride = Record<string, HPVal[] | { low: number; high: number }>
export interface TuneOptions { nIter: number; method: TuneMethod; scoring: string; prune: boolean; override?: SearchOverride }
export const TUNE_METHODS: { id: TuneMethod; label: string; help: string; range?: boolean }[] = [
  { id: 'random', label: '무작위 탐색', help: '후보 목록에서 조합을 무작위로 뽑아 비교합니다. 빠르고 무난한 기본값.' },
  { id: 'grid', label: '격자 탐색 (모든 조합)', help: '후보 목록의 모든 조합을 시험합니다. 조합 수는 고정이고, 하이퍼파라미터가 많으면 오래 걸립니다.' },
  { id: 'halving', label: '연속 절반 버리기 (Halving)', help: '조합 수의 3배 후보를 적은 행으로 먼저 평가하고, 상위 1/3만 남겨 행을 늘려 다시 평가합니다. 큰 데이터에서 시간 대비 효율이 좋습니다.' },
  { id: 'sobol', label: '준난수 (Sobol)', help: '범위 안을 고르게 덮도록 뽑습니다. 적은 횟수에서 무작위보다 빈틈이 적습니다.', range: true },
  { id: 'tpe', label: '베이지안 최적화 (TPE)', help: '지금까지 점수가 좋았던 쪽을 집중해서 탐색합니다 (Optuna 기본 방식). 후보 목록 사이 값도 시험합니다.', range: true },
  { id: 'gp', label: '베이지안 최적화 (가우시안 프로세스)', help: '점수 지도를 추정해 가장 유망한 곳을 고릅니다. 시험 횟수가 적을 때 강하지만 계산이 무겁습니다 (PyTorch 필요).', range: true },
  { id: 'cmaes', label: '진화 전략 (CMA-ES)', help: '좋은 조합 주변으로 탐색 분포를 옮겨 갑니다. 연속 값이 많을 때 강하고, 범주형 값은 무작위로 뽑습니다.', range: true },
]
export const TUNE_SCORING: Record<TuneKind, { id: string; label: string }[]> = {
  binary: [{ id: 'roc_auc', label: 'ROC-AUC' }, { id: 'average_precision', label: 'PR-AUC (불균형에 유리)' }, { id: 'f1', label: 'F1' },
    { id: 'balanced_accuracy', label: '균형 정확도' }, { id: 'accuracy', label: '정확도' }],
  multiclass: [{ id: 'accuracy', label: '정확도' }, { id: 'balanced_accuracy', label: '균형 정확도' }, { id: 'f1_macro', label: 'F1 (macro)' }],
  regression: [{ id: 'r2', label: 'R²' }, { id: 'neg_root_mean_squared_error', label: 'RMSE (작을수록 좋음)' }, { id: 'neg_mean_absolute_error', label: 'MAE (작을수록 좋음)' }],
}
export const TUNE_SCORE_LABEL: Record<string, string> = {
  roc_auc: 'ROC-AUC', accuracy: '정확도', r2: 'R²', average_precision: 'PR-AUC', f1: 'F1', f1_macro: 'F1(macro)',
  balanced_accuracy: '균형 정확도', neg_root_mean_squared_error: '−RMSE', neg_mean_absolute_error: '−MAE',
}
export type TuneState = 'complete' | 'pruned' | 'failed' | 'eliminated'
export interface Tuning {
  method?: TuneMethod
  prune?: boolean
  scoring: string
  folds: number
  n_iter: number
  n_candidates: number
  n_train: number
  search: Record<string, HPVal[]>
  space?: Record<string, { kind: 'cat'; choices: HPVal[] } | { kind: 'int' | 'float'; low: number; high: number; log: boolean }>
  best_params: Record<string, HPVal>
  best: number
  current: number | null
  n_failed?: number
  n_pruned?: number
  importance?: Record<string, number> | null
  halving_note?: string | null
  history?: { order: number; mean: number | null; state: TuneState; partial: number | null; folds_done: number; stage: number | null; n_rows: number | null }[]
  trials: { params: Record<string, HPVal>; mean: number | null; std: number | null; current: boolean; order?: number; state?: TuneState; stage?: number; n_rows?: number; survived?: boolean; rechecked?: boolean }[]
  runtime_sec: number
  code: string
  /** 같은 후보를 R로 다시 평가하는 코드 (R 버전이 있는 모델만) */
  code_r?: string
  n_requested?: number
  r?: TuneR
}
/** R로 같은 후보를 같은 교차검증 조각에서 다시 평가한 결과 */
export interface TuneR {
  status: 'success' | 'error'
  error: string | null
  same_folds: boolean
  rows?: { params: Record<string, HPVal>; python: number | null; r: number | null; r_sd: number | null; current: boolean }[]
  spearman?: number | null
  same_best?: boolean | null
  r_best_index?: number
  /** 값을 바꿔도 R 모델 코드가 같은 하이퍼파라미터 (R 버전이 쓰지 않음) */
  r_ignored?: { key: string; label: string }[]
  /** 후보마다: R 코드가 똑같은 앞쪽 후보 번호 (0부터, 없으면 null) */
  r_same_as?: (number | null)[]
  runtime_sec: number
  log: string
}

export type RunProgress =
  | { running: false }
  | { running: true; kind: 'python' | 'r'; pct: number; step: string; elapsed_sec: number }

export interface CompareRow {
  key: string
  label: string
  python: number | null
  r: number | null
  diff: number | null
  r_term?: string | null
  python_p?: number | null
  r_p?: number | null
}

export interface RRun {
  status: 'success' | 'error'
  error: string | null
  result: { versions?: Record<string, string> } | null
  comparison: {
    same_split: boolean
    metrics: CompareRow[]
    cv: CompareRow[]
    train_metrics: CompareRow[]
    coefficients: CompareRow[]
    n: { python: (number | null)[]; r: (number | null)[] }
    feature_importance: { feature: string; value: number }[]
    agreement?: { ari?: number; flag_jaccard?: number; score_spearman?: number | null; score_rel_diff?: number | null; n: number } | null
    verdict: { level: 'match' | 'close' | 'differ'; points: string[] }
  } | null
  log: string
  runtime_sec: number
  created_at: string
}

export interface ComponentStatus {
  name: string
  size: string
  installed: boolean
  version: string | null
  installing: boolean
  error: string | null
  log: string
}

export interface ExperimentSummary {
  id: number
  dataset_id: string
  algorithm_id: string
  task: Task
  target: string
  status: string
  metrics: Record<string, number> | null
  runtime_sec: number
  created_at: string
  tuned?: number | boolean
}

export interface ExperimentSpec {
  dataset_id: string
  algorithm_id: string
  target: string
  task: Task
  features: string[]
  group: string | null
  hyperparams: Record<string, number | string | boolean>
  test_size: number
  seed: number
  cv_folds: number
  /** 심화 진단 (순열 중요도 · 부분의존도 · 데이터 크기별 학습 곡선) — 머신러닝만, 기본 끔 */
  deep_diagnostics: boolean
  /** 수치형 결측 대체 방식 + 결측 표시 열 — 머신러닝만 (다른 모델은 median·false로 고정) */
  impute: ImputeMethod
  missing_flag: boolean
}
export type ImputeMethod = 'median' | 'knn' | 'iterative'

export interface Prediction {
  n_rows: number
  n_predicted: number
  pred_column: string
  task: Task
  target: string
  warnings: string[]
  distribution?: Record<string, number>
  stats?: { mean: number; min: number; max: number }
  score?: { accuracy?: number; rmse?: number; r2?: number | null; n: number }
  columns: string[]
  preview: (string | number | boolean | null)[][]
  path: string
  file_name: string
  runtime_sec: number
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init)
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* 본문 없음 */
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

const json = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  health: () => request<{ status: string; python: string; rscript: string | null }>('/health'),
  registry: () => request<{ parts: Part[] }>('/registry'),
  examples: () => request<Example[]>('/examples'),
  loadExample: (id: string) => request<DatasetPayload>(`/examples/${id}`, { method: 'POST' }),
  upload: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<DatasetPayload>('/datasets', { method: 'POST', body: fd })
  },
  dataset: (id: string) => request<DatasetPayload>(`/datasets/${id}`),
  explore: <K extends keyof ExploreKind>(id: string, kind: K, args: { a?: string | null; b?: string | null; c?: string | null } = {}) => {
    const q = new URLSearchParams({ kind })
    for (const k of ['a', 'b', 'c'] as const) if (args[k]) q.set(k, args[k]!)
    return request<ExploreKind[K]>(`/datasets/${id}/explore?${q}`)
  },
  preview: (spec: ExperimentSpec) =>
    request<{ code: { python: string; r: string }; warnings: string[]; task: Task }>('/experiments/preview', json(spec)),
  run: (spec: ExperimentSpec) => request<Experiment>('/experiments', json(spec)),
  tune: (spec: ExperimentSpec, o: TuneOptions) =>
    request<Experiment>('/experiments/tune', json({ ...spec, n_iter: o.nIter, method: o.method, scoring: o.scoring, prune: o.prune, search_override: o.override ?? null })),
  experiments: (datasetId: string) => request<ExperimentSummary[]>(`/experiments?dataset_id=${encodeURIComponent(datasetId)}`),
  experiment: (id: number) => request<Experiment>(`/experiments/${id}`),
  codeUrl: (id: number, lang: 'python' | 'r') => `/api/experiments/${id}/code/${lang}`,
  exportModel: (id: number) => request<{ path: string }>(`/experiments/${id}/model/export`, { method: 'POST' }),
  predict: (id: number, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<Prediction>(`/experiments/${id}/predict`, { method: 'POST', body: fd })
  },
  openConsole: (id: number, lang: 'python' | 'r') => request<{ folder: string }>(`/experiments/${id}/console/${lang}`, { method: 'POST' }),
  openRStudio: (id: number) => request<{ folder: string; project: string }>(`/experiments/${id}/rstudio`, { method: 'POST' }),
  components: () => request<Record<string, ComponentStatus>>('/components'),
  installComponent: (id: string) => request<{ started: boolean; installed?: boolean }>(`/components/${id}/install`, { method: 'POST' }),
  openPath: (path: string) => request<{ ok: boolean }>('/open-folder', json({ path })),
  settings: () => request<Settings>('/settings'),
  saveSettings: (s: { source_dir: string | null; save_csv: boolean }) =>
    request<Settings>('/settings', { ...json(s), method: 'PUT' }),
  openSourceFolder: () => request<{ opened: string }>('/settings/open-folder', { method: 'POST' }),
  pickFolder: (initial: string | null) =>
    request<{ path: string | null }>('/settings/pick-folder', { ...json({ initial }), method: 'POST' }),
  runProgress: () => request<RunProgress>('/run/progress'),
  saveReport: (id: number, format: 'html' | 'pdf' | 'docx', charts: { title: string; note: string; section: string; png: string }[]) =>
    request<{ path: string }>(`/experiments/${id}/report`, json({ format, charts })),
  saveOutput: (id: number) => request<{ path: string }>(`/experiments/${id}/output/save`, { method: 'POST' }),
  outputDataset: (id: number) => request<DatasetPayload>(`/experiments/${id}/output/dataset`, { method: 'POST' }),
  cleanDataset: (id: string, body: { target: string | null; fixes: QualityFix[]; missing: MissingMode; keep: CleanKeep; recode?: Record<string, Record<string, string>> }) =>
    request<DatasetPayload>(`/datasets/${id}/clean`, json(body)),
  runR: (id: number) => request<RRun>(`/experiments/${id}/r`, { method: 'POST' }),
  runRTune: (id: number) => request<TuneR>(`/experiments/${id}/r/tune`, { method: 'POST' }),
  cancelRun: () => request<{ cancelled: boolean }>('/experiments/cancel', { method: 'POST' }),
  chatHistory: (datasetId: string) =>
    request<{ session_id: string | null; messages: ChatRecord[]; other_provider?: string }>(`/assistant/history?dataset_id=${encodeURIComponent(datasetId)}`),
  chatApplied: (messageId: number, index: number) => request<{ ok: boolean }>('/assistant/applied', json({ message_id: messageId, index })),
  assistantStatus: (refresh = false) => request<AssistantStatus>(`/assistant/status${refresh ? '?refresh=true' : ''}`),
  setAssistantModel: (provider: string, model: string) => request<AssistantStatus>('/assistant/model', json({ provider, model })),
}

export interface Settings {
  source_dir: string | null
  save_csv: boolean
  default_source_dir: string
  effective_source_dir: string
}

// ---------------------------------------------------------------- 헤르메스 대화 (Claude Code)
export interface AIModel { id: string; label: string; note: string }
export interface AIProvider {
  id: string
  name: string        // Claude / ChatGPT / Gemini
  vendor: string      // Anthropic / OpenAI / Google
  product: string     // Claude Code / Codex CLI / Gemini CLI
  available: boolean
  logged_in: boolean
  reason: 'not_installed' | 'not_logged_in' | null
  install_hint: string
  login_hint: string
  install_url: string
  default_model: string
  models: AIModel[]
  streams: boolean
}
export interface AssistantStatus {
  available: boolean
  logged_in: boolean
  reason: 'not_installed' | 'not_logged_in' | null
  provider: string
  model: string
  label: string       // 'Claude Sonnet', 'ChatGPT · GPT-6-Luna'
  product: string
  install_hint: string
  login_hint: string
  install_url: string
  providers: AIProvider[]
}

export interface ChatAction {
  type: 'set_algorithm' | 'set_hyperparams' | 'set_features' | 'scenario' | 'model_advice'
  algorithm_id?: string
  algorithm_name?: string
  hyperparams?: Record<string, number | string | boolean>
  features?: string[]
  reason: string
  // scenario: 목표에 맞춰 헤르메스가 제안한 실행 가능한 설정 묶음 (엔진이 실행 전 검증을 통과시킨 것만 옴)
  title?: string
  target?: string
  task?: Task
  group?: string | null
  cv_folds?: number
  // model_advice: 목표 기준 추천 / 비추천
  level?: 'recommended' | 'not_recommended'
}

export type ChatEvent =
  | { type: 'delta'; text: string }
  | { type: 'tool'; name: string; label: string }
  | { type: 'done'; session_id: string; text: string; actions: ChatAction[]; message_id: number; model_label?: string }
  | { type: 'error'; message: string; session_id?: string }

export interface ChatRecord {
  id: number
  role: 'user' | 'assistant'
  text: string
  tools: string[]
  actions: ChatAction[]
  applied: boolean[]
  error: boolean
  model_label?: string
}

export interface ChatRequest {
  dataset_id: string
  experiment_id: number | null
  session_id: string | null
  message: string
  current: Partial<ExperimentSpec> & { algorithm_id?: string }
}

/** 답변을 NDJSON 스트림으로 받아 이벤트마다 콜백을 부른다. signal로 중지하면 엔진이 CLI 프로세스도 종료한다. */
export async function chatStream(body: ChatRequest, onEvent: (e: ChatEvent) => void, signal: AbortSignal) {
  const res = await fetch('/api/assistant/chat', { ...json(body), signal })
  if (!res.ok || !res.body) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const b = await res.json()
      if (b?.detail) msg = String(b.detail)
    } catch {
      /* 본문 없음 */
    }
    throw new Error(msg)
  }
  const reader = res.body.getReader()
  const dec = new TextDecoder()
  let buf = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    let nl
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim()
      buf = buf.slice(nl + 1)
      if (line) onEvent(JSON.parse(line) as ChatEvent)
    }
  }
}

// 지표 이름과 표시 형식
export const METRIC_LABEL: Record<string, string> = {
  accuracy: '정확도',
  f1_macro: 'F1 (macro)',
  roc_auc: 'ROC-AUC',
  rmse: 'RMSE',
  mae: 'MAE',
  r2: 'R²',
  t: 't 통계량',
  df: '자유도',
  p_value: 'p-value',
  cohens_d: "Cohen's d",
  F: 'F 통계량',
  df_num: '자유도 (분자)',
  df_denom: '자유도 (분모)',
  eta_squared: 'eta²',
  U: 'U 통계량',
  rank_biserial: '순위이연 상관',
  n_clusters: '군집 수',
  silhouette: '실루엣',
  calinski_harabasz: 'Calinski-Harabasz',
  davies_bouldin: 'Davies-Bouldin',
  inertia: '군집 내 제곱합',
  bic: 'BIC',
  noise_ratio: '잡음 비율',
  ari: '정답 일치 (ARI)',
  nmi: '정답 일치 (NMI)',
  n_anomalies: '이상치 수',
  anomaly_rate: '이상치 비율',
  n_up: '높게 튄 시점',
  n_down: '낮게 튄 시점',
  trend_strength: '추세 세기',
  seasonal_strength: '계절 세기',
  average_precision: '평균 정밀도 (AP)',
  precision: '정밀도',
  recall: '재현율',
  explained_variance: '설명 분산 비율',
  pc1_variance: 'PC1 설명 분산',
  components_for_80: '누적 80% 주성분 수',
  kmo: 'KMO (적합성)',
  bartlett_p: 'Bartlett 구형성 p',
  rmsr: '잔차 상관 RMSR',
  fit_p_value: '요인 수 적합도 p',
  kl_divergence: 'KL 발산',
  trustworthiness: '이웃 보존도',
  ref_silhouette: '정답 분리도 (실루엣)',
  n_components: '차원 수',
  mean_abs_kurtosis: '평균 |첨도| (비정규성)',
  relative_error: '재구성 오차 비율',
  sparsity: '희소성',
  accuracy_all: '정확도 (전체 피처)',
  f1_macro_all: 'F1 (전체 피처)',
  r2_all: 'R² (전체 피처)',
  rmse_all: 'RMSE (전체 피처)',
  n_selected: '고른 피처 수',
  n_features: '전체 피처 수',
  mape: 'MAPE (평균 백분율 오차)',
  wape: 'WAPE (전체 수요 대비 오차)',
  naive_rmse: 'RMSE (단순 예측)',
  skill: '단순 예측 대비 개선',
  interval_coverage: '95% 구간 적중률 (검증)',
  ljung_box_p: '잔차 자기상관 p',
  aic: 'AIC',
  n: '분석 행 수',
  n_events: '사건 수',
  median_survival: '중앙 생존시간',
  logrank_chi2: '로그순위 카이제곱',
  concordance: '일치도 (C-index)',
  lr_chi2: '우도비 카이제곱',
  lr_p_value: '우도비 검정 p',
  precision_at_k: '정밀도@K (추천 중 맞힌 비율)',
  recall_at_k: '재현율@K (정답 중 맞힌 비율)',
  ndcg_at_k: 'NDCG@K (순위까지 반영한 적중)',
  hit_rate: '적중률 (하나 이상 맞힌 사용자)',
  coverage: '커버리지 (추천된 상품 비율)',
  ndcg_vs_popularity: '인기 기반 대비 NDCG',
  n_users: '사용자 수',
  n_items: '상품 수',
  n_eval_users: '검증 사용자 수',
  density: '채워진 칸 비율',
  n_rules: '규칙 수',
  n_test_ratings: '숨긴 평점 수',
  backtest_wape: '백테스트 평균 WAPE',
  n_series: '시계열 수',
  zero_share: '판매 0인 칸 비율',
}

export const PRIMARY_METRIC: Record<Task, string> = {
  classification: 'accuracy',
  regression: 'r2',
  test: 'p_value',
  clustering: 'silhouette',
  anomaly: 'roc_auc',
  reduction: 'trustworthiness',
  forecast: 'rmse',
  survival: 'concordance',
  recommend: 'ndcg_at_k',
}

export const TASK_LABEL: Record<Task, string> = {
  regression: '회귀',
  classification: '분류',
  test: '가설검정',
  clustering: '군집',
  anomaly: '이상치 탐지',
  reduction: '차원축소',
  forecast: '시계열 예측',
  survival: '생존분석',
  recommend: '추천',
}

export function fmt(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '-∞'
  const a = Math.abs(v)
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2)
  return Number(v.toFixed(digits)).toString()
}
