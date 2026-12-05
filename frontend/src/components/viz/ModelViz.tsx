import { isValidElement, useMemo, useState } from 'react'
import type { ReactElement } from 'react'
import type { Experiment, Tuning } from '../../api'
import { METRIC_LABEL, TUNE_METHODS, TUNE_SCORE_LABEL, fmt } from '../../api'
import { PALETTE, Plot } from '../../Plot'
import { ChartCard, SECTION_LABEL } from './ChartCard'
import type { Badge, Section } from './ChartCard'
import { C, Empty, mean, normInv, pdpPick, sd } from './common'
import { diagnosticCards } from './diagCards'
import { explainCards } from './explainCards'
import { ReportBar } from './ReportBar'
import { recommendCards } from './recommendCards'
import { ratingCards } from './ratingCards'
import { panelCards } from './panelCards'
import { tsaCards } from './tsaCards'
import { exogEffectCard, forecastCards, reductionCards, selectionCards, survivalCards, unsupervisedCards } from './taskCards'

// ---------------------------------------------------------------- 모델 결과 탭: 카드를 만들고 묶음(한눈에 / 진단 / 영향)으로 나눠 놓는다
export function ModelViz({ exp, onNotify }: { exp: Experiment; onNotify: (m: string) => void }) {
  const r = exp.result
  if (exp.status !== 'success' || !r) return <Empty text="실행이 실패해 그릴 결과가 없습니다. 결과 패널의 로그를 확인하세요." />
  const pl = r.plots ?? {}
  const cards: ReactElement[] = []

  if (r.selection) cards.push(...selectionCards(exp))
  if (r.forecast) cards.push(...forecastCards(exp))
  const exogCard = r.forecast ? exogEffectCard(exp) : null
  if (exogCard) cards.push(exogCard)
  if (r.survival) cards.push(...survivalCards(exp))
  if (r.recommend) cards.push(...recommendCards(exp))
  if (r.rating) cards.push(...ratingCards(exp))
  if (r.panel) cards.push(...panelCards(exp))
  if (r.tsa) cards.push(...tsaCards(exp))
  if (pl.confusion_matrix) cards.push(<ConfusionCard key="cm" section="summary" exp={exp} />)
  if (pl.roc_curve) {
    const roc = pl.roc_curve
    cards.push(
      <ChartCard key="roc" section="diag" name="ROC_곡선" title="양성과 음성을 얼마나 잘 가르나 (ROC)"
        badges={[{ label: 'AUC', value: fmt(roc.auc, 3), tone: roc.auc >= 0.8 ? 'good' : roc.auc >= 0.65 ? 'warn' : 'bad' }]}
        help="기준값을 바꿔 가며 양성을 맞힌 비율(세로)과 음성을 양성으로 잘못 본 비율(가로)을 그린 곡선입니다. 왼쪽 위로 붙을수록 좋고, 회색 대각선은 동전 던지기 수준입니다. AUC = 곡선 아래 넓이(0.5 무작위 ~ 1 완벽).">
        <Plot height={290} data={[
          { type: 'scatter', mode: 'lines', x: roc.fpr, y: roc.tpr, name: `양성 = ${roc.positive_class}`, line: { color: C.model, width: 2.5 }, fill: 'tozeroy', fillcolor: 'rgba(52,81,209,0.08)' },
          { type: 'scatter', mode: 'lines', x: [0, 1], y: [0, 1], name: '무작위', line: { dash: 'dash', color: C.muted } },
        ]} layout={{ xaxis: { title: { text: '거짓 양성 비율' }, range: [0, 1] }, yaxis: { title: { text: '참 양성 비율' }, range: [0, 1.02] } }} />
      </ChartCard>,
    )
  }
  if (pl.actual_vs_pred) cards.push(<ActualVsPredCard key="avp" section="summary" exp={exp} />)
  if (pl.residuals) cards.push(...residualCards(exp))
  cards.push(...diagnosticCards(exp)) // PR·임계값·보정·클래스별·잔차 vs 변수
  if (pl.loss_curve) {
    const lc = pl.loss_curve
    const ep = lc.loss.map((_, i) => i + 1)
    cards.push(
      <ChartCard key="loss" section="diag" name="학습_곡선" title="학습이 충분히 됐나 (학습 곡선)"
        badges={[{ label: '에포크', value: String(lc.loss.length) }]}
        help="손실이 계속 내려가는 중에 끝났다면 반복 수를 늘려 보세요. 검증 점수가 꺾여 내려가면 과적합이 시작된 것입니다.">
        <Plot height={290} data={[
          { type: 'scatter', mode: 'lines', x: ep, y: lc.loss, name: '학습 손실', line: { color: C.model, width: 2.5 }, hovertemplate: '에포크 %{x}<br>손실 %{y:.4f}<extra></extra>' },
          ...(lc.val_score ? [{ type: 'scatter' as const, mode: 'lines' as const, x: ep, y: lc.val_score, name: `검증 ${lc.val_metric}`, yaxis: 'y2', line: { color: C.actual, width: 2, dash: 'dot' as const }, hovertemplate: '에포크 %{x}<br>검증 %{y:.4f}<extra></extra>' }] : []),
        ]} layout={{
          xaxis: { title: { text: '에포크 (반복)' } }, yaxis: { title: { text: '손실' } },
          ...(lc.val_score ? { yaxis2: { title: { text: `검증 ${lc.val_metric}` }, overlaying: 'y', side: 'right' } } : {}),
          legend: { orientation: 'h', y: 1.12 },
        }} />
      </ChartCard>,
    )
  }
  if (r.cv && cvKeys(r.cv).length) cards.push(<CvCard key="cv" section="diag" exp={exp} />)
  if (exp.tuning && tuningParams(exp.tuning).length) cards.push(<TuningCard key="tune" section="diag" tuning={exp.tuning} />)
  if (exp.tuning?.history && exp.tuning.history.length > 2) cards.push(<TuneHistoryCard key="tune-hist" section="diag" tuning={exp.tuning} />)
  if (exp.tuning?.importance && Object.keys(exp.tuning.importance).length > 1) cards.push(<TuneImportanceCard key="tune-imp" section="diag" tuning={exp.tuning} />)
  if (r.feature_importance?.length && !r.selection) {
    const fi = [...r.feature_importance].slice(0, 15).reverse()
    cards.push(
      <ChartCard key="fi" section="explain" name="변수_중요도" title="어느 변수가 예측을 가장 좌우하나"
        note={r.feature_importance.length > 15 ? `상위 15개만 표시 (전체 ${r.feature_importance.length}개)` : undefined}
        help="모델이 학습 중에 각 변수를 얼마나 많이 썼는지(트리: 불순도 감소, 선형: |표준화 계수|)입니다. 값이 크다고 원인이라는 뜻은 아니며, 서로 상관이 높은 변수는 중요도를 나눠 가집니다.">
        <Plot height={Math.max(200, 50 + fi.length * 22)} onPoint={r.explain?.pdp?.length ? (pt) => pdpPick.set(`${exp.id}:${String(pt.y)}`) : undefined} data={[{ type: 'bar', orientation: 'h', name: '중요도', y: fi.map((f) => f.feature), x: fi.map((f) => f.value), marker: { color: C.model }, hovertemplate: '%{y}: %{x:.4f}<extra></extra>' }]}
          layout={{ margin: { l: 120, r: 16, t: 10, b: 36 } }} />
      </ChartCard>,
    )
  }
  cards.push(...explainCards(exp)) // 심화 진단 (켰을 때만)
  if (!r.survival && !exogCard && r.coefficients?.length && r.coefficients.every((c) => c.ci_low != null && c.ci_high != null)) {
    const cs = r.coefficients.filter((c) => c.term !== 'const').slice(0, 25).reverse()
    const nSig = cs.filter((c) => c.p_value != null && c.p_value < 0.05).length
    cards.push(
      <ChartCard key="coef" section="explain" name="계수_신뢰구간" title="각 변수가 결과를 어느 쪽으로 얼마나 움직이나"
        badges={[{ label: '유의한 변수', value: `${nSig}/${cs.length}`, tone: nSig ? 'good' : 'plain' }]}
        note="파란 점 = p < 0.05 (유의), 회색 = 유의하지 않음"
        help="점 = 계수(변수가 1단위 커질 때 결과의 변화), 막대 = 95% 신뢰구간. 막대가 빨간 0선을 지나면 효과가 0일 수도 있다는 뜻입니다.">
        <Plot height={Math.max(200, 60 + cs.length * 24)} data={[{
          type: 'scatter', mode: 'markers', name: '계수', y: cs.map((c) => c.term), x: cs.map((c) => c.coef),
          error_x: { type: 'data', symmetric: false, array: cs.map((c) => c.ci_high! - c.coef), arrayminus: cs.map((c) => c.coef - c.ci_low!), color: C.muted },
          marker: { size: 9, color: cs.map((c) => (c.p_value != null && c.p_value < 0.05 ? C.model : '#c3c8d5')) },
          hovertemplate: '%{y}<br>계수 %{x:.4g}<extra></extra>',
        }]} layout={{ margin: { l: 120, r: 16, t: 10, b: 36 }, xaxis: { zeroline: true, zerolinecolor: C.bad }, showlegend: false }} />
      </ChartCard>,
    )
  }
  if (pl.groups && r.test) {
    const t = r.test
    cards.push(
      <ChartCard key="grp" wide name="그룹별_분포" title={`${exp.group_col}에 따라 ${exp.target}이 달라지나`}
        badges={[{ label: 'p', value: fmt(r.metrics.p_value), tone: t.reject ? 'good' : 'plain' }]}
        note={t.reject ? (t.method === 'mannwhitney' ? '두 그룹 값의 크기(순위) 차이가 유의합니다.' : t.groups.length > 2 ? '그룹 평균 사이에 유의한 차이가 있습니다.' : '두 그룹의 평균 차이가 유의합니다.') : '유의한 차이가 없습니다.'}
        help="상자 = 가운데 50% 범위, 가운데 실선 = 중앙값, 점선 = 평균, 점 = 각 행. 상자끼리 많이 겹치면 차이가 있어도 작은 것입니다.">
        <Plot height={300} data={Object.entries(pl.groups).map(([g, v], i) => ({
          type: 'box', y: v, name: `${exp.group_col} = ${g}`, boxpoints: 'all', jitter: 0.4, pointpos: 0,
          marker: { color: PALETTE[i % PALETTE.length], size: 5, opacity: 0.6 }, boxmean: true,
        }))} layout={{ yaxis: { title: { text: exp.target } }, showlegend: false }} />
      </ChartCard>,
    )
  }
  cards.push(...unsupervisedCards(exp))
  if (r.task === 'reduction') cards.push(...reductionCards(exp))

  return (
    <>
      <ReportBar exp={exp} onNotify={onNotify} />
      <Sections cards={cards} />
    </>
  )
}

/** 카드의 section 값으로 묶고, 묶음이 둘 이상이면 바로가기 칩을 단다 */
function Sections({ cards }: { cards: ReactElement[] }) {
  const order: Section[] = ['summary', 'diag', 'explain']
  const groups = order.map((s) => ({
    s, items: cards.filter((c) => (isValidElement(c) ? ((c.props as { section?: Section }).section ?? 'summary') : 'summary') === s),
  })).filter((g) => g.items.length)
  // 카드가 적으면 묶지 않고 한 격자에 (묶음마다 한 장씩이면 빈칸만 늘어남)
  if (groups.length <= 1 || cards.length < 5) return <div className="viz-grid">{cards}</div>
  const jump = (s: Section) => document.getElementById(`viz-sec-${s}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  return (
    <>
      <nav className="viz-jump" aria-label="그래프 묶음 바로가기">
        {groups.map((g) => <button key={g.s} onClick={() => jump(g.s)}>{SECTION_LABEL[g.s]} <span>{g.items.length}</span></button>)}
      </nav>
      {groups.map((g) => (
        <section key={g.s} className="viz-section" id={`viz-sec-${g.s}`}>
          <h4>{SECTION_LABEL[g.s]}</h4>
          <div className="viz-grid">{g.items}</div>
        </section>
      ))}
    </>
  )
}

// ---------------------------------------------------------------- 분류: 혼동행렬 (개수 / 재현율 / 정밀도 보기, 틀린 칸은 빨강)
function ConfusionCard({ exp }: { exp: Experiment; section: Section }) {
  const { labels, matrix } = exp.result!.plots.confusion_matrix!
  const [mode, setMode] = useState<'count' | 'row' | 'col'>('count')
  const rowSum = matrix.map((r) => r.reduce((a, b) => a + b, 0))
  const colSum = labels.map((_, j) => matrix.reduce((a, r) => a + r[j], 0))
  const val = (i: number, j: number) => {
    const v = matrix[i][j]
    if (mode === 'row') return rowSum[i] ? v / rowSum[i] : 0
    if (mode === 'col') return colSum[j] ? v / colSum[j] : 0
    return v
  }
  const z = matrix.map((r, i) => r.map((_, j) => val(i, j)))
  const max = Math.max(...z.flat(), 1e-9)
  const txt = (v: number) => (mode === 'count' ? String(v) : `${(v * 100).toFixed(0)}%`)
  const diag = z.map((r, i) => r.map((v, j) => (i === j ? v : null)))
  const off = z.map((r, i) => r.map((v, j) => (i !== j ? v : null)))
  const xs = labels.map((l) => `예측 ${l}`), ys = labels.map((l) => `실제 ${l}`)
  const acc = exp.result!.metrics.accuracy
  const hv = mode === 'count' ? '%{z}' : '%{z:.1%}'
  return (
    <ChartCard section="summary" name="혼동행렬" title="무엇을 무엇으로 헷갈렸나 (혼동행렬)"
      badges={acc != null ? [{ label: '정확도', value: fmt(acc, 3), tone: 'plain' }] : undefined}
      tools={(
        <div className="mini-seg" role="group" aria-label="혼동행렬 보기">
          {([['count', '개수'], ['row', '재현율'], ['col', '정밀도']] as const).map(([k, l]) => (
            <button key={k} className={mode === k ? 'on' : ''} onClick={() => setMode(k)}>{l}</button>
          ))}
        </div>
      )}
      help={<>대각선(파랑) = 맞힌 행, 그 밖(빨강) = 틀린 행입니다. <b>재현율</b> 보기는 실제 클래스(가로줄)마다 몇 %를 맞혔는지, <b>정밀도</b> 보기는 그 클래스로 예측한 것(세로줄) 중 몇 %가 맞았는지를 보여 줍니다.</>}>
      <Plot height={Math.max(260, 120 + labels.length * 44)} data={[
        { type: 'heatmap', name: '맞힘', z: diag, x: xs, y: ys, zmin: 0, zmax: max, colorscale: [[0, '#eef1fd'], [1, C.model]], showscale: false,
          text: diag.map((r) => r.map((v) => (v == null ? '' : txt(v)))), texttemplate: '%{text}', hovertemplate: `%{y} / %{x}: ${hv}<extra></extra>`, xgap: 2, ygap: 2, hoverongaps: false },
        { type: 'heatmap', name: '틀림', z: off, x: xs, y: ys, zmin: 0, zmax: max, colorscale: [[0, '#fdf0f1'], [1, C.bad]], showscale: false,
          text: off.map((r) => r.map((v) => (v == null ? '' : txt(v)))), texttemplate: '%{text}', hovertemplate: `%{y} / %{x}: ${hv}<extra></extra>`, xgap: 2, ygap: 2, hoverongaps: false },
      ]} layout={{ yaxis: { autorange: 'reversed', type: 'category' }, xaxis: { type: 'category', side: 'top' }, margin: { l: 90, r: 10, t: 40, b: 20 } }} />
    </ChartCard>
  )
}

// ---------------------------------------------------------------- 회귀: 실제 vs 예측 (±RMSE 띠, 크게 틀린 점 강조)
function ActualVsPredCard({ exp }: { exp: Experiment; section: Section }) {
  const r = exp.result!
  const { actual, predicted } = r.plots.actual_vs_pred!
  const lo = Math.min(...actual, ...predicted), hi = Math.max(...actual, ...predicted)
  const rmse = r.metrics.rmse ?? Math.sqrt(mean(actual.map((a, i) => (a - predicted[i]) ** 2)))
  const big = actual.map((a, i) => Math.abs(a - predicted[i]) > 2 * rmse)
  const pick = (want: boolean) => actual.map((_, i) => i).filter((i) => big[i] === want)
  const ok = pick(false), bad = pick(true)
  const badges: Badge[] = []
  if (r.metrics.r2 != null) badges.push({ label: 'R²', value: fmt(r.metrics.r2, 3), tone: r.metrics.r2 >= 0.7 ? 'good' : r.metrics.r2 >= 0.3 ? 'warn' : 'bad' })
  badges.push({ label: 'RMSE', value: fmt(rmse, 3) })
  return (
    <ChartCard section="summary" name="실제_vs_예측" title="예측이 실제와 얼마나 가까운가" badges={badges}
      note={bad.length ? `빨간 점 ${bad.length}개 = 오차가 RMSE의 2배를 넘는 행 (테스트 ${actual.length}행 중)` : undefined}
      help="점이 대각선(완벽한 예측)에 붙을수록 좋습니다. 띠 = ±RMSE(평균적인 오차 폭). 한쪽 끝에서 점이 대각선 아래·위로 휘면 큰 값이나 작은 값을 체계적으로 덜 예측하는 것입니다.">
      <Plot height={300} data={[
        { type: 'scatter', mode: 'lines', x: [lo, hi, hi, lo], y: [lo + rmse, hi + rmse, hi - rmse, lo - rmse], fill: 'toself', fillcolor: C.modelSoft, line: { width: 0 }, hoverinfo: 'skip', name: '±RMSE' },
        { type: 'scatter', mode: 'lines', x: [lo, hi], y: [lo, hi], line: { dash: 'dash', color: C.ink, width: 1 }, name: '완벽한 예측' },
        { type: 'scattergl', mode: 'markers', x: ok.map((i) => actual[i]), y: ok.map((i) => predicted[i]), marker: { size: 5, color: C.model, opacity: 0.45 }, name: '테스트', hovertemplate: '실제 %{x:.3g}<br>예측 %{y:.3g}<extra></extra>' },
        ...(bad.length ? [{ type: 'scattergl', mode: 'markers', x: bad.map((i) => actual[i]), y: bad.map((i) => predicted[i]), marker: { size: 7, color: C.bad, opacity: 0.85 }, name: '크게 틀림', hovertemplate: '실제 %{x:.3g}<br>예측 %{y:.3g}<extra>크게 틀림</extra>' }] : []),
      ]} layout={{ xaxis: { title: { text: '실제값' } }, yaxis: { title: { text: '예측값' } }, legend: { orientation: 'h', y: 1.1 } }} />
    </ChartCard>
  )
}

// ---------------------------------------------------------------- 회귀: 잔차 진단 (예측값별 잔차 · 분포 · 정규 QQ)
function residualCards(exp: Experiment): ReactElement[] {
  const res = exp.result!.plots.residuals!
  const rs = res.residual
  const m = mean(rs), s = sd(rs) || 1
  const sorted = [...rs].sort((a, b) => a - b)
  const n = sorted.length
  const theo = sorted.map((_, i) => normInv((i + 0.5) / n))
  const std = sorted.map((v) => (v - m) / s)
  const lim = Math.max(3, ...theo.map(Math.abs))
  const skew = rs.reduce((a, v) => a + ((v - m) / s) ** 3, 0) / (n || 1)
  const kurt = rs.reduce((a, v) => a + ((v - m) / s) ** 4, 0) / (n || 1) - 3
  return [
    <ChartCard key="res" section="diag" name="잔차_플롯" title="오차에 남은 패턴이 있나 (잔차 플롯)"
      help="잔차 = 실제 − 예측. 점이 0선 위아래로 고르게 흩어져 있으면 좋습니다. 깔때기처럼 벌어지면 큰 값일수록 오차가 커지는 것(로그 변환 고려), 곡선 모양이면 모델이 놓친 비선형 관계가 있는 것입니다.">
      <Plot height={290} data={[
        { type: 'scattergl', mode: 'markers', name: '잔차', x: res.predicted, y: rs, marker: { size: 5, color: C.model, opacity: 0.45 }, hovertemplate: '예측 %{x:.3g}<br>잔차 %{y:.3g}<extra></extra>' },
      ]} layout={{ xaxis: { title: { text: '예측값' } }, yaxis: { title: { text: '잔차 (실제 − 예측)' }, zeroline: true, zerolinecolor: C.bad, zerolinewidth: 1.5 }, showlegend: false }} />
    </ChartCard>,
    <ChartCard key="resdist" section="diag" name="잔차_분포_QQ" title="오차가 고르게 퍼져 있나 (분포 · 정규 QQ)"
      badges={[
        { label: '왜도', value: fmt(skew, 2), tone: Math.abs(skew) < 0.5 ? 'good' : Math.abs(skew) < 1 ? 'warn' : 'bad' },
        { label: '꼬리(첨도)', value: fmt(kurt, 1), tone: kurt < 1 ? 'good' : kurt < 3 ? 'warn' : 'bad' },
      ]}
      help="왼쪽: 잔차 히스토그램 — 0을 중심으로 좌우 대칭이면 좋습니다. 오른쪽: 정규 QQ — 점이 대각선 위에 있으면 잔차가 정규분포를 따릅니다. 양 끝이 대각선에서 멀어지면 극단적인 오차가 정규분포보다 자주 나오는 것입니다(신뢰구간·p값 해석에 주의). 왜도 |값| < 0.5면 대체로 대칭, 첨도가 0보다 크게 클수록 꼬리가 두껍습니다(큰 오차가 자주 나옴).">
      <Plot height={290} data={[
        { type: 'histogram', name: '잔차', x: rs, nbinsx: 40, marker: { color: C.model, line: { color: '#fff', width: 1 } }, xaxis: 'x', yaxis: 'y', hovertemplate: '%{x}: %{y}행<extra></extra>' },
        { type: 'scattergl', mode: 'markers', name: '표준화 잔차', x: theo, y: std, marker: { size: 4, color: C.model, opacity: 0.6 }, xaxis: 'x2', yaxis: 'y2', hovertemplate: '이론 %{x:.2f}<br>실제 %{y:.2f}<extra></extra>' },
        { type: 'scatter', mode: 'lines', name: '정규분포', x: [-lim, lim], y: [-lim, lim], line: { color: C.bad, dash: 'dash', width: 1 }, xaxis: 'x2', yaxis: 'y2', hoverinfo: 'skip' },
      ]} layout={{
        showlegend: false, bargap: 0.02,
        xaxis: { domain: [0, 0.46], title: { text: '잔차' } }, yaxis: { title: { text: '행 수' } },
        xaxis2: { domain: [0.56, 1], title: { text: '정규분포 분위수' }, anchor: 'y2' }, yaxis2: { anchor: 'x2', title: { text: '표준화 잔차' } },
      }} />
    </ChartCard>,
  ]
}

// 카드 컴포넌트의 section prop은 Sections가 묶을 때만 읽는다 (컴포넌트 안에서는 쓰지 않음)

// ---------------------------------------------------------------- 교차검증: 폴드별 점수가 얼마나 흔들리나
const CV_SCALED = ['accuracy', 'f1_macro', 'roc_auc', 'r2', 'precision', 'recall', 'average_precision']
function cvKeys(cv: NonNullable<NonNullable<Experiment['result']>['cv']>): string[] {
  return Object.keys(cv.mean).filter((k) => CV_SCALED.includes(k) && cv.scores.some((s) => s[k] != null))
}
function finalTrials(t: Tuning) {
  return t.trials.filter((x) => x.mean != null && x.survived !== false)
}
function tuningParams(t: Tuning): string[] {
  const trials = finalTrials(t)
  return trials.length < 2 ? [] : Object.keys(t.search).filter((k) => new Set(trials.map((x) => String(x.params[k]))).size > 1)
}

function CvCard({ exp }: { exp: Experiment; section: Section }) {
  const r = exp.result!
  const cv = r.cv!
  const keys = cvKeys(cv)
  const labels = keys.map((k) => METRIC_LABEL[k] ?? k)
  const worst = Math.max(...keys.map((k) => cv.std[k] ?? 0))
  return (
    <ChartCard section="diag" name="교차검증_폴드" title={`데이터를 바꿔도 성능이 안정적인가 (${cv.folds}겹 교차검증)`}
      badges={[{ label: '최대 표준편차', value: fmt(worst, 3), tone: worst < 0.03 ? 'good' : worst < 0.08 ? 'warn' : 'bad' }]}
      help="회색 점 = 폴드(조각)마다의 점수, 파란 막대 = 평균 ± 표준편차, 황동 다이아몬드 = 따로 떼어 둔 테스트 점수. 점들이 넓게 흩어져 있으면 데이터를 어떻게 나누느냐에 따라 성능이 크게 달라지는 것이니, 테스트 점수 하나만 믿지 마세요.">
      <Plot height={Math.max(220, 80 + keys.length * 46)} data={[
        { type: 'scatter', mode: 'markers', name: '폴드', y: keys.flatMap((_, i) => cv.scores.map(() => labels[i])), x: keys.flatMap((k) => cv.scores.map((s) => s[k])),
          marker: { color: C.muted, size: 8, opacity: 0.8 }, hovertemplate: '%{y}<br>폴드 점수 %{x:.4f}<extra></extra>' },
        { type: 'scatter', mode: 'markers', name: '평균 ± 표준편차', y: labels, x: keys.map((k) => cv.mean[k]),
          error_x: { type: 'data', array: keys.map((k) => cv.std[k] ?? 0), color: C.model, thickness: 2.5, width: 6 },
          marker: { color: C.model, size: 11, symbol: 'line-ns', line: { width: 3, color: C.model } }, hovertemplate: '%{y}<br>평균 %{x:.4f}<extra></extra>' },
        { type: 'scatter', mode: 'markers', name: '테스트', y: labels, x: keys.map((k) => r.metrics[k] ?? null),
          marker: { color: C.actual, size: 11, symbol: 'diamond' }, hovertemplate: '%{y}<br>테스트 %{x:.4f}<extra></extra>' },
      ]} layout={{ yaxis: { type: 'category', autorange: 'reversed' }, xaxis: { title: { text: '점수' } }, legend: { orientation: 'h', y: 1.12 }, margin: { l: 110, r: 16, t: 36, b: 40 } }} />
    </ChartCard>
  )
}

// ---------------------------------------------------------------- 자동 탐색 이력: 시험할수록 점수가 좋아졌나 (연속 절반 버리기는 단계별 생존)
function TuneHistoryCard({ tuning }: { tuning: Tuning; section: Section }) {
  const h = tuning.history ?? []
  const scoreLabel = TUNE_SCORE_LABEL[tuning.scoring] ?? tuning.scoring
  const method = TUNE_METHODS.find((m) => m.id === (tuning.method ?? 'random'))?.label ?? ''
  if (tuning.method === 'halving') {
    const stages = [...new Set(h.map((x) => x.n_rows ?? 0))].sort((a, b) => a - b)
    const survivors = tuning.trials.filter((x) => x.survived && !x.rechecked).length
    return (
      <ChartCard section="diag" name="하이퍼파라미터_탐색_단계" title="단계마다 어떤 후보가 살아남았나 (연속 절반 버리기)"
        badges={[{ label: '단계', value: `${stages.length}개` }, { label: '처음 후보', value: `${h.length}개` }, { label: '끝까지', value: `${survivors}개`, tone: 'good' }]}
        help="점 하나 = 후보 조합 하나가 마지막으로 평가된 단계. 적은 행으로 먼저 평가해 점수 상위 1/3만 다음 단계(행 3배)로 올렸습니다. 황동 점이 마지막 단계(가장 많은 행)까지 살아남은 후보입니다. 적은 행에서 늦게 좋아지는 조합은 일찍 떨어질 수 있습니다.">
        <Plot height={280} data={[
          ...[false, true].map((surv) => {
            const pts = tuning.trials.filter((x) => x.mean != null && !x.rechecked && !!x.survived === surv)
            return {
              type: 'scatter' as const, mode: 'markers' as const, name: surv ? '끝까지 살아남음' : '중간 탈락',
              x: pts.map((x) => x.n_rows ?? 0), y: pts.map((x) => x.mean),
              marker: { color: surv ? C.actual : C.muted, size: surv ? 11 : 7, opacity: surv ? 1 : 0.6 },
              hovertemplate: `행 %{x}<br>${scoreLabel} %{y:.4f}<extra></extra>`,
            }
          }),
          ...tuning.trials.filter((x) => x.rechecked && x.mean != null).map((x) => ({
            type: 'scatter' as const, mode: 'markers' as const, name: '현재 설정 (탈락 후 따로 평가)',
            x: [x.n_rows ?? 0], y: [x.mean], marker: { color: C.actual, size: 12, symbol: 'diamond-open', line: { width: 2 } },
            hovertemplate: '현재 설정 — 앞 단계에서 탈락, 비교용으로 마지막 단계 행 수로 따로 평가<br>%{y:.4f}<extra></extra>',
          })),
        ]} layout={{ xaxis: { title: { text: '평가에 쓴 학습 행 수' }, type: 'log', tickvals: stages, ticktext: stages.map(String) },
          yaxis: { title: { text: `교차검증 ${scoreLabel}` } }, legend: { orientation: 'h', y: 1.12 } }} />
      </ChartCard>
    )
  }
  const done = h.filter((x) => x.mean != null)
  let run = -Infinity
  const bestSoFar = h.map((x) => (x.mean != null && x.mean > run ? (run = x.mean) : run)).map((v) => (Number.isFinite(v) ? v : null))
  const pruned = h.filter((x) => x.state === 'pruned' && x.partial != null)
  const firstBest = done.length ? h.find((x) => x.mean === Math.max(...done.map((d) => d.mean as number)))?.order : undefined
  return (
    <ChartCard section="diag" name="하이퍼파라미터_탐색_이력" title={`시험할수록 점수가 좋아졌나 (${method})`}
      badges={[{ label: '최고에 도달', value: firstBest ? `${firstBest}번째` : '—', tone: 'good' }, { label: '시험', value: `${h.length}번` },
        ...(tuning.n_pruned ? [{ label: '조기 중단', value: `${tuning.n_pruned}번`, tone: 'warn' as const }] : [])]}
      help={'점 = 시험 순서대로 각 조합의 교차검증 평균 점수(1번 = 현재 설정), 황동 계단선 = 그때까지의 최고 점수. ' +
        (tuning.method && ['tpe', 'gp', 'cmaes'].includes(tuning.method) ? '베이지안·진화 방식은 앞의 결과를 보고 다음 조합을 고르므로, 뒤로 갈수록 좋은 점이 많아지는 게 정상입니다. ' : '무작위·격자·준난수는 앞의 결과와 상관없이 고르므로 점들이 고르게 흩어집니다. ') +
        '계단선이 마지막까지 오르고 있으면 조합 수를 늘려 볼 만하고, 일찍 평평해졌으면 충분히 탐색한 것입니다.' +
        (pruned.length ? ' × 표시 = 앞쪽 폴드 점수가 낮아 조기 중단한 조합(그때까지의 평균).' : '')}>
      <Plot height={280} data={[
        { type: 'scatter', mode: 'markers', name: '조합', x: done.map((x) => x.order), y: done.map((x) => x.mean),
          marker: { color: done.map((x) => (x.order === 1 ? C.ink : C.model)), size: done.map((x) => (x.order === 1 ? 10 : 7)) },
          hovertemplate: `%{x}번째<br>${scoreLabel} %{y:.4f}<extra></extra>` },
        ...(pruned.length ? [{ type: 'scatter' as const, mode: 'markers' as const, name: '조기 중단', x: pruned.map((x) => x.order), y: pruned.map((x) => x.partial),
          marker: { color: C.muted, symbol: 'x', size: 8 }, hovertemplate: `%{x}번째 (조기 중단)<br>중간 평균 %{y:.4f}<extra></extra>` }] : []),
        { type: 'scatter', mode: 'lines', name: '그때까지 최고', x: h.map((x) => x.order), y: bestSoFar, line: { color: C.actual, width: 2.5, shape: 'hv' },
          hovertemplate: `%{x}번째까지 최고 %{y:.4f}<extra></extra>` },
      ]} layout={{ xaxis: { title: { text: '시험 순서' }, dtick: h.length > 25 ? 5 : 1 }, yaxis: { title: { text: `교차검증 ${scoreLabel}` } }, legend: { orientation: 'h', y: 1.12 } }} />
    </ChartCard>
  )
}

// ---------------------------------------------------------------- 하이퍼파라미터 중요도 (fANOVA): 점수 차이를 어느 값이 설명하나
function TuneImportanceCard({ tuning }: { tuning: Tuning; section: Section }) {
  const imp = Object.entries(tuning.importance ?? {}).sort((a, b) => a[1] - b[1])
  const top = imp[imp.length - 1]
  return (
    <ChartCard section="diag" name="하이퍼파라미터_중요도" title="어느 하이퍼파라미터가 점수를 가장 좌우했나"
      badges={top ? [{ label: '가장 중요', value: `${top[0]} ${(top[1] * 100).toFixed(0)}%`, tone: 'good' }] : []}
      help="이번 탐색에서 시험한 조합들의 점수 차이를 하이퍼파라미터별로 나눠 본 값입니다 (fANOVA, 합계 100%). 높은 값은 바꾸면 점수가 크게 달라지는 하이퍼파라미터라 더 촘촘히 탐색할 가치가 있고, 낮은 값은 기본값으로 둬도 됩니다. 시험한 조합이 적으면 추정이 흔들립니다.">
      <Plot height={Math.max(180, 60 + imp.length * 34)} data={[
        { type: 'bar', orientation: 'h', x: imp.map(([, v]) => v * 100), y: imp.map(([k]) => k), marker: { color: imp.map(([k]) => (k === top?.[0] ? C.actual : C.model)) },
          text: imp.map(([, v]) => `${(v * 100).toFixed(0)}%`), textposition: 'outside', hovertemplate: '%{y}<br>%{x:.1f}%<extra></extra>' },
      ]} layout={{ xaxis: { title: { text: '점수 차이 설명 비율 (%)' }, range: [0, Math.min(100, (top?.[1] ?? 1) * 100 * 1.25)] }, yaxis: { type: 'category' }, margin: { l: 140, r: 24, t: 16, b: 40 } }} />
    </ChartCard>
  )
}

// ---------------------------------------------------------------- 하이퍼파라미터 자동 탐색: 값에 따라 점수가 어떻게 바뀌나
function TuningCard({ tuning }: { tuning: Tuning; section: Section }) {
  const trials = finalTrials(tuning)
  const params = tuningParams(tuning)
  const scoreLabel = TUNE_SCORE_LABEL[tuning.scoring] ?? METRIC_LABEL[tuning.scoring] ?? tuning.scoring
  const best = trials.reduce<typeof trials[number] | null>((b, t) => (b == null || (t.mean ?? -Infinity) > (b.mean ?? -Infinity) ? t : b), null)
  const plot = useMemo(() => {
    if (params.length === 1) {
      const k = params[0]
      const numeric = trials.every((t) => typeof t.params[k] === 'number')
      const sortedT = [...trials].sort((a, b) => (numeric ? (a.params[k] as number) - (b.params[k] as number) : String(a.params[k]).localeCompare(String(b.params[k]))))
      return (
        <Plot height={280} data={[
          { type: 'scatter', mode: numeric ? 'lines+markers' : 'markers', name: scoreLabel, x: sortedT.map((t) => (numeric ? t.params[k] : String(t.params[k]))), y: sortedT.map((t) => t.mean),
            error_y: { type: 'data', array: sortedT.map((t) => t.std ?? 0), color: C.muted }, line: { color: C.model, width: 2 },
            marker: { size: sortedT.map((t) => (t === best ? 13 : 8)), color: sortedT.map((t) => (t === best ? C.actual : t.current ? C.ink : C.model)) },
            hovertemplate: `${k} = %{x}<br>${scoreLabel} %{y:.4f}<extra></extra>` },
        ]} layout={{ xaxis: { title: { text: k }, type: numeric ? '-' : 'category' }, yaxis: { title: { text: `교차검증 ${scoreLabel}` } }, showlegend: false }} />
      )
    }
    // 2개 이상: 평행좌표 (범주형 값은 번호로 바꾸고 눈금에 이름을 단다)
    const dims = params.map((k) => {
      const numeric = trials.every((t) => typeof t.params[k] === 'number')
      if (numeric) return { label: k, values: trials.map((t) => t.params[k] as number) }
      const cats = [...new Set(trials.map((t) => String(t.params[k])))]
      return { label: k, values: trials.map((t) => cats.indexOf(String(t.params[k]))), tickvals: cats.map((_, i) => i), ticktext: cats }
    })
    const scores = trials.map((t) => t.mean as number)
    return (
      <Plot height={320} data={[{
        type: 'parcoords', name: '후보 조합',
        line: { color: scores, colorscale: [[0, '#e3e7f6'], [1, C.model]], showscale: true, colorbar: { title: { text: scoreLabel }, thickness: 10 } },
        dimensions: [...dims, { label: `CV ${scoreLabel}`, values: scores }],
      }]} layout={{ margin: { l: 60, r: 60, t: 40, b: 20 } }} />
    )
  }, [tuning]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <ChartCard section="diag" wide={params.length > 1} name="하이퍼파라미터_탐색" title="하이퍼파라미터 값에 따라 점수가 어떻게 바뀌나"
      badges={[{ label: '후보', value: `${trials.length}개` }, ...(best ? [{ label: '최고', value: fmt(best.mean, 4), tone: 'good' as const }] : [])]}
      help={params.length === 1
        ? '점 = 후보 값마다 학습 데이터 교차검증 평균 점수, 세로 막대 = 표준편차. 황동 점 = 가장 좋은 값, 검정 점 = 지금 설정. 막대끼리 겹치면 그 차이는 우연일 수 있습니다.'
        : '선 하나 = 후보 조합 하나. 진한 파랑 선일수록 점수가 높습니다. 축 위를 끌어 범위를 고르면 그 범위를 지나는 조합만 남습니다(좋은 값이 어디에 몰리는지 확인).'}>
      {plot}
    </ChartCard>
  )
}
