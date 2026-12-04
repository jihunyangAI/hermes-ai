import { useMemo, useState } from 'react'
import type { ReactElement } from 'react'
import type { Experiment } from '../../api'
import { fmt } from '../../api'
import { PALETTE, Plot } from '../../Plot'
import { ChartCard } from './ChartCard'
import type { Section } from './ChartCard'
import { C, mean, sd } from './common'

// ---------------------------------------------------------------- 3단계 모델 진단 카드 (분류 · 회귀)
// 확률 표본(proba_sample)은 테스트 행 최대 2,000개 — 화면에서 임계값·보정·클래스별 ROC를 바로 계산한다

/** 한 클래스 대 나머지 ROC: 점수 내림차순으로 훑으며 (FPR, TPR)을 모으고 사다리꼴로 넓이(AUC) */
export function rocOf(score: number[], pos: boolean[]): { fpr: number[]; tpr: number[]; auc: number } | null {
  const P = pos.filter(Boolean).length, N = pos.length - P
  if (!P || !N) return null
  const ord = score.map((s, i) => [s, i] as const).sort((a, b) => b[0] - a[0])
  const fpr = [0], tpr = [0]
  let tp = 0, fp = 0
  for (let k = 0; k < ord.length; k++) {
    if (pos[ord[k][1]]) tp++; else fp++
    if (k === ord.length - 1 || ord[k + 1][0] !== ord[k][0]) { fpr.push(fp / N); tpr.push(tp / P) } // 같은 점수는 한 번에
  }
  let auc = 0
  for (let i = 1; i < fpr.length; i++) auc += (fpr[i] - fpr[i - 1]) * (tpr[i] + tpr[i - 1]) / 2
  const step = Math.max(1, Math.floor(fpr.length / 200))
  const keep = fpr.map((_, i) => i).filter((i) => i % step === 0 || i === fpr.length - 1)
  return { fpr: keep.map((i) => fpr[i]), tpr: keep.map((i) => tpr[i]), auc }
}

function confusionAt(y: number[], p: number[], thr: number) {
  let tp = 0, fp = 0, fn = 0, tn = 0
  for (let i = 0; i < y.length; i++) {
    const hit = p[i] > thr // 모델의 predict와 같이: 확률이 기준을 넘어야 양성
    if (y[i] === 1) { if (hit) tp++; else fn++ } else { if (hit) fp++; else tn++ }
  }
  const precision = tp + fp ? tp / (tp + fp) : null
  const recall = tp + fn ? tp / (tp + fn) : null
  const f1 = precision != null && recall != null && precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0
  return { tp, fp, fn, tn, precision, recall, f1, accuracy: (tp + tn) / (y.length || 1) }
}

const pct = (v: number | null) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`)
const sampleNote = (n: number, total: number) => (total > n ? `테스트 ${total.toLocaleString()}행 중 ${n.toLocaleString()}행 표본으로 계산했습니다.` : undefined)

export function PrCard({ exp }: { exp: Experiment; section: Section }) {
  const pr = exp.result!.plots.pr_curve!
  const lift = pr.base_rate > 0 ? pr.ap / pr.base_rate : null
  return (
    <ChartCard name="PR_곡선" title="양성을 놓치지 않으면서 얼마나 정확한가 (정밀도-재현율)"
      badges={[
        { label: 'AP', value: fmt(pr.ap, 3), tone: lift != null && lift >= 2 ? 'good' : lift != null && lift >= 1.3 ? 'warn' : 'bad' },
        { label: '양성 비율', value: pct(pr.base_rate) },
      ]}
      help={`기준값을 낮춰 양성을 더 많이 잡을수록(재현율↑, 가로) 그중 진짜 양성의 비율(정밀도, 세로)이 어떻게 떨어지는지 보여 줍니다. 오른쪽 위로 붙을수록 좋고, 점선 = 양성 비율(${pct(pr.base_rate)}) — 무작위로 찍을 때의 정밀도입니다. 양성이 드문 데이터에서는 ROC보다 이 그래프가 성능을 솔직하게 보여 줍니다. AP = 곡선 아래 넓이.`}>
      <Plot height={290} data={[
        { type: 'scatter', mode: 'lines', name: `양성 = ${pr.positive_class}`, x: pr.recall, y: pr.precision, line: { color: C.model, width: 2.5, shape: 'hv' }, fill: 'tozeroy', fillcolor: 'rgba(52,81,209,0.08)',
          hovertemplate: '재현율 %{x:.3f}<br>정밀도 %{y:.3f}<extra></extra>' },
        { type: 'scatter', mode: 'lines', name: '무작위', x: [0, 1], y: [pr.base_rate, pr.base_rate], line: { dash: 'dash', color: C.muted }, hoverinfo: 'skip' },
      ]} layout={{ xaxis: { title: { text: '재현율 (양성 중 찾아낸 비율)' }, range: [0, 1.02] }, yaxis: { title: { text: '정밀도 (양성이라 한 것 중 맞은 비율)' }, range: [0, 1.02] } }} />
    </ChartCard>
  )
}

export function ThresholdCard({ exp }: { exp: Experiment; section: Section }) {
  const r = exp.result!
  const ps = r.plots.proba_sample!
  const y = ps.y, p = ps.p as number[]
  const pos = r.classes?.[1] ?? '양성'
  const curve = useMemo(() => {
    const t = Array.from({ length: 99 }, (_, i) => (i + 1) / 100)
    const m = t.map((v) => confusionAt(y, p, v))
    return { t, precision: m.map((v) => v.precision), recall: m.map((v) => v.recall), f1: m.map((v) => v.f1) }
  }, [y, p])
  const bestT = curve.t[curve.f1.indexOf(Math.max(...curve.f1))]
  const [thr, setThr] = useState(0.5)
  const c = confusionAt(y, p, thr)
  const at = (v: number) => Math.min(0.99, Math.max(0.01, Math.round(v * 100) / 100))
  return (
    <ChartCard wide name="임계값_탐색" title={`'${pos}'라고 볼 기준 확률을 바꾸면 어떻게 되나 (임계값)`}
      badges={[
        { label: '기준', value: thr.toFixed(2) },
        { label: 'F1', value: fmt(c.f1, 3), tone: c.f1 >= 0.7 ? 'good' : c.f1 >= 0.5 ? 'warn' : 'bad' },
        { label: 'F1 최대 기준', value: bestT.toFixed(2), tone: 'plain' },
      ]}
      tools={(
        <>
          <input type="range" min={0.01} max={0.99} step={0.01} value={thr} onChange={(e) => setThr(Number(e.target.value))} aria-label="기준 확률" className="thr-range" />
          <button className="icon-mini" title="F1이 가장 높은 기준으로" onClick={() => setThr(bestT)}>F1 최대</button>
          <button className="icon-mini" title="기본 기준(0.5)으로" onClick={() => setThr(0.5)}>0.5</button>
        </>
      )}
      note={sampleNote(y.length, ps.n_test)}
      help={`모델은 행마다 '${pos}'일 확률을 냅니다. 그 확률이 기준을 넘으면 '${pos}'로 판정합니다. 기준을 낮추면 놓치는 양성이 줄고(재현율↑) 헛짚는 경우가 늘며(정밀도↓), 높이면 그 반대입니다. 양성을 놓치는 비용이 크면(질병·사기) 기준을 낮추고, 헛짚는 비용이 크면 높이세요. 그래프를 클릭해도 기준이 옮겨집니다.`}>
      <div className="viz-split">
        <Plot height={270} onPoint={(pt) => typeof pt.x === 'number' && setThr(at(pt.x))} data={[
          { type: 'scatter', mode: 'lines', name: '정밀도', x: curve.t, y: curve.precision, line: { color: C.model, width: 2 }, connectgaps: false },
          { type: 'scatter', mode: 'lines', name: '재현율', x: curve.t, y: curve.recall, line: { color: C.actual, width: 2 } },
          { type: 'scatter', mode: 'lines', name: 'F1', x: curve.t, y: curve.f1, line: { color: C.good, width: 2, dash: 'dot' } },
        ]} layout={{
          hovermode: 'x unified', legend: { orientation: 'h', y: 1.12 },
          xaxis: { title: { text: '기준 확률' }, range: [0, 1] }, yaxis: { range: [0, 1.02], tickformat: '.0%' },
          shapes: [{ type: 'line', x0: thr, x1: thr, yref: 'paper', y0: 0, y1: 1, line: { color: C.ink, width: 1.5 } }],
        }} />
        <div className="thr-box">
          <table className="tbl thr-cm">
            <thead><tr><th />{['예측 음성', `예측 ${pos}`].map((h) => <th key={h}>{h}</th>)}</tr></thead>
            <tbody>
              <tr><th>실제 음성</th><td className="ok">{c.tn}</td><td className="ng">{c.fp}<small>헛짚음</small></td></tr>
              <tr><th>실제 {pos}</th><td className="ng">{c.fn}<small>놓침</small></td><td className="ok">{c.tp}</td></tr>
            </tbody>
          </table>
          <div className="thr-stats">
            <span>정밀도 <b>{pct(c.precision)}</b></span>
            <span>재현율 <b>{pct(c.recall)}</b></span>
            <span>F1 <b>{fmt(c.f1, 3)}</b></span>
            <span>정확도 <b>{pct(c.accuracy)}</b></span>
          </div>
        </div>
      </div>
    </ChartCard>
  )
}

/** 확률 보정: 확률 구간(10칸)마다 평균 예측확률 vs 실제로 맞은 비율. 다중분류는 '가장 높은 확률'과 정답 여부 */
export function CalibrationCard({ exp }: { exp: Experiment; section: Section }) {
  const r = exp.result!
  const ps = r.plots.proba_sample!
  const multi = Array.isArray(ps.p[0])
  const { conf, hit } = useMemo(() => {
    if (!multi) return { conf: ps.p as number[], hit: ps.y.map((v) => v === 1) }
    const rows = ps.p as number[][]
    const arg = rows.map((row) => row.indexOf(Math.max(...row)))
    return { conf: rows.map((row) => Math.max(...row)), hit: arg.map((a, i) => a === ps.y[i]) }
  }, [ps, multi])
  const bins = Array.from({ length: 10 }, () => ({ n: 0, p: 0, h: 0 }))
  conf.forEach((v, i) => { const b = bins[Math.min(9, Math.floor(v * 10))]; b.n++; b.p += v; b.h += hit[i] ? 1 : 0 })
  const used = bins.filter((b) => b.n > 0)
  const brier = conf.reduce((a, v, i) => a + (v - (hit[i] ? 1 : 0)) ** 2, 0) / (conf.length || 1)
  const ece = used.reduce((a, b) => a + (b.n / conf.length) * Math.abs(b.h / b.n - b.p / b.n), 0)
  const what = multi ? '가장 높은 클래스 확률' : `'${r.classes?.[1] ?? '양성'}' 확률`
  return (
    <ChartCard name="확률_보정" title="모델이 말하는 확률을 믿어도 되나 (보정 곡선)"
      badges={[
        { label: '보정 오차(ECE)', value: fmt(ece, 3), tone: ece < 0.05 ? 'good' : ece < 0.1 ? 'warn' : 'bad' },
        { label: 'Brier', value: fmt(brier, 3) },
      ]}
      note={sampleNote(conf.length, ps.n_test)}
      help={`위: 예측한 ${what}을 10칸으로 나눠, 칸마다 평균 예측확률(가로)과 실제로 맞은 비율(세로)을 찍었습니다(점 크기 = 행 수). 점선 대각선 위에 있으면 '70%'라고 말할 때 실제로 70% 맞는, 믿을 만한 확률입니다. 대각선 아래면 자신감 과잉, 위면 과소입니다. 아래: 예측확률의 분포. ECE = 칸별 차이의 가중 평균(0에 가까울수록 좋음).`}>
      <Plot height={330} data={[
        { type: 'scatter', mode: 'lines', name: '완벽한 보정', x: [0, 1], y: [0, 1], line: { dash: 'dash', color: C.muted }, hoverinfo: 'skip' },
        { type: 'scatter', mode: 'lines+markers', name: '모델', x: used.map((b) => b.p / b.n), y: used.map((b) => b.h / b.n), customdata: used.map((b) => b.n),
          line: { color: C.model, width: 2 }, marker: { color: C.model, size: used.map((b) => 6 + 14 * Math.sqrt(b.n / conf.length)) },
          hovertemplate: '예측 %{x:.2f} → 실제 %{y:.2f}<br>%{customdata}행<extra></extra>' },
        { type: 'histogram', name: multi ? '맞힌 행' : '실제 양성', x: conf.filter((_, i) => hit[i]), xbins: { start: 0, end: 1.0001, size: 0.05 }, marker: { color: C.model }, opacity: 0.75, xaxis: 'x2', yaxis: 'y2' },
        { type: 'histogram', name: multi ? '틀린 행' : '실제 음성', x: conf.filter((_, i) => !hit[i]), xbins: { start: 0, end: 1.0001, size: 0.05 }, marker: { color: C.actual }, opacity: 0.75, xaxis: 'x2', yaxis: 'y2' },
      ]} layout={{
        barmode: 'overlay', legend: { orientation: 'h', y: 1.04, yanchor: 'bottom', font: { size: 10 } }, margin: { l: 56, r: 16, t: 48, b: 44 },
        xaxis: { range: [0, 1], anchor: 'y' },
        xaxis2: { matches: 'x', anchor: 'y2', title: { text: `예측한 ${what}` } },
        yaxis: { domain: [0.36, 1], range: [0, 1.02], title: { text: '실제로 맞은 비율' } },
        yaxis2: { domain: [0, 0.26], title: { text: '행 수' } },
      }} />
    </ChartCard>
  )
}

/** 다중분류: 클래스별 정밀도·재현율·F1 (혼동행렬에서) */
export function PerClassCard({ exp }: { exp: Experiment; section: Section }) {
  const cm = exp.result!.plots.confusion_matrix!
  const L = cm.labels
  const rows = L.map((_, i) => {
    const tp = cm.matrix[i][i]
    const actual = cm.matrix[i].reduce((a, b) => a + b, 0)
    const predicted = cm.matrix.reduce((a, row) => a + row[i], 0)
    const precision = predicted ? tp / predicted : 0, recall = actual ? tp / actual : 0
    return { precision, recall, f1: precision + recall ? (2 * precision * recall) / (precision + recall) : 0, n: actual }
  })
  const worst = rows.reduce((w, r, i) => (r.f1 < rows[w].f1 ? i : w), 0)
  const bar = (key: 'precision' | 'recall' | 'f1', name: string, color: string) => ({
    type: 'bar', name, x: L, y: rows.map((r) => r[key]), marker: { color }, customdata: rows.map((r) => r.n),
    hovertemplate: `%{x} · ${name} %{y:.1%}<br>실제 %{customdata}행<extra></extra>`,
  })
  return (
    <ChartCard ask={false} name="클래스별_성능" title="어느 클래스를 특히 못 맞히나 (클래스별 정밀도·재현율)"
      badges={[{ label: '가장 약한 클래스', value: `${L[worst]} · F1 ${fmt(rows[worst].f1, 2)}`, tone: rows[worst].f1 >= 0.8 ? 'good' : rows[worst].f1 >= 0.6 ? 'warn' : 'bad' }]}
      help="클래스마다 정밀도(그 클래스라고 한 것 중 맞은 비율), 재현율(실제 그 클래스 중 찾아낸 비율), F1(둘의 조화평균)입니다. 전체 정확도가 높아도 행이 적은 클래스는 자주 놓칠 수 있습니다 — 그런 클래스는 데이터를 더 모으거나 클래스 가중치를 주는 방법을 고려하세요.">
      <Plot height={290} data={[bar('precision', '정밀도', C.model), bar('recall', '재현율', C.actual), bar('f1', 'F1', C.good)]}
        layout={{ barmode: 'group', xaxis: { type: 'category' }, yaxis: { range: [0, 1.05], tickformat: '.0%' }, legend: { orientation: 'h', y: 1.12 } }} />
    </ChartCard>
  )
}

/** 다중분류: 클래스마다 '이 클래스 대 나머지' ROC */
export function MultiRocCard({ exp }: { exp: Experiment; section: Section }) {
  const r = exp.result!
  const ps = r.plots.proba_sample!
  const rows = ps.p as number[][]
  const L = r.classes ?? []
  const curves = useMemo(() => L.map((_, k) => rocOf(rows.map((row) => row[k]), ps.y.map((v) => v === k))), [rows, ps.y, L])
  const aucs = curves.filter(Boolean).map((c) => c!.auc)
  const macro = aucs.length ? mean(aucs) : null
  return (
    <ChartCard name="클래스별_ROC" title="클래스마다 다른 클래스와 얼마나 잘 가르나 (일대다 ROC)"
      badges={macro != null ? [{ label: '평균 AUC', value: fmt(macro, 3), tone: macro >= 0.9 ? 'good' : macro >= 0.75 ? 'warn' : 'bad' }] : undefined}
      note={sampleNote(ps.y.length, ps.n_test)}
      help="클래스마다 '이 클래스냐 아니냐'의 이진 문제로 보고 ROC 곡선을 그렸습니다. 곡선이 왼쪽 위로 붙을수록 그 클래스를 잘 가려냅니다. 범례의 AUC가 낮은 클래스가 모델이 헷갈리는 클래스입니다.">
      <Plot height={300} data={[
        ...curves.flatMap((c, k) => (c ? [{ type: 'scatter', mode: 'lines', name: `${L[k]} (AUC ${fmt(c.auc, 3)})`, x: c.fpr, y: c.tpr, line: { color: PALETTE[k % PALETTE.length], width: 2 },
          hovertemplate: `${L[k]}<br>거짓 양성 %{x:.2f} · 참 양성 %{y:.2f}<extra></extra>` }] : [])),
        { type: 'scatter', mode: 'lines', name: '무작위', x: [0, 1], y: [0, 1], line: { dash: 'dash', color: C.muted }, hoverinfo: 'skip', showlegend: false },
      ]} layout={{ xaxis: { title: { text: '거짓 양성 비율' }, range: [0, 1] }, yaxis: { title: { text: '참 양성 비율' }, range: [0, 1.02] }, legend: { orientation: 'v', x: 1, xanchor: 'right', y: 0, yanchor: 'bottom', bgcolor: 'rgba(255,255,255,0.8)' } }} />
    </ChartCard>
  )
}

/** 회귀: 잔차 vs 고른 변수 — 구간 평균선이 0에서 벗어나면 모델이 그 변수의 관계를 덜 배운 것 */
export function ResidualByFeatureCard({ exp }: { exp: Experiment; section: Section }) {
  const pl = exp.result!.plots
  const feats = pl.residual_by_feature!
  const res = pl.residuals!.residual
  const [f, setF] = useState(feats[0].feature)
  const cur = feats.find((v) => v.feature === f) ?? feats[0]
  const pts = cur.x.map((x, i) => [x, res[i]] as const).filter((p): p is readonly [number, number] => p[0] != null)
  // 구간 평균: 값 종류가 10개 이하면 값마다, 아니면 행 수가 비슷한 10구간 (같은 값은 한 구간에 — 경계를 값이 바뀌는 곳으로 민다)
  const sorted = [...pts].sort((a, b) => a[0] - b[0])
  const bins: (readonly [number, number])[][] = []
  if (new Set(sorted.map((p) => p[0])).size <= 10) {
    for (const pt of sorted) { const last = bins[bins.length - 1]; if (last && last[0][0] === pt[0]) last.push(pt); else bins.push([pt]) }
  } else {
    let start = 0
    for (let b = 1; b <= 10 && start < sorted.length; b++) {
      let end = b === 10 ? sorted.length : Math.max(start + 1, Math.floor((b * sorted.length) / 10))
      while (end < sorted.length && sorted[end][0] === sorted[end - 1][0]) end++
      bins.push(sorted.slice(start, end)); start = end
    }
  }
  const bx = bins.map((b) => mean(b.map((p) => p[0]))), by = bins.map((b) => mean(b.map((p) => p[1])))
  const s = sd(res) || 1
  const drift = by.length ? Math.max(...by.map((v) => Math.abs(v))) / s : 0
  return (
    <ChartCard name={`잔차_vs_${cur.feature}`} title={`${cur.feature} 값에 따라 오차가 치우치나 (잔차 vs 변수)`}
      badges={[{ label: '구간 평균 최대 치우침', value: `${fmt(drift, 2)}σ`, tone: drift < 0.25 ? 'good' : drift < 0.5 ? 'warn' : 'bad' }]}
      tools={<select value={cur.feature} onChange={(e) => setF(e.target.value)} aria-label="변수">{feats.map((v) => <option key={v.feature}>{v.feature}</option>)}</select>}
      help="점 = 테스트 행의 잔차(실제 − 예측), 빨간 선 = 변수 값 구간(행 수가 같은 10칸)마다의 잔차 평균. 빨간 선이 0 근처에서 평평하면 이 변수의 효과를 모델이 잘 담은 것이고, 휘거나 한쪽으로 치우치면 놓친 비선형 관계가 남은 것입니다(변환·상호작용 추가나 더 유연한 모델 고려). 치우침은 잔차 표준편차(σ) 단위입니다. 변수 목록은 중요도 높은 수치형 변수 순입니다.">
      <Plot height={290} data={[
        { type: 'scattergl', mode: 'markers', name: '잔차', x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), marker: { size: 4, color: C.model, opacity: 0.35 }, hovertemplate: `${cur.feature} %{x:.4g}<br>잔차 %{y:.3g}<extra></extra>` },
        { type: 'scattergl', mode: 'lines+markers', name: '구간 평균', x: bx, y: by, line: { color: C.bad, width: 2.5 }, marker: { size: 6 }, hovertemplate: '구간 평균 %{y:.3g}<extra></extra>' },
      ]} layout={{ showlegend: false, xaxis: { title: { text: cur.feature } }, yaxis: { title: { text: '잔차 (실제 − 예측)' }, zeroline: true, zerolinecolor: C.ink, zerolinewidth: 1 } }} />
    </ChartCard>
  )
}

/** ModelViz가 부르는 3단계 진단 카드 모음 */
export function diagnosticCards(exp: Experiment): ReactElement[] {
  const pl = exp.result?.plots ?? {}
  const out: ReactElement[] = []
  const multi = Array.isArray(pl.proba_sample?.p[0])
  if (pl.confusion_matrix && pl.confusion_matrix.labels.length > 2) out.push(<PerClassCard key="perclass" section="summary" exp={exp} />)
  if (pl.pr_curve) out.push(<PrCard key="pr" section="diag" exp={exp} />)
  if (pl.proba_sample && !multi && pl.proba_sample.y.length) out.push(<ThresholdCard key="thr" section="diag" exp={exp} />)
  if (pl.proba_sample && multi && pl.proba_sample.y.length) out.push(<MultiRocCard key="mroc" section="diag" exp={exp} />)
  if (pl.proba_sample?.y.length) out.push(<CalibrationCard key="calib" section="diag" exp={exp} />)
  if (pl.residual_by_feature?.length && pl.residuals) out.push(<ResidualByFeatureCard key="resfeat" section="diag" exp={exp} />)
  return out
}
