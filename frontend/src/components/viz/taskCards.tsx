import { useState, useSyncExternalStore } from 'react'
import type { ReactElement } from 'react'
import type { Experiment } from '../../api'
import { METRIC_LABEL, fmt } from '../../api'
import { PALETTE, Plot } from '../../Plot'
import { ChartCard } from './ChartCard'
import type { Badge } from './ChartCard'
import { C, DIVERGING, hoverGroup } from './common'

// 과제별 그래프 카드 (시계열 · 생존 · 특성 선택 · 군집/이상치 · 차원축소)

// ---------------------------------------------------------------- 시계열 예측
export function forecastCards(exp: Experiment): ReactElement[] {
  const r = exp.result!
  const f = r.forecast!
  const nt = f.n_train
  const xTest = f.x.slice(nt)
  const band = (x: (string | number)[], lo: number[], hi: number[], color: string, name: string) => ({
    type: 'scatter', mode: 'lines', x: [...x, ...[...x].reverse()], y: [...hi, ...[...lo].reverse()], fill: 'toself',
    fillcolor: color, line: { width: 0 }, hoverinfo: 'skip', name, showlegend: true,
  })
  const acfLags = f.resid_acf.map((_, i) => i + 1)
  const nOut = f.resid_acf.filter((v) => Math.abs(v) > f.acf_bound).length
  const badges: Badge[] = []
  if (r.metrics.rmse != null) badges.push({ label: '검증 RMSE', value: fmt(r.metrics.rmse, 3) })
  if (r.metrics.wape != null) badges.push({ label: 'WAPE', value: `${fmt(r.metrics.wape * 100, 1)}%`, tone: r.metrics.wape < 0.1 ? 'good' : r.metrics.wape < 0.25 ? 'warn' : 'bad' })
  if (r.metrics.skill != null) badges.push({ label: '단순 예측 대비', value: `${r.metrics.skill >= 0 ? '+' : ''}${fmt(r.metrics.skill * 100, 0)}%`, tone: r.metrics.skill > 0 ? 'good' : 'bad' })
  return [
    <ChartCard key="fc" wide section="summary" name="시계열_예측" title="앞으로 어떻게 될까 (검증 · 미래 예측)" badges={badges}
      note={<>앞부분 {nt}시점으로 학습해 마지막 {f.y.length - nt}시점을 예측해 실제와 비교했고, 전체 데이터로 다시 학습해 미래 {f.future.length}시점을 예측했습니다{f.log ? ' (로그 변환 후 맞추고 원래 단위로 되돌림 → 구간이 위로 비대칭)' : ''}.
        {f.exog?.features.length ? ` 영향 변수 ${f.exog.features.length}개: 검증 구간은 실제 값, 미래는 ${f.exog.assumption}으로 가정했습니다.` : ''}
        {f.interval === 'empirical' ? ' 띠는 과거 예측 오차로 정한 경험적 95% 폭입니다.' : ''}</>}
      help={`회색 = 학습 구간, 검정 = 검증 구간 실제값, 파란 점선 = 검증 구간 예측, 파란 실선 = 미래 예측. 띠 = 95% 예측 구간${f.interval === 'empirical' ? '(과거 예측 오차로 정한 일정한 폭)' : '(멀리 갈수록 넓어짐)'}. 아래 범위 막대를 끌면 원하는 기간만 확대됩니다.`}>
      <Plot height={360} data={[
        { type: 'scatter', mode: 'lines', x: f.x.slice(0, nt + 1), y: f.y.slice(0, nt + 1), name: '학습 구간', line: { color: C.train, width: 1.6 } },
        { type: 'scatter', mode: 'lines', x: xTest, y: f.y.slice(nt), name: '검증 구간 실제', line: { color: C.ink, width: 1.8 } },
        band(xTest, f.test_lo, f.test_hi, C.actualSoft, '검증 예측 구간'),
        { type: 'scatter', mode: 'lines', x: xTest, y: f.test_pred, name: '검증 구간 예측', line: { color: C.model, width: 2.2, dash: 'dot' } },
        band(f.x_future, f.future_lo, f.future_hi, C.modelSoft, '미래 예측 구간'),
        { type: 'scatter', mode: 'lines', x: f.x_future, y: f.future, name: '미래 예측', line: { color: C.model, width: 2.4 } },
      ]} layout={{
        legend: { orientation: 'h', y: 1.12 }, yaxis: { title: { text: exp.target } }, hovermode: 'x unified',
        xaxis: { title: { text: exp.group_col ?? '시점' }, rangeslider: { visible: true, thickness: 0.08 } },
      }} />
    </ChartCard>,
    <ChartCard key="acf" section="diag" name="잔차_ACF" title="예측 오차에 반복 패턴이 남았나 (잔차 ACF)"
      badges={[{ label: '경계 밖 시차', value: `${nOut}/${acfLags.length}`, tone: nOut <= Math.max(1, acfLags.length * 0.05) ? 'good' : 'warn' }]}
      help={`막대 = 잔차가 몇 시점 전의 자기 자신과 얼마나 닮았는지. 점선(±${fmt(f.acf_bound, 3)}) 밖의 빨간 막대가 많으면 모델이 놓친 패턴이 남은 것입니다${f.period > 1 ? ` (시차 ${f.period}의 배수에서 튀면 계절 패턴)` : ''}. 대부분 점선 안이면 잘 맞춘 것입니다.`}>
      <Plot height={280} data={[
        { type: 'bar', name: '자기상관', x: acfLags, y: f.resid_acf, marker: { color: f.resid_acf.map((v) => (Math.abs(v) > f.acf_bound ? C.bad : C.model)) }, hovertemplate: '시차 %{x}: %{y:.3f}<extra></extra>' },
        { type: 'scatter', mode: 'lines', name: '경계', x: [0.5, acfLags.length + 0.5], y: [f.acf_bound, f.acf_bound], line: { dash: 'dash', color: C.muted }, hoverinfo: 'skip' },
        { type: 'scatter', mode: 'lines', name: '경계', x: [0.5, acfLags.length + 0.5], y: [-f.acf_bound, -f.acf_bound], line: { dash: 'dash', color: C.muted }, hoverinfo: 'skip' },
      ]} layout={{ showlegend: false, xaxis: { title: { text: '시차' } }, yaxis: { title: { text: '자기상관' } } }} />
    </ChartCard>,
    ...(f.resid_pacf?.length ? [
      <ChartCard key="pacf" section="diag" name="잔차_PACF" title="몇 시점 전까지가 직접 영향을 주나 (잔차 PACF)"
        help={`편자기상관 = 중간 시차의 영향을 빼고 본 시차별 상관입니다. ACF는 천천히 줄어드는데 PACF가 시차 p 뒤에 뚝 끊기면 AR(p) 성분이 남은 것이니 ARIMA의 p를 늘려 보세요. 점선 = ±${fmt(f.acf_bound, 3)}.`}>
        <Plot height={280} data={[
          { type: 'bar', name: '편자기상관', x: f.resid_pacf.map((_, i) => i + 1), y: f.resid_pacf, marker: { color: f.resid_pacf.map((v) => (Math.abs(v) > f.acf_bound ? C.bad : C.model)) }, hovertemplate: '시차 %{x}: %{y:.3f}<extra></extra>' },
        ]} layout={{
          showlegend: false, xaxis: { title: { text: '시차' } }, yaxis: { title: { text: '편자기상관' } },
          shapes: [f.acf_bound, -f.acf_bound].map((b) => ({ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: b, y1: b, line: { dash: 'dash', color: C.muted, width: 1 } })),
        }} />
      </ChartCard>,
    ] : []),
    ...(f.decomp ? [<DecompCard key="decomp" section="diag" exp={exp} />] : []),
  ]
}

/** STL 분해: 관측 = 추세 + 계절 + 나머지 (네 줄을 같은 시간 축에) */
function DecompCard({ exp }: { exp: Experiment; section: string }) {
  const f = exp.result!.forecast!
  const d = f.decomp!
  const obs = d.trend.map((t, i) => t + d.seasonal[i] + d.resid[i])
  const st = d.strength_seasonal
  const rows = [
    { name: d.log ? '관측 (로그)' : '관측', y: obs, color: C.ink },
    { name: '추세', y: d.trend, color: C.model },
    { name: '계절', y: d.seasonal, color: C.actual },
    { name: '나머지', y: d.resid, color: C.muted },
  ]
  const gap = 0.04, h = (1 - gap * 3) / 4
  return (
    <ChartCard wide name="시계열_분해" title="추세와 계절 패턴은 어떻게 생겼나 (STL 분해)"
      badges={[{ label: '계절성 강도', value: fmt(st, 2), tone: st >= 0.6 ? 'good' : st >= 0.3 ? 'warn' : 'plain' }]}
      help={`시계열을 천천히 변하는 추세, 주기 ${f.period}마다 반복되는 계절, 그 밖의 나머지로 나눴습니다(STL, 이상값에 강한 방식). 계절성 강도 = 1 − 나머지 분산 ÷ (계절 + 나머지) 분산 — 0.6 이상이면 계절 패턴이 뚜렷하므로 계절 모형을 쓰는 것이 맞습니다. 나머지에 큰 튀는 점이 있으면 특이한 사건이 있었던 시점입니다.${d.log ? ' 모형과 같은 로그 단위입니다.' : ''}`}>
      <Plot height={420} data={rows.map((r, i) => ({
        type: 'scatter', mode: 'lines', name: r.name, x: f.x, y: r.y, line: { color: r.color, width: i === 3 ? 1 : 1.6 },
        xaxis: 'x', yaxis: i ? `y${i + 1}` : 'y', hovertemplate: `${r.name} %{y:.4g}<extra>%{x}</extra>`,
      }))} layout={{
        showlegend: false, margin: { l: 64, r: 16, t: 10, b: 36 },
        xaxis: { anchor: 'y4' },
        ...Object.fromEntries(rows.map((r, i) => [i ? `yaxis${i + 1}` : 'yaxis', { anchor: 'x', domain: [1 - (i + 1) * h - i * gap, 1 - i * gap - i * h], title: { text: r.name, font: { size: 11 } } }])),
      }} />
    </ChartCard>
  )
}

// ---------------------------------------------------------------- 생존분석
/** 카플란-마이어 곡선 (생존 확률 ↔ 누적위험) + 위험 집합 수 표 */
function KmCard({ exp }: { exp: Experiment; section: string }) {
  const r = exp.result!
  const sv = r.survival!
  const cox = !!r.coefficients?.length
  // 카플란-마이어 곡선: 시점 0에서 1로 시작하는 계단, 신뢰구간은 같은 계단 모양의 띠
  const [mode, setMode] = useState<'surv' | 'haz'>('surv')
  const tf = (v: number | null) => (v == null ? null : mode === 'surv' ? v : v > 0 ? -Math.log(v) : null) // 누적위험 H(t) = −ln S(t)
  const traces = sv.groups.flatMap((g, i) => {
    const color = cox ? ({ '위험 낮음': C.good, '위험 중간': C.actual, '위험 높음': C.bad } as Record<string, string>)[g.name] ?? C.model : PALETTE[i % PALETTE.length]
    // 마지막 사건 뒤의 중도절단 구간도 관찰 끝(t_max)까지 평평하게 그림
    const tail = g.t_max != null && g.t_max > (g.times[g.times.length - 1] ?? 0)
    const last = <T,>(a: T[], first: T) => (a.length ? a[a.length - 1] : first)
    const x = [0, ...g.times, ...(tail ? [g.t_max!] : [])]
    const lo0 = [1, ...g.lower, ...(tail ? [last(g.lower, 1 as number | null)] : [])], hi0 = [1, ...g.upper, ...(tail ? [last(g.upper, 1 as number | null)] : [])]
    // 누적위험에서는 위·아래가 뒤집힌다 (생존 하한 → 위험 상한)
    const lo = (mode === 'surv' ? lo0 : hi0).map(tf), hi = (mode === 'surv' ? hi0 : lo0).map(tf)
    const sy = [1, ...g.surv, ...(tail ? [last(g.surv, 1)] : [])].map(tf)
    const name = sv.groups.length > 1 ? g.name : '전체'
    return [
      { type: 'scatter', mode: 'lines', x, y: hi, name: `${name} 상한`, line: { width: 0, shape: 'hv', color }, hoverinfo: 'skip', showlegend: false, legendgroup: name, connectgaps: false },
      { type: 'scatter', mode: 'lines', x, y: lo, name: `${name} 하한`, line: { width: 0, shape: 'hv', color }, fill: 'tonexty', fillcolor: color + '22', hoverinfo: 'skip', showlegend: false, legendgroup: name, connectgaps: false },
      { type: 'scatter', mode: 'lines', x, y: sy, name: `${name} (${g.n}명·사건 ${g.events})`, legendgroup: name, line: { shape: 'hv', width: 2.2, color },
        hovertemplate: `${name}<br>${sv.time_label} %{x}<br>${mode === 'surv' ? '생존 확률' : '누적위험'} %{y:.3f}<extra></extra>` },
    ]
  })
  const lr = sv.logrank
  const cl = `${Math.round(Number(exp.hyperparams?.conf_level ?? 0.95) * 100)}%`
  const badges: Badge[] = []
  if (lr) badges.push({ label: '로그순위 p', value: fmt(lr.p_value), tone: lr.p_value < 0.05 ? 'good' : 'plain' })
  if (r.metrics.concordance != null) badges.push({ label: 'C-index', value: fmt(r.metrics.concordance, 3), tone: r.metrics.concordance >= 0.7 ? 'good' : 'warn' })
  const risk = sv.groups.filter((g) => g.at_risk)
  return (
    <ChartCard wide name="생존곡선" badges={badges}
      tools={(
        <div className="mini-seg" role="group" aria-label="세로축">
          <button className={mode === 'surv' ? 'on' : ''} onClick={() => setMode('surv')}>생존 확률</button>
          <button className={mode === 'haz' ? 'on' : ''} onClick={() => setMode('haz')}>누적위험</button>
        </div>
      )}
      title={cox ? '위험 점수가 높을수록 사건이 빨리 오나 (생존곡선)' : `시간이 지나며 사건 없이 남는 비율${sv.group_label ? ` · ${sv.group_label}별` : ''} (카플란-마이어)`}
      note={sv.groups.map((g) => `${sv.groups.length > 1 ? g.name : '전체'} 중앙값 ${g.median == null ? '도달 안 함' : fmt(g.median)}`).join(' · ')}
      help={<>{cox ? 'Cox 모형의 위험 점수로 행을 1/3씩 나눠 그린 곡선입니다. 세 곡선이 잘 벌어질수록 모형이 위험을 잘 구분합니다. ' : '계단이 내려갈 때마다 사건이 일어난 것입니다. '}
        띠 = {cl} 신뢰구간, 점선 = 생존 확률 0.5 (곡선이 점선을 지나는 시점이 중앙 생존시간). 로그순위 p &lt; 0.05면 곡선 사이의 차이가 우연이 아니라고 봅니다.
        누적위험(−ln 생존 확률)으로 바꾸면 기울기가 그 시점의 위험 속도입니다 — 그룹 곡선이 비례해서 벌어지면 비례위험 가정이 맞는 것입니다.
        아래 표(위험 집합 수) = 그 시점까지 사건도 중도절단도 없이 남아 관찰 중인 수 — 수가 작아진 뒤쪽 곡선은 크게 믿지 마세요.</>}>
      <Plot height={340} data={traces} layout={{
        legend: { orientation: 'h', y: 1.1 }, xaxis: { title: { text: sv.time_label }, rangemode: 'tozero' },
        yaxis: mode === 'surv' ? { title: { text: '생존 확률 (사건이 아직 없을 확률)' }, range: [0, 1.02] } : { title: { text: '누적위험 H(t) = −ln S(t)' }, rangemode: 'tozero' },
        shapes: mode === 'surv' ? [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0.5, y1: 0.5, line: { dash: 'dot', color: C.muted, width: 1 } }] : [],
      }} />
      {risk.length > 0 && (
        <table className="tbl at-risk">
          <thead><tr><th>위험 집합 수 · {sv.time_label}</th>{risk[0].at_risk!.t.map((t) => <th key={t}>{fmt(t, 3)}</th>)}</tr></thead>
          <tbody>{risk.map((g) => <tr key={g.name}><td>{sv.groups.length > 1 ? g.name : '전체'}</td>{g.at_risk!.n.map((v, j) => <td key={j}>{v}</td>)}</tr>)}</tbody>
        </table>
      )}
    </ChartCard>
  )
}

export function survivalCards(exp: Experiment): ReactElement[] {
  const r = exp.result!
  const cl = `${Math.round(Number(exp.hyperparams?.conf_level ?? 0.95) * 100)}%`
  const cards: ReactElement[] = [<KmCard key="km" section="summary" exp={exp} />]
  const cs = (r.coefficients ?? []).filter((c) => c.hazard_ratio != null).slice(0, 25).reverse()
  if (cs.length) {
    cards.push(
      <ChartCard key="hr" section="explain" name="위험비" title={`무엇이 사건 위험을 높이고 낮추나 (위험비 · ${cl} 신뢰구간)`}
        note="파란 점 = p < 0.05. 수치형은 1단위, 범주형은 기준 범주 대비입니다."
        help="빨간 점선(1)보다 오른쪽 = 사건 위험을 높임, 왼쪽 = 낮춤. 위험비 2 = 위험이 두 배. 막대가 1을 지나면 효과가 없을 수도 있습니다. 가로축은 로그 눈금입니다.">
        <Plot height={Math.max(200, 60 + cs.length * 26)} data={[{
          type: 'scatter', mode: 'markers', name: '위험비', y: cs.map((c) => c.term), x: cs.map((c) => c.hazard_ratio),
          error_x: { type: 'data', symmetric: false, array: cs.map((c) => c.hr_high! - c.hazard_ratio!), arrayminus: cs.map((c) => c.hazard_ratio! - c.hr_low!), color: C.muted },
          marker: { size: 9, color: cs.map((c) => (c.p_value != null && c.p_value < 0.05 ? C.model : '#c3c8d5')) },
          hovertemplate: '%{y}<br>위험비 %{x:.3f}<extra></extra>',
        }]} layout={{
          margin: { l: 130, r: 16, t: 10, b: 40 }, xaxis: { type: 'log', title: { text: '위험비 (로그 축)' } }, showlegend: false,
          shapes: [{ type: 'line', yref: 'paper', y0: 0, y1: 1, x0: 1, x1: 1, line: { color: C.bad, dash: 'dash', width: 1 } }],
        }} />
      </ChartCard>,
    )
  }
  return cards
}

/** 군집(이상치) 특징 히트맵 — 지도에서 마우스를 올린 묶음의 열을 테두리로 강조 */
function ProfileCard({ exp }: { exp: Experiment; section: string }) {
  const r = exp.result!
  const prof = r.profile!
  const anomaly = r.task === 'anomaly'
  const hovered = useSyncExternalStore(hoverGroup.sub, hoverGroup.get)
  const feats = prof.numeric.slice(0, 14)
  const glabels = prof.groups.map((g) => (anomaly ? g : g === '-1' ? '잡음' : `군집 ${g}`))
  // 공유 상태는 '실험 번호:묶음' — 다른 실험의 지도에서 남은 값은 무시
  const pre = `${exp.id}:`
  const hi = hovered?.startsWith(pre) ? prof.groups.indexOf(hovered.slice(pre.length)) : -1
  return (
    <ChartCard ask={false} name={anomaly ? '이상치_특징' : '군집_특징'}
      title={anomaly ? '이상치는 정상과 무엇이 다른가' : '군집마다 어떤 특징이 있나'}
      badges={hi >= 0 ? [{ label: '지도에서 가리킨 묶음', value: glabels[hi] }] : undefined}
      help="칸 = 그 묶음의 평균이 전체 평균보다 표준편차 몇 개만큼 높은지(파랑) 낮은지(빨강). |z| 1 이상이면 뚜렷한 특징입니다. 지도의 점 위에 마우스를 올리면 그 묶음의 열에 테두리가 생깁니다.">
      <Plot height={Math.max(220, 70 + feats.length * 22)} data={[{
        type: 'heatmap', name: 'z', x: glabels, y: feats.map((f) => f.feature), z: feats.map((f) => f.z),
        zmid: 0, colorscale: DIVERGING,
        text: feats.map((f) => f.z.map((v) => fmt(v, 1))), texttemplate: glabels.length <= 8 ? '%{text}' : '',
        hovertemplate: '%{y} · %{x}<br>z = %{z:.2f}<extra></extra>',
      }]} layout={{
        margin: { l: 10, r: 10, t: 10, b: 40 }, yaxis: { autorange: 'reversed', automargin: true }, xaxis: { type: 'category' },
        shapes: hi >= 0 ? [{ type: 'rect', xref: 'x', yref: 'paper', x0: hi - 0.5, x1: hi + 0.5, y0: 0, y1: 1, line: { color: C.ink, width: 2.5 } }] : [],
      }} />
    </ChartCard>
  )
}

/** 실루엣 그림: 표본 행마다 실루엣 값을 군집별로 내림차순 정렬해 가로 막대로 쌓는다 */
function SilhouetteCard({ exp }: { exp: Experiment; section: string }) {
  const sil = exp.result!.plots.silhouette!
  let pos = 0
  const traces: Record<string, unknown>[] = []
  const ticks: { y: number; text: string }[] = []
  sil.groups.forEach((g, i) => {
    const ys = g.values.map((_, j) => pos + j)
    ticks.push({ y: pos + g.values.length / 2, text: g.cluster < 0 ? '잡음' : `군집 ${g.cluster}` })
    traces.push({
      type: 'bar', orientation: 'h', name: `군집 ${g.cluster} (평균 ${fmt(g.mean, 2)})`, y: ys, x: g.values, width: 1,
      marker: { color: g.values.map((v) => (v < 0 ? C.bad : PALETTE[i % PALETTE.length])), line: { width: 0 } },
      customdata: g.values.map(() => g.n), hovertemplate: `군집 ${g.cluster} · 실루엣 %{x:.3f}<extra>표본 %{customdata}행</extra>`,
    })
    pos += g.values.length + Math.max(4, Math.round(g.values.length * 0.04))
  })
  const neg = sil.groups.reduce((a, g) => a + g.values.filter((v) => v < 0).length / g.values.length * g.n, 0) / (sil.n || 1)
  const weak = sil.groups.reduce((w, g) => (g.mean < w.mean ? g : w), sil.groups[0])
  return (
    <ChartCard name="실루엣_그림" title="각 행이 자기 군집에 잘 들어맞나 (실루엣 그림)"
      badges={[
        { label: '평균 실루엣', value: fmt(sil.mean, 3), tone: sil.mean >= 0.5 ? 'good' : sil.mean >= 0.25 ? 'warn' : 'bad' },
        { label: '음수 비율', value: `${(neg * 100).toFixed(0)}%`, tone: neg < 0.05 ? 'good' : neg < 0.15 ? 'warn' : 'bad' },
      ]}
      note={`가장 느슨한 군집: 군집 ${weak.cluster} (평균 ${fmt(weak.mean, 2)}). 군집당 최대 300개 행으로 줄여 그렸습니다.`}
      help="막대 하나 = 행 하나의 실루엣 값(−1 ~ 1): 자기 군집과는 가깝고 이웃 군집과는 먼 정도입니다. 군집마다 막대를 큰 순서로 쌓았습니다. 막대가 대부분 점선(평균)을 넘고 두께(행 수)가 고르면 잘 나뉜 것입니다. 빨간 음수 막대는 다른 군집에 더 가까운 행 — 많으면 군집 수를 바꿔 보세요.">
      <Plot height={Math.min(520, Math.max(280, 40 + pos * 0.35))} data={traces} layout={{
        showlegend: false, bargap: 0, margin: { l: 70, r: 16, t: 10, b: 40 },
        xaxis: { title: { text: '실루엣 값' }, range: [Math.min(-0.1, ...sil.groups.flatMap((g) => g.values)) - 0.02, 1] },
        yaxis: { tickvals: ticks.map((t) => t.y), ticktext: ticks.map((t) => t.text), autorange: 'reversed', showgrid: false, zeroline: false },
        shapes: [{ type: 'line', x0: sil.mean, x1: sil.mean, yref: 'paper', y0: 0, y1: 1, line: { color: C.bad, dash: 'dash', width: 1.5 } }],
      }} />
    </ChartCard>
  )
}

// ---------------------------------------------------------------- 특성 선택
export function selectionCards(exp: Experiment): ReactElement[] {
  const r = exp.result!
  const sel = r.selection!
  const fs = sel.features.slice(0, 30).reverse()
  const m = r.metrics
  const keys = r.task === 'classification' ? ['accuracy', 'f1_macro'] : ['r2']
  return [
    <ChartCard key="sel-score" wide section="summary" name="피처_점수" title={`어떤 피처를 골랐나 (${sel.score_label})`}
      badges={[{ label: '고른 피처', value: `${sel.selected.length}/${sel.features.length}`, tone: 'plain' }]}
      note={sel.features.length > 30 ? `상위 30개만 표시 (전체 ${sel.features.length}개)` : undefined}
      help="파란 막대 = 고른 피처, 회색 = 뺀 피처. 점수는 학습 데이터만으로 계산했습니다(테스트 행은 보지 않음).">
      <Plot height={Math.max(220, 50 + fs.length * 22)} data={[{
        type: 'bar', orientation: 'h', name: '점수', y: fs.map((f) => f.name), x: fs.map((f) => f.score),
        marker: { color: fs.map((f) => (f.selected ? C.model : C.faint)) },
        hovertemplate: '%{y}: %{x:.4g}<extra></extra>',
      }]} layout={{ margin: { l: 140, r: 16, t: 10, b: 36 }, yaxis: { type: 'category' } }} />
    </ChartCard>,
    <ChartCard key="sel-cmp" section="diag" name="전체_vs_선택" title="피처를 줄여도 성능이 유지되나"
      help={`같은 기준 선형 모델(${r.task === 'classification' ? '로지스틱, C=1' : 'Ridge, α=1'})을 두 피처 묶음으로 학습해 같은 테스트 행에서 비교했습니다. 비슷하거나 더 좋으면 적은 피처로 충분하다는 뜻입니다.`}>
      <Plot height={290} data={[
        { type: 'bar', name: `전체 ${fmt(m.n_features, 0)}개`, x: keys.map((k) => METRIC_LABEL[k] ?? k), y: keys.map((k) => m[`${k}_all`]), marker: { color: C.faint }, hovertemplate: '%{x}: %{y:.4f}<extra>전체 피처</extra>' },
        { type: 'bar', name: `고른 ${fmt(m.n_selected, 0)}개`, x: keys.map((k) => METRIC_LABEL[k] ?? k), y: keys.map((k) => m[k]), marker: { color: C.model }, hovertemplate: '%{x}: %{y:.4f}<extra>고른 피처</extra>' },
      ]} layout={{ barmode: 'group', legend: { orientation: 'h', y: 1.12 }, yaxis: { rangemode: 'tozero' } }} />
    </ChartCard>,
  ]
}

// ---------------------------------------------------------------- 군집 · 이상치
export function unsupervisedCards(exp: Experiment): ReactElement[] {
  const r = exp.result!
  const pl = r.plots
  if (r.task === 'reduction' || r.tsa) return [] // 시계열 이상 탐지는 tsaCards가 그림
  const cards: ReactElement[] = []
  const anomaly = r.task === 'anomaly'
  if (pl.scatter?.group) {
    const sc = { ...pl.scatter, group: pl.scatter.group, explained: pl.scatter.explained ?? [1, 0] }
    const ids = [...new Set(sc.group)].sort((a, b) => (a < 0 ? 1 : b < 0 ? -1 : a - b))
    const traces = ids.map((g, i) => {
      const idx = sc.group.map((v, j) => (v === g ? j : -1)).filter((j) => j >= 0)
      const name = anomaly ? (g ? '이상치' : '정상') : g < 0 ? '잡음 (-1)' : `군집 ${g}`
      const color = anomaly ? (g ? C.bad : '#c3c8d5') : g < 0 ? C.muted : PALETTE[i % PALETTE.length]
      return {
        type: 'scattergl', mode: 'markers', name, legendgroup: anomaly ? (g ? '이상치' : '정상') : String(g), x: idx.map((j) => sc.x[j]), y: idx.map((j) => sc.y[j]),
        text: sc.score ? idx.map((j) => `이상 점수 ${fmt(sc.score![j], 3)}`) : undefined,
        marker: { size: anomaly && g ? 7 : 5, color, opacity: anomaly && !g ? 0.35 : 0.65, symbol: g < 0 ? 'x' : 'circle' },
        hovertemplate: `${name}<br>PC1 %{x:.2f} · PC2 %{y:.2f}${sc.score ? '<br>%{text}' : ''}<extra></extra>`,
      }
    })
    const ev = sc.explained.map((e) => `${(e * 100).toFixed(0)}%`)
    const covered = (sc.explained[0] ?? 0) + (sc.explained[1] ?? 0)
    const badges: Badge[] = [{ label: '두 축 설명 분산', value: `${(covered * 100).toFixed(0)}%`, tone: covered >= 0.5 ? 'good' : 'warn' }]
    if (!anomaly && r.metrics.silhouette != null) badges.unshift({ label: '실루엣', value: fmt(r.metrics.silhouette, 3), tone: r.metrics.silhouette >= 0.5 ? 'good' : r.metrics.silhouette >= 0.25 ? 'warn' : 'bad' })
    cards.push(
      <ChartCard key="scatter" wide section="summary" name={anomaly ? '이상치_지도' : '군집_지도'} badges={badges}
        title={anomaly ? '이상치는 어디에 있나 (주성분 2D 지도)' : '군집이 잘 나뉘었나 (주성분 2D 지도)'}
        help={`모든 피처를 주성분 분석(PCA)으로 두 축에 펼친 지도입니다. 두 축이 설명하는 분산(${ev[0]} + ${ev[1]})이 작으면 실제로는 떨어진 ${anomaly ? '점' : '군집'}이 겹쳐 보일 수 있습니다. 점 위에 마우스를 올리면 '${anomaly ? '이상치 특징' : '군집 특징'}' 카드에서 그 묶음의 열이 강조됩니다.`}>
        <Plot height={340} data={traces} onHover={(g) => hoverGroup.set(g == null ? null : `${exp.id}:${g}`)} layout={{ xaxis: { title: { text: `PC1 (분산 ${ev[0]})` } }, yaxis: { title: { text: `PC2 (분산 ${ev[1]})` } } }} />
      </ChartCard>,
    )
  }
  const prof = r.profile
  if (prof && prof.numeric.length) {
    const glabels = prof.groups.map((g) => (anomaly ? g : g === '-1' ? '잡음' : `군집 ${g}`))
    cards.push(<ProfileCard key="profile" section="summary" exp={exp} />) // 지도 옆 (마우스 연동)
    if (!anomaly) {
      const total = prof.sizes.reduce((a, b) => a + b, 0) || 1
      const smallest = Math.min(...prof.sizes)
      cards.push(
        <ChartCard key="sizes" section="summary" name="군집_크기" title="군집마다 몇 행이 들어갔나"
          badges={[{ label: '가장 작은 군집', value: smallest < 5 ? '5행 미만' : `${((smallest / total) * 100).toFixed(0)}%`, tone: smallest / total < 0.05 ? 'warn' : 'plain' }]}
          help="한 군집이 거의 전부를 차지하거나 아주 작은 군집(5% 미만)이 생기면 군집 수나 설정을 다시 보세요.">
          <Plot height={240} data={[{
            type: 'bar', name: '행 수', x: glabels, y: prof.sizes, marker: { color: prof.groups.map((g, i) => (g === '-1' ? C.muted : PALETTE[i % PALETTE.length])) },
            text: prof.sizes.map(String), textposition: 'auto', hovertemplate: '%{x}: %{y}행<extra></extra>',
          }]} layout={{ xaxis: { type: 'category' }, margin: { l: 44, r: 10, t: 10, b: 40 } }} />
        </ChartCard>,
      )
    }
  }
  if (pl.silhouette?.groups.length) cards.push(<SilhouetteCard key="silh" section="diag" exp={exp} />)
  if (pl.k_scan) {
    const ks = pl.k_scan
    const cur = Number(exp.hyperparams.n_clusters ?? exp.hyperparams.n_components)
    const second = ks.bic ? { y: ks.bic, name: 'BIC (낮을수록 좋음)' } : ks.inertia ? { y: ks.inertia, name: '군집 내 제곱합 (엘보)' } : null
    let bestK: number | null = null, bestS = -Infinity
    ks.k.forEach((k, i) => { const s = ks.silhouette[i]; if (s != null && s > bestS) { bestS = s; bestK = k } })
    cards.push(
      <ChartCard key="kscan" section="diag" name="군집수_고르기" title="군집 수는 몇 개가 적당한가"
        badges={[{ label: '지금', value: `k=${Number.isFinite(cur) ? cur : '—'}` }, ...(bestK != null ? [{ label: '실루엣 최고', value: `k=${bestK}`, tone: bestK === cur ? 'good' as const : 'warn' as const }] : [])]}
        help={`빨간 점선 = 현재 군집 수. ${ks.bic ? 'BIC가 가장 낮은 곳이나 ' : ks.inertia ? '제곱합 곡선이 꺾이는(엘보) 곳이나 ' : ''}실루엣이 가장 높은 k가 후보입니다.`}>
        <Plot height={270} data={[
          { type: 'scatter', mode: 'lines+markers', x: ks.k, y: ks.silhouette, name: '실루엣 (높을수록 좋음)', line: { color: C.model, width: 2.5 } },
          ...(second ? [{ type: 'scatter', mode: 'lines+markers', x: ks.k, y: second.y, name: second.name, yaxis: 'y2', line: { color: C.actual, width: 2, dash: 'dot' } }] : []),
        ]} layout={{
          xaxis: { title: { text: '군집 수 k' }, dtick: 1 }, yaxis: { title: { text: '실루엣' } },
          ...(second ? { yaxis2: { overlaying: 'y', side: 'right', showgrid: false, tickformat: '.3s' } } : {}),
          shapes: Number.isFinite(cur) ? [{ type: 'line', x0: cur, x1: cur, yref: 'paper', y0: 0, y1: 1, line: { color: C.bad, dash: 'dash' } }] : [],
          margin: { l: 52, r: 56, t: 52, b: 44 },
        }} />
      </ChartCard>,
    )
  }
  if (pl.dendrogram) {
    const d = pl.dendrogram
    cards.push(
      <ChartCard key="dendro" wide section="diag" name="덴드로그램" title="어떤 행끼리 먼저 묶였나 (덴드로그램 · 마지막 30번의 합치기)"
        help="아래에서 위로 가까운 묶음끼리 합쳐집니다. 빨간 점선 높이에서 자르면 지금의 군집 수가 됩니다. 아래 숫자는 행 번호(0부터), 괄호 안 숫자는 미리 합쳐진 행 수입니다. 긴 세로선 위에서 자르면 잘 떨어진 군집이 됩니다.">
        <Plot height={300} data={[
          ...d.icoord.map((xs, i) => ({ type: 'scatter', mode: 'lines', name: `합치기 ${i + 1}`, x: xs, y: d.dcoord[i], line: { color: C.train, width: 1.2 }, hoverinfo: 'skip', showlegend: false })),
        ]} layout={{
          xaxis: { tickvals: d.labels.map((_, i) => 5 + i * 10), ticktext: d.labels, tickangle: -60, tickfont: { size: 9 }, showgrid: false },
          yaxis: { title: { text: '합칠 때의 거리' } },
          shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: d.cut, y1: d.cut, line: { color: C.bad, dash: 'dash' } }],
          margin: { l: 56, r: 10, t: 10, b: 70 },
        }} />
      </ChartCard>,
    )
  }
  if (pl.kdist) {
    const kd = pl.kdist
    cards.push(
      <ChartCard key="kdist" section="diag" name="k거리" title="eps는 얼마가 적당한가 (k-거리 그래프)"
        badges={[{ label: '지금 eps', value: fmt(kd.eps, 3) }, { label: '추천', value: fmt(kd.suggest, 3), tone: 'good' }]}
        help="각 행에서 k번째로 가까운 이웃까지의 거리를 작은 순으로 늘어놓은 곡선입니다. 빨간 점선 = 현재 eps, 초록 점선 = 곡선이 급히 꺾이는 추천값. 선 아래 행은 군집, 위로 튀는 행은 잡음이 됩니다.">
        <Plot height={270} data={[
          { type: 'scatter', mode: 'lines', x: kd.rank, y: kd.dist, name: 'k번째 이웃까지 거리', line: { color: C.model, width: 2 } },
        ]} layout={{
          xaxis: { title: { text: '행 (거리 순 정렬)' } }, yaxis: { title: { text: '거리' } },
          shapes: [
            { type: 'line', xref: 'paper', x0: 0, x1: 1, y0: kd.eps, y1: kd.eps, line: { color: C.bad, dash: 'dash' } },
            { type: 'line', xref: 'paper', x0: 0, x1: 1, y0: kd.suggest, y1: kd.suggest, line: { color: C.good, dash: 'dot' } },
          ],
          showlegend: false,
        }} />
      </ChartCard>,
    )
  }
  if (pl.score_hist) {
    const h = pl.score_hist
    const mids = h.counts.map((_, i) => (h.edges[i] + h.edges[i + 1]) / 2)
    cards.push(
      <ChartCard key="score" section="diag" name="이상점수_분포" title="이상 점수가 어떻게 퍼져 있나"
        badges={r.metrics.n_anomalies != null ? [{ label: '이상치', value: r.metrics.n_anomalies > 0 && r.metrics.n_anomalies < 5 ? '5행 미만' : `${fmt(r.metrics.n_anomalies, 0)}행` }] : undefined}
        help="빨간 점선 오른쪽(빨간 막대)이 이상치로 표시된 행입니다. 오른쪽 꼬리가 본체와 뚜렷이 떨어져 있으면 이상치가 잘 구분된 것입니다. 세로축은 로그 눈금입니다.">
        <Plot height={270} data={[{
          type: 'bar', name: '행 수', x: mids, y: h.counts, width: h.edges[1] - h.edges[0],
          marker: { color: mids.map((m) => (h.threshold != null && m >= h.threshold ? C.bad : C.model)), line: { color: '#fff', width: 1 } },
          hovertemplate: '점수 %{x:.3g}: %{y}행<extra></extra>',
        }]} layout={{
          bargap: 0, xaxis: { title: { text: '이상 점수 (클수록 이상)' } }, yaxis: { title: { text: '행 수' }, type: 'log' },
          shapes: h.threshold != null ? [{ type: 'line', x0: h.threshold, x1: h.threshold, yref: 'paper', y0: 0, y1: 1, line: { color: C.bad, dash: 'dash' } }] : [],
          margin: { l: 50, r: 10, t: 10, b: 44 },
        }} />
      </ChartCard>,
    )
  }
  if (pl.outlier_columns && pl.outlier_columns.features.length) {
    const oc = pl.outlier_columns
    const byCol = oc.kind === 'column'
    const order = oc.features.map((_, i) => i).sort((a, b) => oc.high[a] + oc.low[a] - (oc.high[b] + oc.low[b]))  // 많은 열이 위로
    const names = order.map((i) => oc.features[i])
    const range = (i: number) => {
      const b = oc.bounds?.[i]
      return b ? `<br>보통 범위 ${fmt(b[0], 4)} ~ ${fmt(b[1], 4)}` : ''
    }
    cards.push(
      <ChartCard key="ocols" section="summary" name={byCol ? '열별_이상값' : '이상치_원인_변수'}
        title={byCol ? '어느 열에서 기준을 벗어났나' : '이상치를 만든 변수는 무엇인가'}
        help={byCol
          ? '열마다 보통 범위를 벗어난 값의 수입니다. 한 행이 여러 열에서 벗어나면 각 열에 한 번씩 셉니다. 막대에 마우스를 올리면 그 열의 보통 범위가 보입니다.'
          : '이상치로 표시된 행마다 거리에 가장 크게 기여한 변수 하나를 골라 센 것입니다. 각 값은 평범해도 다른 변수와의 조합이 어긋나면 그 변수가 원인으로 잡힙니다.'}>
        <Plot height={Math.max(180, 34 * names.length + 70)} data={[
          { type: 'bar', orientation: 'h', name: '높은 쪽', y: names, x: order.map((i) => oc.high[i]), marker: { color: C.bad },
            customdata: order.map((i) => range(i)), hovertemplate: '%{y} 높은 쪽: %{x}개%{customdata}<extra></extra>' },
          { type: 'bar', orientation: 'h', name: '낮은 쪽', y: names, x: order.map((i) => oc.low[i]), marker: { color: C.model },
            customdata: order.map((i) => range(i)), hovertemplate: '%{y} 낮은 쪽: %{x}개%{customdata}<extra></extra>' },
        ]} layout={{
          barmode: 'stack', xaxis: { title: { text: byCol ? '기준을 벗어난 값 (개)' : '이상치 (행)' } }, yaxis: { automargin: true },
          legend: { orientation: 'h', y: 1.08 }, margin: { l: 10, r: 10, t: 26, b: 44 },
        }} />
      </ChartCard>,
    )
  }
  return cards
}

// ---------------------------------------------------------------- 차원축소
export function reductionCards(exp: Experiment): ReactElement[] {
  const r = exp.result!
  const pl = r.plots
  const red = r.reduction
  const method = red?.method ?? exp.algorithm_id
  const cards: ReactElement[] = []
  const ev = red?.explained ?? []
  const axisTitle = (j: number) => {
    const name = pl.embed?.axes[j] ?? `${j + 1}`
    return ev[j] != null ? `${name} (분산 ${(ev[j] * 100).toFixed(1)}%)` : name
  }
  if (pl.embed) {
    const em = pl.embed
    const groups = em.group ? [...new Set(em.group.map((g) => g ?? '(없음)'))].sort((a, b) => a.localeCompare(b, 'ko', { numeric: true })) : [null]
    const traces = groups.map((g, i) => {
      const idx = em.group ? em.group.map((v, j) => ((v ?? '(없음)') === g ? j : -1)).filter((j) => j >= 0) : em.x.map((_, j) => j)
      return {
        type: 'scattergl', mode: 'markers', name: g ?? '행', x: idx.map((j) => em.x[j]), y: idx.map((j) => em.y[j]),
        marker: { size: 5, opacity: 0.7, color: g === '(없음)' ? C.muted : g == null ? C.model : PALETTE[i % PALETTE.length] },
        hovertemplate: `${g ?? ''}<br>${em.axes[0]} %{x:.2f} · ${em.axes[1] ?? ''} %{y:.2f}<extra></extra>`,
      }
    })
    // PCA·요인분석: 변수 방향 화살표 (적재량이 큰 변수 8개, 점 구름 크기에 맞춰 늘림 = 바이플롯)
    const lo = pl.loadings
    let arrows: object[] = []
    if (lo && lo.components.length >= 2 && em.axes.length >= 2) {
      const vecs = lo.features.map((f, i) => ({ f, x: lo.values[i][0], y: lo.values[i][1] }))
        .sort((a, b) => Math.hypot(b.x, b.y) - Math.hypot(a.x, a.y)).slice(0, 8)
      const spread = Math.max(...em.x.map(Math.abs), ...em.y.map(Math.abs)) || 1
      const len = Math.max(...vecs.map((v) => Math.hypot(v.x, v.y))) || 1
      const s = (0.85 * spread) / len
      // 화살표(글자 없음) + 화살촉 바깥쪽 글자 (Plotly는 글자를 화살표 꼬리에 붙이므로 따로 그림)
      arrows = vecs.flatMap((v) => [
        { x: v.x * s, y: v.y * s, ax: 0, ay: 0, xref: 'x', yref: 'y', axref: 'x', ayref: 'y', showarrow: true, text: '',
          arrowhead: 2, arrowsize: 1, arrowwidth: 1.5, arrowcolor: '#3b3f5c' },
        { x: v.x * s * 1.1, y: v.y * s * 1.1, xref: 'x', yref: 'y', showarrow: false, text: v.f,
          font: { size: 11, color: C.ink }, bgcolor: 'rgba(255,255,255,0.75)' },
      ])
    }
    const ref = r.reference?.column
    const badges: Badge[] = []
    if (r.metrics.trustworthiness != null) badges.push({ label: '이웃 보존도', value: fmt(r.metrics.trustworthiness, 3), tone: r.metrics.trustworthiness >= 0.9 ? 'good' : 'warn' })
    if (ev.length >= 2) badges.push({ label: '두 축 설명 분산', value: `${((ev[0] + ev[1]) * 100).toFixed(0)}%` })
    cards.push(
      <ChartCard key="embed" wide section="summary" name="차원축소_지도" badges={badges}
        title={`${method === 'tsne' ? 't-SNE 2D 지도' : method === 'pca' ? '주성분 지도 (바이플롯)' : method === 'ica' ? '독립성분 지도' : method === 'nmf' ? 'NMF 성분 가중치 지도' : '요인 점수 지도'} — 비슷한 행끼리 모이나`}
        note={ref ? `색 = 정답 비교 열 ${ref} (계산에는 쓰지 않음)` : '정답 비교 열을 고르면 그 값으로 색을 칠합니다.'}
        help={method === 'tsne'
          ? '가까운 점 = 원래 공간에서도 이웃인 행. 덩어리 사이의 거리와 덩어리 크기는 의미가 없습니다.'
          : '점 = 행(최대 3,000개). 화살표 = 변수 방향: 화살표 쪽에 있는 행일수록 그 변수 값이 큽니다. 같은 방향 화살표끼리는 서로 상관이 높습니다.'}>
        <Plot height={400} data={traces} layout={{
          xaxis: { title: { text: axisTitle(0) }, zeroline: true }, yaxis: { title: { text: em.axes.length > 1 ? axisTitle(1) : '' }, zeroline: true },
          annotations: arrows, showlegend: !!em.group && groups.length <= 30,
        }} />
      </ChartCard>,
    )
  }
  if (pl.scree) {
    const sc = pl.scree
    const xs = sc.ratio.map((_, i) => `PC${i + 1}`)
    const k = Number(exp.hyperparams.n_components)
    cards.push(
      <ChartCard key="scree" section="diag" name="스크리" title="주성분을 몇 개 남겨야 하나 (스크리 그래프)"
        badges={[{ label: '남긴 주성분', value: `${k}개` }, ...(r.metrics.components_for_80 != null ? [{ label: '누적 80%까지', value: `${fmt(r.metrics.components_for_80, 0)}개` }] : [])]}
        help={`진한 막대 = 남긴 주성분 ${k}개. 빨간 점선 = 누적 80%. 막대가 급히 낮아지다 평평해지는 곳(팔꿈치) 앞까지가 의미 있는 주성분입니다.`}>
        <Plot height={290} data={[
          { type: 'bar', x: xs, y: sc.ratio, name: '주성분별', marker: { color: sc.ratio.map((_, i) => (i < k ? C.model : '#c5c9d8')) },
            hovertemplate: '%{x}: %{y:.1%}<extra></extra>' },
          { type: 'scatter', mode: 'lines+markers', x: xs, y: sc.cumulative, name: '누적', line: { color: C.actual, width: 2 },
            hovertemplate: '%{x}까지 누적 %{y:.1%}<extra></extra>' },
        ]} layout={{
          xaxis: { type: 'category', tickangle: xs.length > 12 ? -45 : 0 }, yaxis: { tickformat: '.0%', range: [0, 1.05] },
          shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0.8, y1: 0.8, line: { color: C.bad, dash: 'dash' } }],
          legend: { orientation: 'h', y: 1.12 }, margin: { l: 48, r: 10, t: 36, b: 44 },
        }} />
      </ChartCard>,
    )
  }
  if (pl.loadings) {
    const lo = pl.loadings
    cards.push(
      <ChartCard key="loadings" section="explain" name="적재량" title={`각 ${method === 'pca' ? '주성분' : '요인'}은 어떤 변수로 이뤄졌나 (적재량)`}
        help={`파랑 = 그 축이 커질 때 함께 커지는 변수, 빨강 = 반대로 작아지는 변수. 변수는 가장 크게 묶인 축 순서로 정렬했습니다${method === 'factor_analysis' ? ' (|값| 0.4 이상이면 그 요인에 속한다고 보는 경우가 많음)' : ''}.`}>
        <Plot height={Math.max(240, 80 + lo.features.length * 20)} data={[{
          type: 'heatmap', name: '적재량', x: lo.components, y: lo.features, z: lo.values, zmid: 0, zmin: -1, zmax: 1,
          colorscale: DIVERGING,
          text: lo.values.map((row) => row.map((v) => fmt(v, 2))), texttemplate: lo.components.length <= 8 ? '%{text}' : '',
          hovertemplate: '%{y} · %{x}<br>적재량 %{z:.3f}<extra></extra>',
        }]} layout={{ margin: { l: 120, r: 10, t: 10, b: 40 }, yaxis: { autorange: 'reversed', automargin: true }, xaxis: { type: 'category', side: 'top' } }} />
      </ChartCard>,
    )
  }
  if (red?.communality && red.features) {
    const rows = red.features.map((f, i) => ({ f, c: red.communality![i] })).sort((a, b) => a.c - b.c)
    const weak = rows.filter((x) => x.c < 0.2).length
    cards.push(
      <ChartCard key="communality" section="explain" name="공통성" title="요인으로 잘 설명되는 변수는 무엇인가 (공통성)"
        badges={[{ label: '0.2 미만', value: `${weak}개`, tone: weak ? 'warn' : 'good' }]}
        help="1에 가까울수록 공통 요인으로 잘 설명되는 변수, 빨간 막대(0.2 미만)는 다른 변수와 공유하는 것이 거의 없는 변수입니다(분석에서 빼는 것을 고려).">
        <Plot height={Math.max(220, 70 + rows.length * 18)} data={[{
          type: 'bar', orientation: 'h', name: '공통성', y: rows.map((x) => x.f), x: rows.map((x) => x.c),
          marker: { color: rows.map((x) => (x.c < 0.2 ? C.bad : C.model)) }, hovertemplate: '%{y}: %{x:.2f}<extra></extra>',
        }]} layout={{ xaxis: { range: [0, 1] }, margin: { l: 120, r: 10, t: 10, b: 36 }, yaxis: { automargin: true } }} />
      </ChartCard>,
    )
  }
  return cards
}

/** 수요예측(SARIMAX): 영향 변수가 수요를 얼마나 바꾸나 — 계수(로그면 % 변화)와 95% 신뢰구간 */
export function exogEffectCard(exp: Experiment): ReactElement | null {
  const ex = exp.result?.forecast?.exog
  const eff = (ex?.effects ?? []).filter((e) => e.ci_low != null && e.ci_high != null)
  if (!eff.length) return null
  const pct = exp.result!.forecast!.log
  const tf = (v: number) => (pct ? Math.expm1(v) * 100 : v)
  const rows = [...eff].sort((a, b) => Math.abs(tf(a.coef)) - Math.abs(tf(b.coef)))
  const sig = (e: typeof eff[number]) => e.p_value != null && e.p_value < 0.05
  const nSig = eff.filter(sig).length
  return (
    <ChartCard key="exog" section="explain" name="영향_변수_효과" title={`날씨·휴일 같은 영향 변수가 ${exp.target}을 얼마나 바꾸나`}
      badges={[{ label: '뚜렷한 영향 변수', value: `${nSig}/${eff.length}`, tone: nSig ? 'good' : 'plain' }]}
      note={pct ? '값 = 변수가 1 늘 때(범주는 기준 범주 대비) 수요의 변화율(%). 파란 점 = p < 0.05' : `값 = 변수가 1 늘 때(범주는 기준 범주 대비) ${exp.target}의 변화량. 파란 점 = p < 0.05`}
      help="다른 영향 변수·요일·연간 주기·직전 값이 같다고 할 때, 그 변수 하나만 바뀌면 수요가 얼마나 달라지는지 SARIMAX가 추정한 값입니다. 막대 = 95% 신뢰구간 — 빨간 0선을 지나면 효과가 0일 수도 있습니다. 범주형(예: 날씨)은 가장 앞 범주(가나다순)를 기준으로 한 차이입니다. 효과는 직선(같은 폭)으로 가정하므로, 너무 덥거나 추우면 줄어드는 곡선 효과는 LightGBM 수요예측과 비교해 보세요.">
      <Plot height={Math.max(200, 60 + rows.length * 26)} data={[{
        type: 'scatter', mode: 'markers', name: '효과', y: rows.map((e) => e.term), x: rows.map((e) => tf(e.coef)),
        error_x: { type: 'data', symmetric: false, array: rows.map((e) => tf(e.ci_high!) - tf(e.coef)), arrayminus: rows.map((e) => tf(e.coef) - tf(e.ci_low!)), color: C.muted },
        marker: { size: 10, color: rows.map((e) => (sig(e) ? C.model : '#c3c8d5')) },
        hovertemplate: pct ? '%{y}<br>%{x:+.1f}%<extra></extra>' : '%{y}<br>%{x:+.4g}<extra></extra>',
      }]} layout={{ margin: { l: 10, r: 16, t: 10, b: 40 }, yaxis: { automargin: true, type: 'category' },
        xaxis: { title: { text: pct ? '수요 변화율 (%)' : `${exp.target} 변화량` }, zeroline: true, zerolinecolor: C.bad }, showlegend: false }} />
    </ChartCard>
  )
}
