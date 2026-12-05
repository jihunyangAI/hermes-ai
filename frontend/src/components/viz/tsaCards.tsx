import type { ReactElement } from 'react'
import type { Experiment } from '../../api'
import { fmt } from '../../api'
import { Plot } from '../../Plot'
import { ChartCard } from './ChartCard'
import { C } from './common'

// 시계열 이상 탐지(STL) 결과 카드: 실제 값 vs 평소 예상 + 이상 시점 · 분해와 기준선 · 로버스트 z 분포
export function tsaCards(exp: Experiment): ReactElement[] {
  const r = exp.result!
  const t = r.tsa!
  const m = r.metrics
  const up = t.anomalies.filter((i) => t.z[i] > 0)
  const down = t.anomalies.filter((i) => t.z[i] < 0)
  const pt = (idx: number[]) => ({ x: idx.map((i) => t.x[i]), y: idx.map((i) => t.y[i]), customdata: idx.map((i) => [t.expected[i], t.z[i]]) })
  const cards: ReactElement[] = [
    <ChartCard key="tsa" wide section="summary" name="이상_시점" title="언제 평소 패턴에서 벗어났나"
      badges={[{ label: '이상 시점', value: `${fmt(m.n_anomalies, 0)}개`, tone: m.n_anomalies ? 'warn' : 'good' },
        { label: '높게 · 낮게', value: `${fmt(m.n_up, 0)} · ${fmt(m.n_down, 0)}` }]}
      help="회색 선이 실제 값, 파란 선이 '평소라면' 값(추세 + 계절)입니다. 빨간 점은 평소보다 크게 높았던 시점, 남색 점은 크게 낮았던 시점입니다. 점에 마우스를 올리면 평소 예상 값과 로버스트 z(나머지가 평소 흔들림의 몇 배인지)가 보입니다. 아래 막대로 구간을 좁혀 볼 수 있습니다.">
      <Plot height={340} data={[
        { type: 'scatter', mode: 'lines', name: '실제', x: t.x, y: t.y, line: { color: '#9aa1b2', width: 1.2 }, hovertemplate: '%{x}<br>실제 %{y:.4g}<extra></extra>' },
        { type: 'scatter', mode: 'lines', name: '평소 예상 (추세 + 계절)', x: t.x, y: t.expected, line: { color: C.model, width: 1.4 }, hovertemplate: '%{x}<br>평소 예상 %{y:.4g}<extra></extra>' },
        { type: 'scatter', mode: 'markers', name: '높게 튐', ...pt(up), marker: { color: C.bad, size: 8, line: { color: '#fff', width: 1 } },
          hovertemplate: '%{x}<br>실제 %{y:.4g} · 평소 %{customdata[0]:.4g}<br>z = %{customdata[1]:.1f}<extra>높게 튐</extra>' },
        { type: 'scatter', mode: 'markers', name: '낮게 튐', ...pt(down), marker: { color: '#1f2a6b', size: 8, symbol: 'diamond', line: { color: '#fff', width: 1 } },
          hovertemplate: '%{x}<br>실제 %{y:.4g} · 평소 %{customdata[0]:.4g}<br>z = %{customdata[1]:.1f}<extra>낮게 튐</extra>' },
      ]} layout={{
        xaxis: { rangeslider: { thickness: 0.08 } }, yaxis: { title: { text: exp.target } },
        legend: { orientation: 'h', y: 1.1 }, margin: { l: 60, r: 14, t: 30, b: 30 },
      }} />
    </ChartCard>,
  ]
  const rows = [
    { name: t.log ? '추세 (로그)' : '추세', y: t.trend, color: C.model },
    { name: '계절', y: t.seasonal, color: C.actual },
    { name: '로버스트 z', y: t.z, color: C.muted },
  ]
  const gap = 0.05, h = (1 - gap * 2) / 3
  cards.push(
    <ChartCard key="decomp" wide section="diag" name="분해와_기준선" title="추세 · 계절 · 나머지는 어떻게 생겼나 (STL 분해)"
      badges={[{ label: '계절 세기', value: fmt(m.seasonal_strength, 2), tone: m.seasonal_strength >= 0.6 ? 'good' : m.seasonal_strength >= 0.3 ? 'warn' : 'bad' },
        { label: '추세 세기', value: fmt(m.trend_strength, 2) }]}
      help={`시계열을 천천히 변하는 추세, 주기 ${t.period}마다 반복되는 계절, 그 밖의 나머지로 나눴습니다. 맨 아래는 나머지를 중앙값·MAD로 표준화한 로버스트 z이고, 빨간 점선(±${t.threshold}) 밖의 시점이 이상입니다. 계절 세기가 0.3보다 작으면 고른 주기의 반복 패턴이 약해 분해가 큰 도움이 되지 않습니다.`}>
      <Plot height={430} data={[
        ...rows.map((row, i) => ({
          type: 'scatter' as const, mode: 'lines' as const, name: row.name, x: t.x, y: row.y, line: { color: row.color, width: i === 2 ? 1 : 1.5 },
          xaxis: 'x', yaxis: i ? `y${i + 1}` : 'y', hovertemplate: `${row.name} %{y:.4g}<extra>%{x}</extra>`,
        })),
        { type: 'scatter', mode: 'markers', name: '이상', x: t.anomalies.map((i) => t.x[i]), y: t.anomalies.map((i) => t.z[i]),
          marker: { color: C.bad, size: 6 }, xaxis: 'x', yaxis: 'y3', hovertemplate: 'z = %{y:.1f}<extra>%{x}</extra>' },
      ]} layout={{
        showlegend: false, margin: { l: 64, r: 16, t: 10, b: 36 }, xaxis: { anchor: 'y3' },
        ...Object.fromEntries(rows.map((row, i) => [i ? `yaxis${i + 1}` : 'yaxis', { anchor: 'x', domain: [1 - (i + 1) * h - i * gap, 1 - i * gap - i * h], title: { text: row.name, font: { size: 11 } } }])),
        shapes: [t.threshold, -t.threshold].map((v) => ({ type: 'line' as const, xref: 'paper' as const, x0: 0, x1: 1, yref: 'y3' as const, y0: v, y1: v, line: { color: C.bad, dash: 'dash' as const, width: 1 } })),
      }} />
    </ChartCard>,
  )
  const h2 = r.plots?.score_hist
  if (h2) {
    const mids = h2.counts.map((_, i) => (h2.edges[i] + h2.edges[i + 1]) / 2)
    cards.push(
      <ChartCard key="zhist" section="diag" name="로버스트z_분포" title="나머지가 얼마나 흔들리나"
        help={`나머지의 로버스트 z 분포입니다 (세로축 로그 눈금). 대부분이 0 근처에 모이고, 빨간 막대(|z| > ${t.threshold})가 이상 시점입니다. 양쪽 꼬리가 길게 많이 퍼져 있으면 기준을 높이거나 로그 변환을 켜 보세요.`}>
        <Plot height={260} data={[{
          type: 'bar', name: '시점 수', x: mids, y: h2.counts, width: h2.edges[1] - h2.edges[0],
          marker: { color: mids.map((v) => (Math.abs(v) > t.threshold ? C.bad : C.model)), line: { color: '#fff', width: 1 } },
          hovertemplate: 'z %{x:.2g}: %{y}시점<extra></extra>',
        }]} layout={{
          bargap: 0, xaxis: { title: { text: '로버스트 z (0 = 평소)' } }, yaxis: { title: { text: '시점 수' }, type: 'log' },
          margin: { l: 50, r: 10, t: 10, b: 44 },
        }} />
      </ChartCard>,
    )
  }
  return cards
}
