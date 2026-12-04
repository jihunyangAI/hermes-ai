import { useState } from 'react'
import type { ReactElement } from 'react'
import type { Experiment } from '../../api'
import { fmt } from '../../api'
import { Plot } from '../../Plot'
import { ChartCard } from './ChartCard'
import type { Badge } from './ChartCard'
import { C } from './common'

const pct = (v: number | null | undefined, d = 0) => (v == null ? '—' : `${(v * 100).toFixed(d)}%`)
const TYPE_COLOR: Record<string, string> = { 꾸준: C.good, 들쭉날쭉: C.actual, 간헐: C.model, 뭉텅이: C.bad, '판매 거의 없음': C.muted }
const TYPE_HELP = '꾸준 = 거의 매번 팔리고 양도 비슷, 들쭉날쭉 = 매번 팔리지만 양이 크게 오르내림, 간헐 = 가끔 팔리고 양은 비슷, 뭉텅이 = 가끔 팔리고 양도 제각각 (가장 예측하기 어려움)'

// 여러 시계열 수요예측 결과 카드: 시계열 하나씩 예측 · 백테스트 WAPE · 시계열별 오차 표 · 수요 유형 지도
export function panelCards(exp: Experiment): ReactElement[] {
  const r = exp.result!
  const p = r.panel!
  const m = r.metrics
  const head: Badge[] = []
  if (m.wape != null) head.push({ label: '검증 WAPE', value: pct(m.wape, 1), tone: m.wape < 0.3 ? 'good' : m.wape < 0.6 ? 'warn' : 'bad' })
  if (m.backtest_wape != null) head.push({ label: `백테스트 ${p.folds}회 평균`, value: pct(m.backtest_wape, 1) })
  if (m.skill != null) head.push({ label: '단순 예측 대비 (RMSE)', value: `${m.skill >= 0 ? '+' : ''}${(m.skill * 100).toFixed(0)}%`, tone: m.skill > 0 ? 'good' : 'bad' })
  const cards: ReactElement[] = [<SeriesCard key="series" section="summary" exp={exp} badges={head} />]
  if (p.folds > 1 || p.backtest.by_step.length > 1) cards.push(<BacktestCard key="bt" section="summary" exp={exp} />)
  cards.push(<SeriesTableCard key="tbl" section="diag" exp={exp} />)
  if (p.series.some((s) => s.adi != null && s.cv2 != null)) cards.push(<TypeMapCard key="types" section="explain" exp={exp} />)
  return cards
}

/** 시계열 하나: 실제 판매 · 마지막 검증 구간 예측 · 미래 예측 (95% 구간) */
function SeriesCard({ exp, badges }: { exp: Experiment; section: string; badges: Badge[] }) {
  const p = exp.result!.panel!
  const [i, setI] = useState(0)
  const s = p.series[Math.min(i, p.series.length - 1)]
  if (!s) return <></>
  const nt = p.x.length - p.n_test
  const xTest = p.x.slice(nt)
  const shown = p.n_series > p.series.length ? ` (판매량 상위 ${p.series.length}개만 표시)` : ''
  return (
    <ChartCard wide ask={false} name="시계열별_예측" title="시계열마다 어떻게 예측했나" badges={badges}
      tools={
        <select value={i} onChange={(e) => setI(+e.target.value)} aria-label="시계열 선택">
          {p.series.map((x, k) => <option key={x.name} value={k}>{x.name} · {x.type}</option>)}
        </select>
      }
      note={`시계열 ${p.n_series.toLocaleString()}개${shown} · 이 시계열의 검증 WAPE ${pct(s.wape, 1)} · 판매 0인 시점 ${pct(s.zero_share)}${p.method ? ` · 방식 ${p.method.toUpperCase()}` : ''}`}
      help={`위 선택 상자에서 시계열(${p.keys.length ? p.keys.join(' × ') : '전체'})을 고릅니다 (판매량이 많은 순). 회색 = 실제 판매, 파란 점선 = 마지막 ${p.n_test}시점을 그 전까지로 학습해 예측한 값, 파란 실선 = 전체로 다시 학습한 미래 예측, 띠 = 백테스트에서 이 시계열이 실제로 낸 오차의 95% 크기(모든 예측 시점에 같은 폭 — 멀리 갈수록 실제 오차는 더 클 수 있음). 간헐 수요(Croston)는 '언제 팔릴지'가 아니라 '시점당 평균 수요'를 예측하므로 평평한 선이 정상입니다.`}>
      <Plot height={340} data={[
        { type: 'scatter', mode: 'lines', x: p.x, y: s.y, name: '실제', line: { color: C.train, width: 1.5, shape: 'hv' } },
        { type: 'scatter', mode: 'lines', x: xTest, y: s.pred, name: '검증 예측', line: { color: C.model, width: 2.2, dash: 'dot' } },
        { type: 'scatter', mode: 'lines', x: [...p.x_future, ...[...p.x_future].reverse()], y: [...s.hi, ...[...s.lo].reverse()], fill: 'toself',
          fillcolor: C.modelSoft, line: { width: 0 }, hoverinfo: 'skip', name: '95% 구간' },
        { type: 'scatter', mode: 'lines', x: p.x_future, y: s.future, name: '미래 예측', line: { color: C.model, width: 2.4 } },
      ]} layout={{
        legend: { orientation: 'h', y: 1.12 }, hovermode: 'x unified', yaxis: { title: { text: exp.target }, rangemode: 'tozero' },
        xaxis: { title: { text: exp.group_col ?? '시점' }, rangeslider: { visible: true, thickness: 0.08 } },
        shapes: [{ type: 'line', yref: 'paper', y0: 0, y1: 1, x0: p.x[nt], x1: p.x[nt], line: { color: C.faint, dash: 'dot', width: 1 } }],
      }} />
    </ChartCard>
  )
}

/** 백테스트: 시작점마다 모델 vs 단순 예측의 WAPE, 몇 시점 앞까지 예측했는지에 따른 WAPE */
function BacktestCard({ exp }: { exp: Experiment; section: string }) {
  const p = exp.result!.panel!
  const b = p.backtest
  const label = b.origins.map((_, k) => `${k + 1}회`)
  const wins = b.wape.filter((v, k) => v != null && b.naive_wape[k] != null && v < b.naive_wape[k]!).length
  const steps = b.by_step.map((_, h) => h + 1)
  return (
    <ChartCard name="백테스트" title="시점을 바꿔 봐도 꾸준히 잘 맞나 (백테스트)"
      badges={[{ label: '단순 예측보다 나은 회차', value: `${wins}/${b.wape.length}`, tone: wins === b.wape.length ? 'good' : wins > 0 ? 'warn' : 'bad' }]}
      help={`학습이 끝나는 시점을 ${p.n_test}시점씩 앞당겨 가며 같은 방식으로 학습·예측했습니다. 막대 = 회차별 WAPE(오차 합 ÷ 판매량 합, 낮을수록 좋음), 회색 = '${p.period > 1 ? `${p.period}시점 전 값` : '마지막 값'}을 그대로 예측'한 기준선. 오른쪽 선 = 몇 시점 앞을 예측했는지에 따른 WAPE(모든 회차·시계열 합산) — 멀리 갈수록 보통 커집니다.`}>
      <Plot height={300} data={[
        { type: 'bar', name: '모델', x: label, y: b.wape, customdata: b.origins, marker: { color: C.model }, hovertemplate: '%{x} (%{customdata} 이후)<br>WAPE %{y:.1%}<extra>모델</extra>' },
        { type: 'bar', name: '단순 예측', x: label, y: b.naive_wape, customdata: b.origins, marker: { color: C.faint }, hovertemplate: '%{x} (%{customdata} 이후)<br>WAPE %{y:.1%}<extra>단순 예측</extra>' },
        { type: 'scatter', mode: 'lines+markers', name: '몇 시점 앞', x: steps, y: b.by_step, xaxis: 'x2', yaxis: 'y', line: { color: C.actual, width: 2 },
          hovertemplate: '%{x}시점 앞<br>WAPE %{y:.1%}<extra></extra>' },
      ]} layout={{
        barmode: 'group', legend: { orientation: 'h', y: 1.14 }, yaxis: { title: { text: 'WAPE' }, tickformat: '.0%', rangemode: 'tozero' },
        xaxis: { domain: [0, 0.55], title: { text: '백테스트 회차' } }, xaxis2: { domain: [0.65, 1], anchor: 'y', title: { text: '몇 시점 앞' }, dtick: Math.max(1, Math.ceil(steps.length / 6)) },
      }} />
    </ChartCard>
  )
}

/** 시계열별 표: 판매량 · 0 비율 · 유형 · 검증 WAPE (오차가 큰 시계열 찾기) */
function SeriesTableCard({ exp }: { exp: Experiment; section: string }) {
  const p = exp.result!.panel!
  const [sort, setSort] = useState<'total' | 'wape'>('total')
  const rows = [...p.series].sort((a, b) => (sort === 'total' ? b.total - a.total : (b.wape ?? -1) - (a.wape ?? -1))).slice(0, 50)
  return (
    <ChartCard wide ask={false} exportable={false} name="시계열별_오차" title="어느 시계열이 잘 맞고 어느 것이 안 맞나"
      tools={
        <select value={sort} onChange={(e) => setSort(e.target.value as 'total' | 'wape')} aria-label="정렬">
          <option value="total">판매량 순</option>
          <option value="wape">오차 큰 순</option>
        </select>
      }
      help={`시계열마다 마지막 검증 구간의 WAPE입니다(최대 50개). 판매량이 적거나 0이 많은 시계열은 WAPE가 크게 나오기 쉽습니다. ${TYPE_HELP}.`}>
      <div className="tbl-scroll">
        <table className="tbl">
          <thead><tr><th>시계열</th><th>총 판매량</th><th>판매 0 비율</th><th>유형</th><th>검증 WAPE</th></tr></thead>
          <tbody>{rows.map((s) => (
            <tr key={s.name}>
              <td>{s.name}</td><td className="num">{fmt(s.total, 0)}</td><td className="num">{pct(s.zero_share)}</td>
              <td><span style={{ color: TYPE_COLOR[s.type] ?? C.ink }}>●</span> {s.type}</td><td className="num">{pct(s.wape, 1)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
    </ChartCard>
  )
}

/** 수요 유형 지도 (Syntetos-Boylan): 평균 판매 간격(ADI) × 판매량 변동(CV²) */
function TypeMapCard({ exp }: { exp: Experiment; section: string }) {
  const p = exp.result!.panel!
  const pts = p.series.filter((s) => s.adi != null && s.cv2 != null)
  const types = Object.keys(TYPE_COLOR).filter((t) => pts.some((s) => s.type === t))
  const xmax = Math.max(2, ...pts.map((s) => s.adi!)) * 1.1
  const ymax = Math.max(1, ...pts.map((s) => s.cv2!)) * 1.1
  return (
    <ChartCard ask={false} name="수요_유형" title="어떤 종류의 수요인가 (수요 유형 지도)"
      badges={Object.entries(p.types).map(([k, v]) => ({ label: k, value: String(v) }))}
      help={`점 하나 = 시계열 하나. 가로 = 평균 판매 간격(ADI: 몇 시점에 한 번 팔리나), 세로 = 팔릴 때 양의 변동(CV²). 점선(ADI 1.32, CV² 0.49)으로 네 칸을 나눕니다. ${TYPE_HELP}. 오른쪽(간헐·뭉텅이)에 많으면 Croston(SBA·TSB)이, 왼쪽에 많으면 전역 LightGBM이 대체로 유리합니다.`}>
      <Plot height={320} data={types.map((t) => {
        const g = pts.filter((s) => s.type === t)
        return { type: 'scatter', mode: 'markers', name: t, x: g.map((s) => s.adi), y: g.map((s) => s.cv2), text: g.map((s) => s.name),
          marker: { color: TYPE_COLOR[t], size: 9, opacity: 0.8 }, hovertemplate: '%{text}<br>ADI %{x:.2f} · CV² %{y:.2f}<extra>' + t + '</extra>' }
      })} layout={{
        xaxis: { title: { text: '평균 판매 간격 (ADI)' }, range: [0.9, xmax] }, yaxis: { title: { text: '판매량 변동 (CV²)' }, range: [0, ymax] },
        legend: { orientation: 'h', y: 1.12 },
        shapes: [
          { type: 'line', x0: 1.32, x1: 1.32, yref: 'paper', y0: 0, y1: 1, line: { color: C.muted, dash: 'dot', width: 1 } },
          { type: 'line', y0: 0.49, y1: 0.49, xref: 'paper', x0: 0, x1: 1, line: { color: C.muted, dash: 'dot', width: 1 } },
        ],
      }} />
    </ChartCard>
  )
}
