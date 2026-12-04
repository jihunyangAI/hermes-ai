import { useState } from 'react'
import type { ReactElement } from 'react'
import type { Experiment } from '../../api'
import { fmt } from '../../api'
import { Plot } from '../../Plot'
import { ChartCard } from './ChartCard'
import type { Badge } from './ChartCard'
import { C } from './common'

// 평점 예측 결과 카드: 숨긴 평점의 예측 대 실제 · 사용자별 추천 · 상품 편향(평균보다 좋고 나쁜 상품)
export function ratingCards(exp: Experiment): ReactElement[] {
  const r = exp.result!
  const rt = r.rating!
  const m = r.metrics
  const head: Badge[] = [{ label: 'RMSE', value: fmt(m.rmse, 3) }, { label: 'MAE', value: fmt(m.mae, 3) }]
  if (m.skill != null) head.push({ label: '평균 예측 대비', value: `${m.skill >= 0 ? '+' : ''}${(m.skill * 100).toFixed(0)}%`, tone: m.skill > 0.1 ? 'good' : m.skill > 0.02 ? 'warn' : 'bad' })
  const [lo, hi] = rt.scale
  const levels = rt.levels?.filter((lv) => rt.test_actual.includes(lv)) ?? null // 표본에 없는 단계는 빼야 상자와 기준선 위치가 맞음
  const cards: ReactElement[] = [
    <ChartCard key="pva" section="summary" name="평점_예측_대_실제" title="숨긴 평점을 얼마나 가깝게 맞혔나" badges={head}
      note={`숨긴 평점 ${rt.test_actual.length.toLocaleString()}건${(m.n_test_ratings ?? 0) > rt.test_actual.length ? ` (전체 ${m.n_test_ratings.toLocaleString()}건 중 표본)` : ''} · 점선 = 모두에게 평균 ${rt.mean.toFixed(2)}점을 예측한 기준선`}
      help={levels
        ? '가로축 = 실제 평점 단계, 상자 = 그 평점을 받은 경우의 예측 평점 분포(가운데 선 = 중앙값). 상자들이 왼쪽 아래에서 오른쪽 위로 계단처럼 올라갈수록 잘 구분합니다. 모든 상자가 점선(전체 평균) 근처에 모여 있으면 평균만 맞히는 셈입니다.'
        : '점 하나 = 숨긴 평점 하나. 대각선에 가까울수록 정확합니다. 점선은 모두에게 전체 평균을 예측한 기준선입니다.'}>
      <Plot height={300} data={levels ? levels.map((lv) => ({
        type: 'box', name: `${lv}점`, y: rt.test_pred.filter((_, i) => rt.test_actual[i] === lv), boxpoints: false,
        marker: { color: C.model }, line: { color: C.model }, fillcolor: C.modelSoft, hovertemplate: `실제 ${lv}점<br>예측 %{y:.2f}<extra></extra>`,
      })) : [
        { type: 'scattergl', mode: 'markers', name: '숨긴 평점', x: rt.test_actual, y: rt.test_pred, marker: { color: C.model, size: 5, opacity: 0.5 }, hovertemplate: '실제 %{x}<br>예측 %{y:.2f}<extra></extra>' },
        { type: 'scatter', mode: 'lines', name: '완벽한 예측', x: [lo, hi], y: [lo, hi], line: { color: C.actual, width: 1.5 } },
      ]} layout={{
        xaxis: { title: { text: '실제 평점' } }, yaxis: { title: { text: '예측 평점' }, range: [lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)] },
        shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: rt.mean, y1: rt.mean, line: { color: C.bad, dash: 'dot', width: 1.5 } },
          ...(levels ? levels.map((lv) => ({ type: 'line' as const, xref: 'x' as const, x0: levels.indexOf(lv) - 0.4, x1: levels.indexOf(lv) + 0.4, y0: lv, y1: lv, line: { color: C.actual, width: 2 } })) : [])],
        showlegend: false,
      }} />
    </ChartCard>,
  ]
  if (rt.examples.length) cards.push(<UserRatingCard key="users" section="summary" exp={exp} />)
  if (rt.item_bias.length) cards.push(<ItemBiasCard key="bias" section="explain" exp={exp} />)
  return cards
}

/** 사용자 한 명: 학습에 쓴 평점 → 아직 평점을 안 준 상품 중 예측 평점 상위 K개 (숨긴 평점이 있으면 함께 표시) */
function UserRatingCard({ exp }: { exp: Experiment; section: string }) {
  const rt = exp.result!.rating!
  const [i, setI] = useState(0)
  const ex = rt.examples[Math.min(i, rt.examples.length - 1)]
  if (!ex) return <></>
  return (
    <ChartCard ask={false} exportable={false} name="사용자별_평점_추천" title="사용자 한 명에게 무엇을 추천했나 (예측 평점 순)"
      tools={
        <select value={i} onChange={(e) => setI(+e.target.value)} aria-label="사용자 선택">
          {rt.examples.map((x, k) => <option key={x.user} value={k}>사용자 {x.user} · 평점 {x.history.length}개</option>)}
        </select>
      }
      help="검증 평점이 있는 사용자 중 무작위로 고른 최대 30명입니다. 왼쪽 = 학습에 쓴 평점(높은 순, 최대 10개), 오른쪽 = 아직 평점을 주지 않은 상품 중 예측 평점이 높은 순. 숨긴 평점이 있는 상품은 실제 점수를 함께 보여 줍니다.">
      <div className="rec-cols two">
        <div><h5>준 평점</h5><ol>{ex.history.map((h) => <li key={`${h.item}|${h.rating}`}>{h.item} <span className="muted">· {h.rating}점</span></li>)}</ol></div>
        <div><h5>추천 (예측 평점)</h5><ol>{ex.recs.map((x) => (
          <li key={x.item} className={x.actual != null ? 'hit' : ''}>{x.item} <span className="muted">· {x.pred.toFixed(2)}{x.actual != null ? ` (실제 ${x.actual}점)` : ''}</span></li>
        ))}</ol></div>
      </div>
    </ChartCard>
  )
}

/** 상품 편향: 사용자 성향을 빼고도 평균보다 높게·낮게 평가받는 상품 (평점 3개 이상) */
function ItemBiasCard({ exp }: { exp: Experiment; section: string }) {
  const rt = exp.result!.rating!
  const rows = [...rt.item_bias_low.slice().reverse(), ...rt.item_bias.filter((x) => !rt.item_bias_low.some((y) => y.item === x.item)).reverse()]
  return (
    <ChartCard ask={false} name="상품_편향" title="평균보다 좋게·나쁘게 평가받는 상품"
      badges={[{ label: '상품 편향 표준편차', value: `${rt.item_bias_sd.toFixed(2)}점` }, { label: '사용자 편향 표준편차', value: `${rt.user_bias_sd.toFixed(2)}점` }]}
      help="상품 편향 = 누가 평가했는지(후한 사람·박한 사람)를 빼고 본 그 상품의 평균 대비 점수입니다. 평점이 3개 이상인 상품 중 위·아래 각 10개입니다. 평점이 적은 상품은 규제 때문에 0 쪽으로 당겨집니다. 사용자 편향의 퍼짐이 상품보다 크면 '누가 평가하나'가 '무엇을 평가하나'보다 점수에 더 크게 작용합니다.">
      <Plot height={Math.max(240, 40 + rows.length * 22)} data={[{
        type: 'bar', orientation: 'h', x: rows.map((x) => x.bias), y: rows.map((x) => x.item),
        marker: { color: rows.map((x) => (x.bias >= 0 ? C.model : C.bad)) }, customdata: rows.map((x) => x.n),
        hovertemplate: '%{y}<br>평균보다 %{x:+.2f}점 · 평점 %{customdata}개<extra></extra>',
      }]} layout={{ xaxis: { title: { text: '평균 대비 점수' }, zeroline: true }, yaxis: { automargin: true, type: 'category' }, showlegend: false, margin: { l: 10 } }} />
    </ChartCard>
  )
}
