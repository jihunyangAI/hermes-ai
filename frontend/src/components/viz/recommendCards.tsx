import { useState } from 'react'
import type { ReactElement } from 'react'
import type { Experiment } from '../../api'
import { fmt } from '../../api'
import { Plot } from '../../Plot'
import { ChartCard } from './ChartCard'
import type { Badge } from './ChartCard'
import { C } from './common'

// 추천시스템 결과 카드: K별 지표 곡선 · 사용자별 추천 · 인기 분포(롱테일) · 연관 규칙 · 비슷한 상품
const pct = (v: number) => `${(v * 100).toFixed(1)}%`

export function recommendCards(exp: Experiment): ReactElement[] {
  const r = exp.result!
  const rc = r.recommend!
  const m = r.metrics
  const vs = m.ndcg_vs_popularity
  const head: Badge[] = [{ label: `NDCG@${rc.k}`, value: fmt(m.ndcg_at_k, 3) }]
  if (vs != null) head.push({ label: '인기 기반 대비', value: `${vs >= 0 ? '+' : ''}${(vs * 100).toFixed(0)}%`, tone: vs > 0.1 ? 'good' : vs > 0 ? 'warn' : 'bad' })
  const cv = rc.curve
  const cards: ReactElement[] = [
    <ChartCard key="kcurve" section="summary" name="추천_개수별_성능" title="추천을 몇 개까지 보여 주면 얼마나 맞히나" badges={head}
      note={`${rc.split}. 정답 = 숨긴 구매 중 처음 산 상품.`}
      help="가로축 = 추천 목록 길이(상위 K개). 재현율 = 실제로 산 새 상품 중 목록에 든 비율(K가 클수록 오름), NDCG = 맞힌 상품이 목록 위쪽일수록 높게 친 점수. 점선은 모두에게 인기 상품을 추천한 기준선입니다 — 실선이 점선 위에 있어야 개인화의 의미가 있습니다.">
      <Plot height={300} data={[
        { type: 'scatter', mode: 'lines+markers', name: '재현율', x: cv.k, y: cv.recall, line: { color: C.model, width: 2.5 } },
        { type: 'scatter', mode: 'lines+markers', name: 'NDCG', x: cv.k, y: cv.ndcg, line: { color: C.actual, width: 2.5 } },
        ...(cv.baseline_recall ? [
          { type: 'scatter', mode: 'lines', name: '재현율 (인기 기반)', x: cv.k, y: cv.baseline_recall, line: { color: C.model, dash: 'dot', width: 1.5 } },
          { type: 'scatter', mode: 'lines', name: 'NDCG (인기 기반)', x: cv.k, y: cv.baseline_ndcg, line: { color: C.actual, dash: 'dot', width: 1.5 } },
        ] : []),
      ]} layout={{
        xaxis: { title: { text: '추천 개수 K' }, type: 'log', tickvals: cv.k, ticktext: cv.k.map(String) },
        yaxis: { title: { text: '점수' }, tickformat: '.0%', rangemode: 'tozero' },
        shapes: [{ type: 'line', xref: 'x', yref: 'paper', x0: rc.k, x1: rc.k, y0: 0, y1: 1, line: { color: C.muted, dash: 'dash', width: 1 } }],
        legend: { orientation: 'h', y: 1.12 },
      }} />
    </ChartCard>,
    <UserRecsCard key="users" section="summary" exp={exp} />,
    <ChartCard key="tail" section="diag" name="상품_인기_분포" title="추천이 인기 상품에만 몰리나 (롱테일)"
      badges={[{ label: '상위 20% 상품 점유', value: pct(rc.top20_share) }, { label: '커버리지', value: pct(m.coverage), tone: m.coverage >= 0.2 ? 'good' : m.coverage >= 0.05 ? 'warn' : 'bad' }]}
      help="상품을 많이 팔린 순서로 늘어놓고(가로축 = 순위), 산 사용자 수(회색)와 이 모델이 추천한 사용자 수(파랑)를 그렸습니다. 회색이 앞부분에서 급히 떨어지면 소수 인기 상품에 구매가 몰린 '롱테일'입니다. 파란 선이 뒤쪽 상품까지 이어질수록 다양한 상품을 추천합니다 (커버리지 = 한 번이라도 추천된 상품 비율). 세로축은 로그 눈금입니다.">
      <Plot height={280} data={[
        { type: 'scatter', mode: 'lines', name: '산 사용자 수', x: rc.popularity.map((_, i) => i + 1), y: rc.popularity.map((v) => Math.max(v, 0.8)), line: { color: C.train, width: 2 } },
        { type: 'scatter', mode: 'lines', name: '추천받은 사용자 수', x: rc.rec_counts.map((_, i) => i + 1), y: rc.rec_counts.map((v) => (v > 0 ? v : null)), line: { color: C.model, width: 2 } },
      ]} layout={{
        xaxis: { title: { text: '상품 순위 (많이 팔린 순 / 많이 추천된 순)' } }, yaxis: { title: { text: '사용자 수 (로그)' }, type: 'log' },
        legend: { orientation: 'h', y: 1.12 },
      }} />
    </ChartCard>,
  ]
  if (rc.rules?.length) cards.push(<RulesCard key="rules" section="explain" exp={exp} />)
  if (rc.similar?.length) cards.push(<SimilarCard key="sim" section="explain" exp={exp} />)
  return cards
}

/** 사용자 한 명을 골라 과거 구매 → 추천 목록(맞힌 상품 표시) → 실제로 산 새 상품을 나란히 본다 */
function UserRecsCard({ exp }: { exp: Experiment; section: string }) {
  const rc = exp.result!.recommend!
  const [i, setI] = useState(0)
  const ex = rc.examples[Math.min(i, rc.examples.length - 1)]
  if (!ex) return <></>
  const hits = ex.recs.filter((x) => x.hit).length
  return (
    <ChartCard ask={false} exportable={false} name="사용자별_추천" title="사용자 한 명에게 무엇을 추천했나"
      tools={
        <select value={i} onChange={(e) => setI(+e.target.value)} aria-label="사용자 선택">
          {rc.examples.map((x, k) => <option key={x.user} value={k}>사용자 {x.user} · {x.recs.filter((y) => y.hit).length}개 맞힘</option>)}
        </select>
      }
      badges={[{ label: `상위 ${rc.k}개 중 맞힘`, value: `${hits}개`, tone: hits ? 'good' : 'plain' }]}
      help="검증 사용자 중 무작위로 고른 최대 30명입니다. 왼쪽 = 학습 기간에 산 상품(최근 순, 최대 10개), 가운데 = 모델의 추천(✓ = 숨긴 구매에서 실제로 산 상품), 오른쪽 = 숨긴 구매 중 처음 산 상품(정답). 이미 산 상품은 추천에서 뺍니다.">
      <div className="rec-cols">
        <div><h5>과거 구매</h5><ol>{ex.history.map((h) => <li key={h}>{h}</li>)}</ol></div>
        <div><h5>추천 상위 {rc.k}개</h5><ol>{ex.recs.map((x) => <li key={x.item} className={x.hit ? 'hit' : ''}>{x.hit ? '✓ ' : ''}{x.item}</li>)}</ol></div>
        <div><h5>실제로 산 새 상품</h5><ul>{ex.truth.map((t) => <li key={t} className={ex.recs.some((x) => x.item === t) ? 'hit' : ''}>{t}</li>)}</ul></div>
      </div>
    </ChartCard>
  )
}

/** 연관 규칙: 향상도 상위 규칙 표 + 지지도·신뢰도 산점도 */
function RulesCard({ exp }: { exp: Experiment; section: string }) {
  const rc = exp.result!.recommend!
  const rules = rc.rules!
  const top = rules.slice(0, 25)
  const maxLift = Math.max(...rules.map((x) => x.lift))
  return (
    <ChartCard name="연관_규칙" title="무엇과 무엇이 함께 담기나 (연관 규칙)" wide
      badges={[{ label: '규칙 수', value: (rc.n_rules ?? rules.length).toLocaleString() }, { label: '가장 큰 향상도', value: `${maxLift.toFixed(1)}배` },
        ...(rc.rule_users != null ? [{ label: '규칙으로 추천받은 사용자', value: `${rc.rule_users} / ${exp.result!.metrics.n_eval_users}` }] : [])]}
      note={`장바구니 ${(rc.n_baskets ?? 0).toLocaleString()}개 기준 · 향상도 상위 ${top.length}개 규칙`}
      help="A → B: A를 담은 장바구니에 B도 담겼다. 지지도 = 둘을 함께 담은 장바구니 비율, 신뢰도 = A를 담은 장바구니 중 B도 담은 비율, 향상도 = 신뢰도 ÷ B를 담는 평소 비율 (1이면 관계 없음, 클수록 강한 짝). 함께 담긴 횟수가 적은 규칙은 우연일 수 있습니다. 점 그림의 오른쪽 위(자주 + 확실)가 진열·묶음 판매에 쓸 만한 규칙입니다.">
      <Plot height={260} data={[{
        type: 'scatter', mode: 'markers', name: '규칙', x: rules.map((x) => x.support), y: rules.map((x) => x.confidence),
        text: rules.map((x) => `${x.antecedent} → ${x.consequent}`),
        marker: { size: 8, color: rules.map((x) => x.lift), colorscale: 'Blues', reversescale: true, showscale: true, colorbar: { title: { text: '향상도' }, thickness: 10 }, line: { color: '#fff', width: 0.5 } },
        hovertemplate: '%{text}<br>지지도 %{x:.2%} · 신뢰도 %{y:.1%}<br>향상도 %{marker.color:.2f}<extra></extra>',
      }]} layout={{ xaxis: { title: { text: '지지도 (함께 담긴 장바구니 비율)' }, tickformat: '.1%' }, yaxis: { title: { text: '신뢰도' }, tickformat: '.0%' }, showlegend: false }} />
      <div className="tbl-wrap">
        <table className="tbl">
          <thead><tr><th>규칙 (A → B)</th><th>함께 담긴 장바구니</th><th>지지도</th><th>신뢰도</th><th>향상도</th></tr></thead>
          <tbody>{top.map((x) => (
            <tr key={`${x.antecedent}|${x.consequent}`}>
              <td>{x.antecedent} → <b>{x.consequent}</b></td><td>{x.count}</td><td>{pct(x.support)}</td><td>{pct(x.confidence)}</td><td>{fmt(x.lift, 3)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
    </ChartCard>
  )
}

/** 아이템 협업 필터링: 많이 팔린 상품마다 가장 비슷한 상품 */
function SimilarCard({ exp }: { exp: Experiment; section: string }) {
  const sim = exp.result!.recommend!.similar!
  return (
    <ChartCard ask={false} exportable={false} name="비슷한_상품" title="많이 팔린 상품과 가장 비슷한 상품"
      help={exp.algorithm_id === 'content_based'
        ? "유사도 = 두 상품 이름의 단어(TF-IDF) 코사인 유사도 (0~1, 드문 단어가 겹칠수록 큼). 구매 기록이 아니라 이름만 보므로 같은 시리즈·같은 색 상품이 주로 나옵니다. 이 상품을 산 사용자에게 오른쪽 상품들이 추천됩니다."
        : exp.algorithm_id === 'hybrid'
        ? "유사도 = (1 − 이름 비중) × 함께 산 사용자 기준 코사인 + 이름 비중 × 이름 단어(TF-IDF) 코사인. 이 상품을 산 사용자에게 오른쪽 상품들이 추천됩니다."
        : exp.algorithm_id === 'ease'
        ? "값 = EASE가 배운 상품 사이 가중치 (이 상품을 샀다는 사실이 오른쪽 상품 점수를 얼마나 올리는지, 0~1 범위가 아니며 음수도 있음). 이 상품을 산 사용자에게 오른쪽 상품들이 추천됩니다."
        : exp.algorithm_id === 'rp3beta'
        ? "값 = 이 상품에서 출발해 '이 상품을 산 사람 → 그 사람이 산 상품'으로 두 걸음 갔을 때 도착할 확률을 도착 상품 인기로 나눈 값 (크기만 비교). 이 상품을 산 사용자에게 오른쪽 상품들이 추천됩니다."
        : "유사도 = 두 상품을 함께 산 사용자 수 ÷ 각 상품 구매자 수의 기하평균 (코사인 유사도, 0~1). 이 상품을 산 사용자에게 오른쪽 상품들이 추천됩니다 — '함께 보면 좋은 상품' 목록으로도 쓸 수 있습니다."}>
      <div className="tbl-wrap">
        <table className="tbl">
          <thead><tr><th>많이 팔린 상품</th><th>비슷한 상품 (유사도)</th></tr></thead>
          <tbody>{sim.map((s) => (
            <tr key={s.item}>
              <td>{s.item}</td>
              <td className="left">{s.neighbors.map((n) => `${n.item} (${n.sim.toFixed(2)})`).join(' · ')}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
    </ChartCard>
  )
}
