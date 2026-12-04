import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import type { ReactElement } from 'react'
import type { Experiment } from '../../api'
import { fmt } from '../../api'
import { PALETTE, Plot } from '../../Plot'
import { ChartCard } from './ChartCard'
import type { Section } from './ChartCard'
import { C, pdpPick } from './common'

// ---------------------------------------------------------------- 4단계 심화 진단 ('심화 진단'을 켜고 실행한 실험만)

const SCORE_LABEL: Record<string, string> = { accuracy: '정확도', r2: 'R²' }

function PermCard({ exp }: { exp: Experiment; section: Section }) {
  const ex = exp.result!.explain!
  const rows = [...ex.permutation].reverse()
  const sl = SCORE_LABEL[ex.scoring] ?? ex.scoring
  const noise = ex.permutation.filter((p) => p.mean - 2 * p.std <= 0).length
  return (
    <ChartCard name="순열_중요도" title={`변수를 섞으면 ${sl}가 얼마나 떨어지나 (순열 중요도)`}
      badges={[{ label: '우연과 구별 안 되는 변수', value: `${noise}/${ex.permutation.length}`, tone: noise > ex.permutation.length / 2 ? 'warn' : 'plain' }]}
      help={`테스트 데이터에서 한 변수의 값만 무작위로 섞어 그 변수의 정보를 없앤 뒤 ${sl}가 얼마나 떨어지는지 5번 재서 평균(막대)과 흔들림(가는 선, 표준편차)을 그렸습니다. 모델 내장 중요도와 달리 '테스트 성능에 실제로 기여하는 정도'이고, 원래 열 단위입니다(범주형도 한 막대). 0 근처이거나 오차 막대가 0에 걸치면 그 변수를 빼도 성능이 거의 같습니다. 서로 비슷한 변수가 있으면 하나를 섞어도 다른 하나가 대신해 둘 다 작게 나올 수 있습니다. 막대를 누르면 아래 부분의존도가 그 변수로 바뀝니다.`}>
      <Plot height={Math.max(200, 50 + rows.length * 22)} onPoint={(pt) => pdpPick.set(`${exp.id}:${String(pt.y)}`)} data={[{
        type: 'bar', orientation: 'h', name: '순열 중요도', y: rows.map((r) => r.feature), x: rows.map((r) => r.mean),
        error_x: { type: 'data', array: rows.map((r) => r.std), color: C.ink, thickness: 1.2, width: 3 },
        marker: { color: rows.map((r) => (r.mean - 2 * r.std > 0 ? C.model : C.faint)) },
        hovertemplate: `%{y}<br>${sl} 감소 %{x:.4f}<extra></extra>`,
      }]} layout={{ margin: { l: 10, r: 16, t: 10, b: 40 }, yaxis: { automargin: true, type: 'category' }, xaxis: { title: { text: `${sl} 감소량` }, zeroline: true, zerolinecolor: C.ink } }} />
    </ChartCard>
  )
}

function PdpCard({ exp }: { exp: Experiment; section: Section }) {
  const ex = exp.result!.explain!
  const pdps = ex.pdp
  const [f, setF] = useState(pdps[0].feature)
  const picked = useSyncExternalStore(pdpPick.sub, pdpPick.get)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    // 중요도 막대 클릭: '실험:변수' — 원-핫 이름(sex_male)도 원래 열(sex)로 맞춘다
    const pre = `${exp.id}:`
    if (!picked?.startsWith(pre)) return
    const name = picked.slice(pre.length)
    pdpPick.set(null) // 한 번 쓰고 비움 — 다시 마운트돼도 스크롤하지 않고, 같은 막대를 또 눌러도 동작
    const hit = pdps.find((d) => d.feature === name) ?? pdps.find((d) => d.categorical && name.startsWith(`${d.feature}_`))
    if (hit) { setF(hit.feature); ref.current?.scrollIntoView({ behavior: 'smooth', block: 'center' }) }
  }, [picked, pdps, exp.id])
  const d = pdps.find((v) => v.feature === f) ?? pdps[0]
  let data: Record<string, unknown>[]
  if (d.by_class) {
    data = Object.entries(d.by_class).map(([k, ys], i) => ({ type: 'scatter', mode: d.categorical ? 'markers+lines' : 'lines', name: k, x: d.grid, y: ys, line: { color: PALETTE[i % PALETTE.length], width: 2.2 } }))
  } else if (d.categorical) {
    data = [{ type: 'bar', name: '평균 예측', x: d.grid, y: d.average, marker: { color: C.model }, hovertemplate: `%{x}: %{y:.4g}<extra></extra>` }]
  } else {
    data = [
      ...(d.ice ?? []).map((ys, i) => ({ type: 'scatter', mode: 'lines', name: 'ICE', x: d.grid, y: ys, line: { color: 'rgba(104,112,137,0.22)', width: 1 }, hoverinfo: 'skip', showlegend: i === 0, legendgroup: 'ice' })),
      { type: 'scatter', mode: 'lines', name: '평균 (PDP)', x: d.grid, y: d.average, line: { color: C.model, width: 3.5 }, hovertemplate: `${d.feature} %{x:.4g}<br>평균 예측 %{y:.4g}<extra></extra>` },
    ]
  }
  const avg = d.average ?? []
  const range = avg.length ? Math.max(...avg) - Math.min(...avg) : null
  return (
    <div ref={ref} className="card-anchor">
      <ChartCard wide name={`부분의존도_${d.feature}`} title={`${d.feature} 값이 바뀌면 예측이 어떻게 바뀌나 (부분의존도 + ICE)`}
        badges={range != null ? [{ label: '평균 예측 변화 폭', value: fmt(range, 3) }] : undefined}
        tools={<select value={d.feature} onChange={(e) => setF(e.target.value)} aria-label="변수">{pdps.map((v) => <option key={v.feature}>{v.feature}</option>)}</select>}
        note="순열 중요도 상위 3개 변수입니다. 테스트 행 최대 300개로 계산했고, 가는 선은 그중 40행입니다."
        help={`다른 변수는 그대로 둔 채 ${d.feature} 값만 바꿔 가며 예측(${d.label})을 다시 계산했습니다. 굵은 선(PDP) = 평균적인 효과, 가는 회색 선(ICE) = 행 하나하나의 반응입니다. 굵은 선이 평평하면 이 변수는 예측에 거의 영향이 없고, 가는 선들이 서로 다른 모양으로 갈라지면 다른 변수와 함께 작용(상호작용)하는 것입니다. 관측이 드문 값 구간의 곡선은 덜 믿을 만합니다. 인과 효과가 아니라 '모델이 배운 관계'입니다.`}>
        <Plot height={320} data={data} layout={{
          xaxis: { title: { text: d.feature }, ...(d.categorical ? { type: 'category' } : {}) },
          yaxis: { title: { text: d.label } }, legend: { orientation: 'h', y: 1.1 },
        }} />
      </ChartCard>
    </div>
  )
}

function LearningSizeCard({ exp }: { exp: Experiment; section: Section }) {
  const ex = exp.result!.explain!
  const lc = ex.learning_curve!
  const sl = SCORE_LABEL[ex.scoring] ?? ex.scoring
  const band = (m: number[], s: number[], color: string, name: string) => ({
    type: 'scatter', mode: 'lines', name, x: [...lc.sizes, ...[...lc.sizes].reverse()], y: [...m.map((v, i) => v + s[i]), ...m.map((v, i) => v - s[i]).reverse()],
    fill: 'toself', fillcolor: color, line: { width: 0 }, hoverinfo: 'skip', showlegend: false,
  })
  const n = lc.valid_mean.length
  const gain = n >= 2 ? lc.valid_mean[n - 1] - lc.valid_mean[n - 2] : 0
  const gap = lc.train_mean[n - 1] - lc.valid_mean[n - 1]
  const [verdict, vtone] = gain > 0.01 ? ['데이터를 더 모으면 나아질 가능성', 'good'] as const
    : gap > 0.1 ? ['과적합 — 규제·단순한 모델 고려', 'warn'] as const : ['데이터를 늘려도 큰 변화 없음', 'plain'] as const
  return (
    <ChartCard name="데이터크기_학습곡선" title="데이터를 더 모으면 나아질까 (데이터 크기별 학습 곡선)"
      badges={[{ label: '마지막 구간 검증 향상', value: `${gain >= 0 ? '+' : ''}${fmt(gain, 3)}`, tone: gain > 0.01 ? 'good' : 'plain' }, { label: '판단', value: verdict, tone: vtone }]}
      help={`학습 데이터의 10% ~ 100%만 써서 모델을 다시 학습하고, 3겹 교차검증으로 학습 점수(회색)와 검증 점수(파랑)를 쟀습니다(${sl}, 띠 = ±표준편차). 검증 곡선이 끝까지 오르는 중이면 데이터를 더 모으면 성능이 나아질 가능성이 큽니다. 두 곡선이 높은 곳에서 붙었으면 충분히 배운 것이고, 낮은 곳에서 붙었으면 모델이 너무 단순한 것(더 유연한 모델·변수 추가), 멀리 떨어져 있으면 과적합입니다.`}>
      <Plot height={300} data={[
        band(lc.train_mean, lc.train_std, 'rgba(104,112,137,0.15)', '학습 범위'),
        band(lc.valid_mean, lc.valid_std, 'rgba(52,81,209,0.15)', '검증 범위'),
        { type: 'scatter', mode: 'lines+markers', name: '학습 점수', x: lc.sizes, y: lc.train_mean, line: { color: C.train, width: 2, dash: 'dot' }, hovertemplate: '%{x}행<br>학습 %{y:.4f}<extra></extra>' },
        { type: 'scatter', mode: 'lines+markers', name: '검증 점수', x: lc.sizes, y: lc.valid_mean, line: { color: C.model, width: 2.5 }, hovertemplate: '%{x}행<br>검증 %{y:.4f}<extra></extra>' },
      ]} layout={{ xaxis: { title: { text: '학습에 쓴 행 수' } }, yaxis: { title: { text: sl } }, legend: { orientation: 'h', y: 1.1 } }} />
    </ChartCard>
  )
}

export function explainCards(exp: Experiment): ReactElement[] {
  const ex = exp.result?.explain
  if (!ex) return []
  const out: ReactElement[] = []
  if (ex.permutation?.length) out.push(<PermCard key="perm" section="explain" exp={exp} />)
  if (ex.pdp?.length) out.push(<PdpCard key="pdp" section="explain" exp={exp} />)
  if (ex.learning_curve) out.push(<LearningSizeCard key="lsize" section="diag" exp={exp} />)
  return out
}
