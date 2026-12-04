import { useState } from 'react'
import type { DatasetPayload } from '../../api'
import { fmt } from '../../api'
import { PALETTE, Plot } from '../../Plot'
import { ChartCard } from './ChartCard'
import { C, DIVERGING, Empty } from './common'

type Col = DatasetPayload['profile']['columns'][number]

export function DataViz({ payload, target }: { payload: DatasetPayload | null; target: string }) {
  const cols = payload?.profile.columns ?? []
  const [picked, setPicked] = useState<string>('')
  const colName = picked && cols.some((c) => c.name === picked) ? picked : target
  if (!payload) return <Empty text="데이터를 불러오면 분포·상관관계·결측치를 바로 볼 수 있습니다." />

  const col = cols.find((c) => c.name === colName)
  const tcol = cols.find((c) => c.name === target)
  const missing = cols.filter((c) => c.missing > 0)
  const corr = payload.profile.correlation

  return (
    <div className="viz-grid">
      <ChartCard
        title="이 변수는 어떻게 퍼져 있나" name={`분포_${colName}`}
        tools={(
          <select value={colName} onChange={(e) => setPicked(e.target.value)} aria-label="변수 고르기">
            {cols.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
          </select>
        )}
        note={col?.stats && (
          <span className="stat-row">
            {(['mean', 'std', 'min', 'median', 'max'] as const).map((k) => (
              <span key={k}><em>{{ mean: '평균', std: '표준편차', min: '최소', median: '중앙값', max: '최대' }[k]}</em>{fmt(col.stats![k], 3)}</span>
            ))}
          </span>
        )}
        help="수치형은 히스토그램(값 구간별 행 수), 범주형은 많이 나온 값 순서의 막대입니다. 한쪽으로 길게 늘어진 꼬리는 로그 변환을 고려할 신호입니다."
      >
        {col && <Distribution col={col} />}
      </ChartCard>
      {tcol && tcol.name !== colName && (
        <ChartCard title={`타겟 ${tcol.name}은 어떻게 퍼져 있나`} name={`타겟분포_${tcol.name}`}
          help="분류라면 클래스가 한쪽에 몰려 있는지(불균형), 회귀라면 극단값이 있는지 확인하세요.">
          <Distribution col={tcol} />
        </ChartCard>
      )}
      {corr && (
        <ChartCard wide title="수치형 변수끼리 얼마나 함께 움직이나" name="상관_히트맵"
          help="파랑 = 함께 커짐(양의 상관), 빨강 = 하나가 커지면 다른 하나는 작아짐. |r|이 0.8을 넘는 쌍은 거의 같은 정보라 하나만 써도 됩니다.">
          <Plot
            height={Math.min(520, 120 + corr.columns.length * 26)}
            data={[{
              type: 'heatmap', z: corr.matrix, x: corr.columns, y: corr.columns, zmin: -1, zmax: 1, name: '상관계수',
              colorscale: DIVERGING,
              text: corr.matrix.map((r) => r.map((v) => fmt(v, 2))), texttemplate: corr.columns.length <= 12 ? '%{text}' : '',
              hovertemplate: '%{y} × %{x}<br>r = %{z:.3f}<extra></extra>',
            }]}
            layout={{ margin: { l: 110, r: 16, t: 16, b: 90 }, yaxis: { autorange: 'reversed' } }}
          />
        </ChartCard>
      )}
      <ChartCard title="비어 있는 값은 어디에 있나" name="결측치"
        badges={[{ label: '결측 있는 열', value: `${missing.length}개`, tone: missing.length ? 'warn' : 'good' }]}
        help="결측 비율이 높은 열은 대체값이 결과를 좌우할 수 있습니다. 50%를 넘으면 열을 빼는 것도 고려하세요.">
        {missing.length === 0 ? <Empty text="결측치가 없습니다 ✓" /> : (
          <Plot
            height={Math.max(160, 60 + missing.length * 26)}
            data={[{
              type: 'bar', orientation: 'h', y: missing.map((c) => c.name), name: '결측 비율(%)',
              x: missing.map((c) => (c.missing / payload.profile.n_rows) * 100),
              marker: { color: C.actual }, hovertemplate: '%{y}: %{x:.1f}%<extra></extra>',
            }]}
            layout={{ xaxis: { title: { text: '결측 비율 (%)' }, range: [0, 100] }, margin: { l: 100, r: 16, t: 10, b: 44 } }}
          />
        )}
      </ChartCard>
    </div>
  )
}

export function Distribution({ col, height = 230 }: { col: Col; height?: number }) {
  if (col.hist) {
    const { counts, edges } = col.hist
    const mids = counts.map((_, i) => (edges[i] + edges[i + 1]) / 2)
    return (
      <Plot height={height} data={[{ type: 'bar', name: col.name, x: mids, y: counts, width: edges[1] - edges[0], marker: { color: PALETTE[0], line: { color: '#fff', width: 1 } }, hovertemplate: '%{x:.3g}: %{y}<extra></extra>' }]}
        layout={{ bargap: 0, margin: { l: 44, r: 10, t: 10, b: 36 } }} />
    )
  }
  const top = col.top ?? []
  return (
    <Plot height={height} data={[{ type: 'bar', name: col.name, x: top.map((t) => t.value), y: top.map((t) => t.count), marker: { color: PALETTE[1] }, hovertemplate: '%{x}: %{y}<extra></extra>' }]}
      layout={{ margin: { l: 44, r: 10, t: 10, b: 50 }, xaxis: { type: 'category' } }} />
  )
}
