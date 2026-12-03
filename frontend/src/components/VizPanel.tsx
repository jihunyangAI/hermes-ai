import { useMemo, useState } from 'react'
import type { DatasetPayload, Experiment, ExperimentSummary } from '../api'
import { METRIC_LABEL, PRIMARY_METRIC, fmt } from '../api'
import { PALETTE, Plot } from '../Plot'

type Tab = 'data' | 'model' | 'compare'

interface Props {
  payload: DatasetPayload | null
  target: string
  experiment: Experiment | null
  history: ExperimentSummary[]
  algoName: (id: string) => string
  tab: Tab
  onTab: (t: Tab) => void
  onPick: (id: number) => void
}

export function VizPanel(p: Props) {
  return (
    <section className="panel viz-panel">
      <header className="panel-head">
        <span className="step">◆</span>
        <h2>시각화</h2>
        <div className="tabs small">
          <button className={p.tab === 'data' ? 'on' : ''} onClick={() => p.onTab('data')}>데이터 탐색</button>
          <button className={p.tab === 'model' ? 'on' : ''} onClick={() => p.onTab('model')} disabled={!p.experiment}>모델 결과</button>
          <button className={p.tab === 'compare' ? 'on' : ''} onClick={() => p.onTab('compare')} disabled={p.history.length === 0}>실험 비교</button>
        </div>
      </header>
      <div className="viz-body">
        {p.tab === 'data' && <DataViz payload={p.payload} target={p.target} />}
        {p.tab === 'model' && p.experiment && <ModelViz exp={p.experiment} />}
        {p.tab === 'compare' && <CompareViz history={p.history} target={p.target} algoName={p.algoName} onPick={p.onPick} current={p.experiment?.id} />}
      </div>
    </section>
  )
}

// ---------------------------------------------------------------- 데이터 탐색
function DataViz({ payload, target }: { payload: DatasetPayload | null; target: string }) {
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
      <div className="card">
        <div className="card-head">
          <h3>변수 분포</h3>
          <select value={colName} onChange={(e) => setPicked(e.target.value)}>
            {cols.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
          </select>
        </div>
        {col && <Distribution col={col} />}
        {col?.stats && (
          <div className="stat-row">
            {(['mean', 'std', 'min', 'median', 'max'] as const).map((k) => (
              <span key={k}><em>{{ mean: '평균', std: '표준편차', min: '최소', median: '중앙값', max: '최대' }[k]}</em>{fmt(col.stats![k], 3)}</span>
            ))}
          </div>
        )}
      </div>
      {tcol && tcol.name !== colName && (
        <div className="card">
          <div className="card-head"><h3>타겟 분포 · {tcol.name}</h3></div>
          <Distribution col={tcol} />
        </div>
      )}
      {corr && (
        <div className="card wide">
          <div className="card-head"><h3>상관 히트맵 (수치형)</h3></div>
          <Plot
            height={Math.min(520, 120 + corr.columns.length * 26)}
            data={[{
              type: 'heatmap', z: corr.matrix, x: corr.columns, y: corr.columns, zmin: -1, zmax: 1,
              colorscale: [[0, '#d1495b'], [0.5, '#f7f7f9'], [1, '#3d5afe']],
              text: corr.matrix.map((r) => r.map((v) => fmt(v, 2))), texttemplate: corr.columns.length <= 12 ? '%{text}' : '',
              hovertemplate: '%{y} × %{x}<br>r = %{z:.3f}<extra></extra>',
            }]}
            layout={{ margin: { l: 110, r: 16, t: 16, b: 90 }, yaxis: { autorange: 'reversed' } }}
          />
        </div>
      )}
      <div className="card">
        <div className="card-head"><h3>결측치</h3></div>
        {missing.length === 0 ? <Empty text="결측치가 없습니다 ✓" /> : (
          <Plot
            height={Math.max(160, 60 + missing.length * 26)}
            data={[{
              type: 'bar', orientation: 'h', y: missing.map((c) => c.name),
              x: missing.map((c) => (c.missing / payload.profile.n_rows) * 100),
              marker: { color: '#e8a33d' }, hovertemplate: '%{y}: %{x:.1f}%<extra></extra>',
            }]}
            layout={{ xaxis: { title: { text: '결측 비율 (%)' }, range: [0, 100] }, margin: { l: 100, r: 16, t: 10, b: 44 } }}
          />
        )}
      </div>
    </div>
  )
}

function Distribution({ col }: { col: DatasetPayload['profile']['columns'][number] }) {
  if (col.hist) {
    const { counts, edges } = col.hist
    const mids = counts.map((_, i) => (edges[i] + edges[i + 1]) / 2)
    return (
      <Plot height={230} data={[{ type: 'bar', x: mids, y: counts, width: edges[1] - edges[0], marker: { color: PALETTE[0], line: { color: '#fff', width: 1 } }, hovertemplate: '%{x:.3g}: %{y}<extra></extra>' }]}
        layout={{ bargap: 0, margin: { l: 44, r: 10, t: 10, b: 36 } }} />
    )
  }
  const top = col.top ?? []
  return (
    <Plot height={230} data={[{ type: 'bar', x: top.map((t) => t.value), y: top.map((t) => t.count), marker: { color: PALETTE[1] }, hovertemplate: '%{x}: %{y}<extra></extra>' }]}
      layout={{ margin: { l: 44, r: 10, t: 10, b: 50 }, xaxis: { type: 'category' } }} />
  )
}

// ---------------------------------------------------------------- 모델 결과
function ModelViz({ exp }: { exp: Experiment }) {
  const r = exp.result
  if (exp.status !== 'success' || !r) return <Empty text="실행이 실패해 그릴 결과가 없습니다. 결과 패널의 로그를 확인하세요." />
  const pl = r.plots
  const cards: React.ReactNode[] = []

  if (pl.confusion_matrix) {
    const { labels, matrix } = pl.confusion_matrix
    cards.push(
      <div className="card" key="cm">
        <div className="card-head"><h3>혼동행렬 (테스트)</h3></div>
        <Plot height={290} data={[{
          type: 'heatmap', z: matrix, x: labels.map((l) => `예측 ${l}`), y: labels.map((l) => `실제 ${l}`),
          colorscale: [[0, '#f3f4fb'], [1, '#3d5afe']], showscale: false,
          text: matrix, texttemplate: '%{text}', hovertemplate: '%{y} / %{x}: %{z}<extra></extra>',
        }]} layout={{ yaxis: { autorange: 'reversed', type: 'category' }, xaxis: { type: 'category' }, margin: { l: 90, r: 10, t: 10, b: 50 } }} />
      </div>,
    )
  }
  if (pl.roc_curve) {
    const roc = pl.roc_curve
    cards.push(
      <div className="card" key="roc">
        <div className="card-head"><h3>ROC 곡선 · AUC {fmt(roc.auc, 3)}</h3></div>
        <Plot height={290} data={[
          { type: 'scatter', mode: 'lines', x: roc.fpr, y: roc.tpr, name: `양성 = ${roc.positive_class}`, line: { color: PALETTE[0], width: 2.5 }, fill: 'tozeroy', fillcolor: 'rgba(61,90,254,0.08)' },
          { type: 'scatter', mode: 'lines', x: [0, 1], y: [0, 1], name: '무작위', line: { dash: 'dash', color: '#9aa0b4' } },
        ]} layout={{ xaxis: { title: { text: '거짓 양성 비율' }, range: [0, 1] }, yaxis: { title: { text: '참 양성 비율' }, range: [0, 1.02] } }} />
      </div>,
    )
  }
  if (pl.actual_vs_pred) {
    const { actual, predicted } = pl.actual_vs_pred
    const lo = Math.min(...actual, ...predicted), hi = Math.max(...actual, ...predicted)
    cards.push(
      <div className="card" key="avp">
        <div className="card-head"><h3>실제값 vs 예측값</h3></div>
        <Plot height={290} data={[
          { type: 'scattergl', mode: 'markers', x: actual, y: predicted, marker: { size: 5, color: PALETTE[0], opacity: 0.45 }, name: '테스트', hovertemplate: '실제 %{x:.3g}<br>예측 %{y:.3g}<extra></extra>' },
          { type: 'scatter', mode: 'lines', x: [lo, hi], y: [lo, hi], line: { dash: 'dash', color: PALETTE[3] }, name: '완벽한 예측' },
        ]} layout={{ xaxis: { title: { text: '실제값' } }, yaxis: { title: { text: '예측값' } } }} />
      </div>,
    )
  }
  if (pl.residuals) {
    cards.push(
      <div className="card" key="res">
        <div className="card-head"><h3>잔차 플롯</h3></div>
        <Plot height={290} data={[
          { type: 'scattergl', mode: 'markers', x: pl.residuals.predicted, y: pl.residuals.residual, marker: { size: 5, color: PALETTE[2], opacity: 0.45 }, hovertemplate: '예측 %{x:.3g}<br>잔차 %{y:.3g}<extra></extra>' },
        ]} layout={{ xaxis: { title: { text: '예측값' } }, yaxis: { title: { text: '잔차 (실제 − 예측)' }, zeroline: true, zerolinecolor: PALETTE[3] }, showlegend: false }} />
      </div>,
    )
  }
  if (pl.loss_curve) {
    const lc = pl.loss_curve
    const ep = lc.loss.map((_, i) => i + 1)
    cards.push(
      <div className="card" key="loss">
        <div className="card-head"><h3>학습 곡선 · {lc.loss.length} 에포크</h3></div>
        <Plot height={290} data={[
          { type: 'scatter', mode: 'lines', x: ep, y: lc.loss, name: '학습 손실', line: { color: PALETTE[0], width: 2.5 }, hovertemplate: '에포크 %{x}<br>손실 %{y:.4f}<extra></extra>' },
          ...(lc.val_score ? [{ type: 'scatter' as const, mode: 'lines' as const, x: ep, y: lc.val_score, name: `검증 ${lc.val_metric}`, yaxis: 'y2', line: { color: PALETTE[2], width: 2, dash: 'dot' as const }, hovertemplate: '에포크 %{x}<br>검증 %{y:.4f}<extra></extra>' }] : []),
        ]} layout={{
          xaxis: { title: { text: '에포크 (반복)' } }, yaxis: { title: { text: '손실' } },
          ...(lc.val_score ? { yaxis2: { title: { text: `검증 ${lc.val_metric}` }, overlaying: 'y', side: 'right' } } : {}),
          legend: { orientation: 'h', y: 1.12 },
        }} />
        <p className="muted">손실이 계속 내려가는 중에 끝났다면 반복 수를 늘려 보세요. 검증 점수가 꺾이면 과적합이 시작된 것입니다.</p>
      </div>,
    )
  }
  if (r.feature_importance?.length) {
    const fi = [...r.feature_importance].slice(0, 15).reverse()
    cards.push(
      <div className="card" key="fi">
        <div className="card-head"><h3>변수 중요도</h3></div>
        <Plot height={Math.max(200, 50 + fi.length * 22)} data={[{ type: 'bar', orientation: 'h', y: fi.map((f) => f.feature), x: fi.map((f) => f.value), marker: { color: PALETTE[0] }, hovertemplate: '%{y}: %{x:.4f}<extra></extra>' }]}
          layout={{ margin: { l: 120, r: 16, t: 10, b: 36 } }} />
      </div>,
    )
  }
  if (r.coefficients?.length) {
    const cs = r.coefficients.filter((c) => c.term !== 'const').slice(0, 25).reverse()
    cards.push(
      <div className="card" key="coef">
        <div className="card-head"><h3>계수와 95% 신뢰구간</h3></div>
        <Plot height={Math.max(200, 60 + cs.length * 24)} data={[{
          type: 'scatter', mode: 'markers', y: cs.map((c) => c.term), x: cs.map((c) => c.coef),
          error_x: { type: 'data', symmetric: false, array: cs.map((c) => c.ci_high - c.coef), arrayminus: cs.map((c) => c.coef - c.ci_low), color: '#9aa0b4' },
          marker: { size: 9, color: cs.map((c) => (c.p_value != null && c.p_value < 0.05 ? PALETTE[0] : '#b8bccb')) },
          hovertemplate: '%{y}<br>계수 %{x:.4g}<extra></extra>',
        }]} layout={{ margin: { l: 120, r: 16, t: 10, b: 36 }, xaxis: { zeroline: true, zerolinecolor: PALETTE[3] }, showlegend: false }} />
        <p className="muted">파란 점 = p &lt; 0.05 (유의), 회색 = 유의하지 않음</p>
      </div>,
    )
  }
  if (pl.groups && r.test) {
    const t = r.test
    cards.push(
      <div className="card wide" key="grp">
        <div className="card-head"><h3>그룹별 분포 · p = {fmt(r.metrics.p_value)}</h3></div>
        <Plot height={300} data={Object.entries(pl.groups).map(([g, v], i) => ({
          type: 'box', y: v, name: `${exp.group_col} = ${g}`, boxpoints: 'all', jitter: 0.4, pointpos: 0,
          marker: { color: PALETTE[i], size: 5, opacity: 0.6 }, boxmean: true,
        }))} layout={{ yaxis: { title: { text: exp.target } }, showlegend: false }} />
        <p className="muted">상자 안 점선 = 평균. {t.reject ? (t.method === 'mannwhitney' ? '두 그룹 값의 크기(순위) 차이가 유의합니다.' : t.groups.length > 2 ? '그룹 평균 사이에 유의한 차이가 있습니다.' : '두 그룹의 평균 차이가 유의합니다.') : '유의한 차이가 없습니다.'}</p>
      </div>,
    )
  }
  return <div className="viz-grid">{cards}</div>
}

// ---------------------------------------------------------------- 실험 비교
function CompareViz({ history, target, algoName, onPick, current }: {
  history: ExperimentSummary[]; target: string; algoName: (id: string) => string; onPick: (id: number) => void; current?: number
}) {
  const rows = useMemo(() => {
    const ok = history.filter((h) => h.status === 'success' && h.target === target && h.metrics)
    const task = ok.find((h) => h.id === current)?.task ?? ok[0]?.task
    return ok.filter((h) => h.task === task).slice(0, 20).reverse()
  }, [history, target, current])
  if (rows.length === 0) return <Empty text="같은 타겟으로 성공한 실험이 쌓이면 여기서 비교합니다." />
  const task = rows[rows.length - 1].task
  const metricKeys = Object.keys(rows[rows.length - 1].metrics ?? {}).filter((k) => task !== 'test' || k === 'p_value')
  const primary = PRIMARY_METRIC[task]
  // 같은 알고리즘을 여러 번 돌려도 구분되도록 번호와 실행 날짜를 함께 표시
  const labels = rows.map((h) => `#${h.id} ${algoName(h.algorithm_id).replace(/ \(.*\)$/, '')} · ${runDate(h.created_at, true)}`)
  return (
    <div className="viz-grid">
      <div className="card wide">
        <div className="card-head"><h3>실험별 성능 · 타겟 {target}</h3></div>
        <Plot height={380} data={metricKeys.filter((k) => k !== 'rmse' && k !== 'mae').map((k, i) => ({
          type: 'bar', name: METRIC_LABEL[k] ?? k, x: labels, y: rows.map((h) => h.metrics?.[k] ?? null),
          marker: { color: PALETTE[i], line: { width: rows.map((h) => (h.id === current ? 2 : 0)), color: '#1b1f3b' } },
          hovertemplate: '%{x}<br>%{fullData.name}: %{y:.4f}<extra></extra>',
        }))} layout={{ barmode: 'group', xaxis: { type: 'category', tickangle: -35, automargin: true, tickfont: { size: 10.5 } } }} />
      </div>
      <div className="card wide">
        <table className="tbl">
          <thead><tr><th>실험</th><th>실행 날짜</th><th>알고리즘</th>{metricKeys.map((k) => <th key={k}>{METRIC_LABEL[k] ?? k}</th>)}<th>시간</th></tr></thead>
          <tbody>
            {[...rows].reverse().map((h) => (
              <tr key={h.id} className={h.id === current ? 'cur' : ''} onClick={() => onPick(h.id)}>
                <td>#{h.id}</td><td className="date">{runDate(h.created_at)}</td><td>{algoName(h.algorithm_id)}</td>
                {metricKeys.map((k) => <td key={k} className={k === primary ? 'pm' : ''}>{fmt(h.metrics?.[k])}</td>)}
                <td>{h.runtime_sec}s</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted">행을 클릭하면 그 실험의 결과·설정을 불러옵니다.</p>
      </div>
    </div>
  )
}

/** '2026-12-03T21:48:16' → '2026-12-03 21:48' (short: '12/03 21:48') */
function runDate(iso: string, short = false): string {
  const [d, t = ''] = iso.split('T')
  const hm = t.slice(0, 5)
  return short ? `${d.slice(5).replace('-', '/')} ${hm}` : `${d} ${hm}`
}

function Empty({ text }: { text: string }) {
  return <div className="empty">{text}</div>
}
