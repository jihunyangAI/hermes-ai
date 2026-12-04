import { useMemo, useState } from 'react'
import type { DatasetPayload, Experiment, ExperimentSummary, Task } from '../api'
import { METRIC_LABEL, PRIMARY_METRIC, TASK_LABEL, fmt, isUnsupervised } from '../api'
import { PALETTE, Plot } from '../Plot'

type Tab = 'data' | 'model' | 'compare'

interface Props {
  payload: DatasetPayload | null
  target: string
  task: Task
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
        {p.tab === 'compare' && <CompareViz history={p.history} target={p.target} task={p.task} algoName={p.algoName} onPick={p.onPick} current={p.experiment?.id} />}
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
  const pl = r.plots ?? {}
  const cards: React.ReactNode[] = []

  if (r.selection) cards.push(...selectionCards(exp))
  if (r.forecast) cards.push(...forecastCards(exp))
  if (r.survival) cards.push(...survivalCards(exp))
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
  if (r.feature_importance?.length && !r.selection) {
    const fi = [...r.feature_importance].slice(0, 15).reverse()
    cards.push(
      <div className="card" key="fi">
        <div className="card-head"><h3>변수 중요도</h3></div>
        <Plot height={Math.max(200, 50 + fi.length * 22)} data={[{ type: 'bar', orientation: 'h', y: fi.map((f) => f.feature), x: fi.map((f) => f.value), marker: { color: PALETTE[0] }, hovertemplate: '%{y}: %{x:.4f}<extra></extra>' }]}
          layout={{ margin: { l: 120, r: 16, t: 10, b: 36 } }} />
      </div>,
    )
  }
  if (!r.survival && r.coefficients?.length && r.coefficients.every((c) => c.ci_low != null && c.ci_high != null)) {
    const cs = r.coefficients.filter((c) => c.term !== 'const').slice(0, 25).reverse()
    cards.push(
      <div className="card" key="coef">
        <div className="card-head"><h3>계수와 95% 신뢰구간</h3></div>
        <Plot height={Math.max(200, 60 + cs.length * 24)} data={[{
          type: 'scatter', mode: 'markers', y: cs.map((c) => c.term), x: cs.map((c) => c.coef),
          error_x: { type: 'data', symmetric: false, array: cs.map((c) => c.ci_high! - c.coef), arrayminus: cs.map((c) => c.coef - c.ci_low!), color: '#9aa0b4' },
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
  cards.push(...unsupervisedCards(exp))
  return <div className="viz-grid">{cards}</div>
}

// ---------------------------------------------------------------- 시계열 예측 그래프
function forecastCards(exp: Experiment): React.ReactNode[] {
  const f = exp.result!.forecast!
  const nt = f.n_train
  const xTest = f.x.slice(nt)
  const band = (x: (string | number)[], lo: number[], hi: number[], color: string, name: string) => ({
    type: 'scatter', mode: 'lines', x: [...x, ...[...x].reverse()], y: [...hi, ...[...lo].reverse()], fill: 'toself',
    fillcolor: color, line: { width: 0 }, hoverinfo: 'skip', name, showlegend: true,
  })
  const acfLags = f.resid_acf.map((_, i) => i + 1)
  return [
    <div className="card wide" key="fc">
      <div className="card-head"><h3>실제 값 · 검증 구간 예측 · 미래 예측 (95% 구간)</h3></div>
      <Plot height={340} data={[
        { type: 'scatter', mode: 'lines', x: f.x.slice(0, nt + 1), y: f.y.slice(0, nt + 1), name: '학습 구간', line: { color: '#5b6178', width: 1.6 } },
        { type: 'scatter', mode: 'lines', x: xTest, y: f.y.slice(nt), name: '검증 구간 실제', line: { color: '#1b1f3b', width: 1.8 } },
        band(xTest, f.test_lo, f.test_hi, 'rgba(232,163,61,0.18)', '검증 예측 구간'),
        { type: 'scatter', mode: 'lines', x: xTest, y: f.test_pred, name: '검증 구간 예측', line: { color: PALETTE[1], width: 2.2, dash: 'dot' } },
        band(f.x_future, f.future_lo, f.future_hi, 'rgba(61,90,254,0.14)', '미래 예측 구간'),
        { type: 'scatter', mode: 'lines', x: f.x_future, y: f.future, name: '미래 예측', line: { color: PALETTE[0], width: 2.4 } },
      ]} layout={{ legend: { orientation: 'h', y: 1.1 }, yaxis: { title: { text: exp.target } }, xaxis: { title: { text: exp.group_col ?? '시점' } }, hovermode: 'x unified' }} />
      <p className="muted">
        앞부분 {nt}시점으로 학습해 마지막 {f.y.length - nt}시점을 예측(주황 점선)하고 실제 값(검정)과 비교했습니다.
        파란 선은 전체 데이터로 다시 학습한 미래 {f.future.length}시점 예측입니다{f.log ? ' (로그 변환 후 맞추고 원래 단위로 되돌림 → 구간이 위로 비대칭)' : ''}.
      </p>
    </div>,
    <div className="card" key="acf">
      <div className="card-head"><h3>잔차 자기상관 (ACF)</h3></div>
      <Plot height={280} data={[
        { type: 'bar', x: acfLags, y: f.resid_acf, marker: { color: f.resid_acf.map((v) => (Math.abs(v) > f.acf_bound ? PALETTE[3] : PALETTE[0])) }, hovertemplate: '시차 %{x}: %{y:.3f}<extra></extra>' },
        { type: 'scatter', mode: 'lines', x: [0.5, acfLags.length + 0.5], y: [f.acf_bound, f.acf_bound], line: { dash: 'dash', color: '#9aa0b4' }, hoverinfo: 'skip' },
        { type: 'scatter', mode: 'lines', x: [0.5, acfLags.length + 0.5], y: [-f.acf_bound, -f.acf_bound], line: { dash: 'dash', color: '#9aa0b4' }, hoverinfo: 'skip' },
      ]} layout={{ showlegend: false, xaxis: { title: { text: '시차' } }, yaxis: { title: { text: '자기상관' } } }} />
      <p className="muted">점선(±{fmt(f.acf_bound, 3)}) 밖의 빨간 막대 = 잔차에 남은 패턴{f.period > 1 ? ` (시차 ${f.period}의 배수는 계절 패턴)` : ''}. 막대가 대부분 점선 안이면 잘 맞춘 것입니다.</p>
    </div>,
  ]
}

// ---------------------------------------------------------------- 생존분석 그래프
function survivalCards(exp: Experiment): React.ReactNode[] {
  const r = exp.result!
  const sv = r.survival!
  const cox = !!r.coefficients?.length
  // 카플란-마이어 곡선: 시점 0에서 1로 시작하는 계단, 신뢰구간은 같은 계단 모양의 띠
  const traces = sv.groups.flatMap((g, i) => {
    const color = cox ? ({ '위험 낮음': PALETTE[2], '위험 중간': PALETTE[1], '위험 높음': PALETTE[3] } as Record<string, string>)[g.name] ?? PALETTE[0] : PALETTE[i % PALETTE.length]
    // 마지막 사건 뒤의 중도절단 구간도 관찰 끝(t_max)까지 평평하게 그림
    const tail = g.t_max != null && g.t_max > (g.times[g.times.length - 1] ?? 0)
    const last = <T,>(a: T[], first: T) => (a.length ? a[a.length - 1] : first)
    const x = [0, ...g.times, ...(tail ? [g.t_max!] : [])]
    const lo = [1, ...g.lower, ...(tail ? [last(g.lower, 1 as number | null)] : [])], hi = [1, ...g.upper, ...(tail ? [last(g.upper, 1 as number | null)] : [])]
    const sy = [1, ...g.surv, ...(tail ? [last(g.surv, 1)] : [])]
    const name = sv.groups.length > 1 ? g.name : '전체'
    return [
      { type: 'scatter', mode: 'lines', x, y: hi, line: { width: 0, shape: 'hv', color }, hoverinfo: 'skip', showlegend: false, legendgroup: name, connectgaps: false },
      { type: 'scatter', mode: 'lines', x, y: lo, line: { width: 0, shape: 'hv', color }, fill: 'tonexty', fillcolor: color + '22', hoverinfo: 'skip', showlegend: false, legendgroup: name, connectgaps: false },
      { type: 'scatter', mode: 'lines', x, y: sy, name: `${name} (${g.n}명·사건 ${g.events})`, legendgroup: name, line: { shape: 'hv', width: 2.2, color },
        hovertemplate: `${name}<br>${sv.time_label} %{x}<br>생존 확률 %{y:.3f}<extra></extra>` },
    ]
  })
  const lr = sv.logrank
  const cl = `${Math.round(Number(exp.hyperparams?.conf_level ?? 0.95) * 100)}%`
  const cards: React.ReactNode[] = [
    <div className="card wide" key="km">
      <div className="card-head"><h3>{cox ? '위험 점수 그룹별 생존곡선 (카플란-마이어)' : `카플란-마이어 생존곡선${sv.group_label ? ` · ${sv.group_label}별` : ''}`}{lr ? ` · 로그순위 p = ${fmt(lr.p_value)}` : ''}</h3></div>
      <Plot height={340} data={traces} layout={{
        legend: { orientation: 'h', y: 1.1 }, xaxis: { title: { text: sv.time_label }, rangemode: 'tozero' },
        yaxis: { title: { text: '생존 확률 (사건이 아직 없을 확률)' }, range: [0, 1.02] },
        shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0.5, y1: 0.5, line: { dash: 'dot', color: '#9aa0b4', width: 1 } }],
      }} />
      <p className="muted">
        {cox ? 'Cox 모형의 위험 점수로 행을 1/3씩 나눠 그린 곡선입니다. 세 곡선이 잘 벌어질수록 모형이 위험을 잘 구분합니다. '
          : '계단이 내려갈 때마다 사건이 일어난 것입니다. '}
        띠 = {cl} 신뢰구간, 점선 = 생존 확률 0.5 (곡선이 점선을 지나는 시점이 중앙 생존시간).
        {sv.groups.map((g) => ` ${sv.groups.length > 1 ? g.name : '전체'} 중앙값 ${g.median == null ? '도달 안 함' : fmt(g.median)}.`).join('')}
      </p>
    </div>,
  ]
  const cs = (r.coefficients ?? []).filter((c) => c.hazard_ratio != null).slice(0, 25).reverse()
  if (cs.length) {
    cards.push(
      <div className="card" key="hr">
        <div className="card-head"><h3>위험비와 {cl} 신뢰구간</h3></div>
        <Plot height={Math.max(200, 60 + cs.length * 26)} data={[{
          type: 'scatter', mode: 'markers', y: cs.map((c) => c.term), x: cs.map((c) => c.hazard_ratio),
          error_x: { type: 'data', symmetric: false, array: cs.map((c) => c.hr_high! - c.hazard_ratio!), arrayminus: cs.map((c) => c.hazard_ratio! - c.hr_low!), color: '#9aa0b4' },
          marker: { size: 9, color: cs.map((c) => (c.p_value != null && c.p_value < 0.05 ? PALETTE[0] : '#b8bccb')) },
          hovertemplate: '%{y}<br>위험비 %{x:.3f}<extra></extra>',
        }]} layout={{
          margin: { l: 130, r: 16, t: 10, b: 40 }, xaxis: { type: 'log', title: { text: '위험비 (로그 축)' } }, showlegend: false,
          shapes: [{ type: 'line', yref: 'paper', y0: 0, y1: 1, x0: 1, x1: 1, line: { color: PALETTE[3], dash: 'dash', width: 1 } }],
        }} />
        <p className="muted">빨간 점선(1)보다 오른쪽 = 사건 위험을 높임, 왼쪽 = 낮춤. 파란 점 = p &lt; 0.05. 수치형은 1단위, 범주형은 기준 범주 대비입니다.</p>
      </div>,
    )
  }
  return cards
}

// ---------------------------------------------------------------- 특성 선택 그래프
function selectionCards(exp: Experiment): React.ReactNode[] {
  const r = exp.result!
  const sel = r.selection!
  const fs = sel.features.slice(0, 30).reverse()
  const m = r.metrics
  const keys = r.task === 'classification' ? ['accuracy', 'f1_macro'] : ['r2']
  return [
    <div className="card wide" key="sel-score">
      <div className="card-head"><h3>피처 점수 · {sel.score_label}</h3></div>
      <Plot height={Math.max(220, 50 + fs.length * 22)} data={[{
        type: 'bar', orientation: 'h', y: fs.map((f) => f.name), x: fs.map((f) => f.score),
        marker: { color: fs.map((f) => (f.selected ? PALETTE[0] : '#c3c7d6')) },
        hovertemplate: '%{y}: %{x:.4g}<extra></extra>',
      }]} layout={{ margin: { l: 140, r: 16, t: 10, b: 36 }, yaxis: { type: 'category' } }} />
      <p className="muted">파란 막대 = 고른 피처 {sel.selected.length}개{sel.features.length > 30 ? ` (상위 30개만 표시, 전체 ${sel.features.length}개)` : ''}. 점수는 학습 데이터만으로 계산했습니다.</p>
    </div>,
    <div className="card" key="sel-cmp">
      <div className="card-head"><h3>전체 피처 vs 고른 피처 (테스트)</h3></div>
      <Plot height={290} data={[
        { type: 'bar', name: `전체 ${fmt(m.n_features, 0)}개`, x: keys.map((k) => METRIC_LABEL[k] ?? k), y: keys.map((k) => m[`${k}_all`]), marker: { color: '#c3c7d6' }, hovertemplate: '%{x}: %{y:.4f}<extra>전체 피처</extra>' },
        { type: 'bar', name: `고른 ${fmt(m.n_selected, 0)}개`, x: keys.map((k) => METRIC_LABEL[k] ?? k), y: keys.map((k) => m[k]), marker: { color: PALETTE[0] }, hovertemplate: '%{x}: %{y:.4f}<extra>고른 피처</extra>' },
      ]} layout={{ barmode: 'group', legend: { orientation: 'h', y: 1.12 }, yaxis: { rangemode: 'tozero' } }} />
      <p className="muted">같은 기준 선형 모델({r.task === 'classification' ? '로지스틱, C=1' : 'Ridge, α=1'})을 두 피처 묶음으로 학습해 같은 테스트 행에서 비교했습니다.</p>
    </div>,
  ]
}

// ---------------------------------------------------------------- 비지도학습 그래프
function unsupervisedCards(exp: Experiment): React.ReactNode[] {
  const r = exp.result!
  const pl = r.plots
  if (r.task === 'reduction') return reductionCards(exp)
  const cards: React.ReactNode[] = []
  const anomaly = r.task === 'anomaly'
  if (pl.scatter?.group) {
    const sc = { ...pl.scatter, group: pl.scatter.group, explained: pl.scatter.explained ?? [1, 0] }
    const ids = [...new Set(sc.group)].sort((a, b) => (a < 0 ? 1 : b < 0 ? -1 : a - b))
    const traces = ids.map((g, i) => {
      const idx = sc.group.map((v, j) => (v === g ? j : -1)).filter((j) => j >= 0)
      const name = anomaly ? (g ? '이상치' : '정상') : g < 0 ? '잡음 (-1)' : `군집 ${g}`
      const color = anomaly ? (g ? PALETTE[3] : '#b8bccb') : g < 0 ? '#9aa0b4' : PALETTE[i % PALETTE.length]
      return {
        type: 'scattergl', mode: 'markers', name, x: idx.map((j) => sc.x[j]), y: idx.map((j) => sc.y[j]),
        text: sc.score ? idx.map((j) => `이상 점수 ${fmt(sc.score![j], 3)}`) : undefined,
        marker: { size: anomaly && g ? 7 : 5, color, opacity: anomaly && !g ? 0.35 : 0.65, symbol: g < 0 ? 'x' : 'circle' },
        hovertemplate: `${name}<br>PC1 %{x:.2f} · PC2 %{y:.2f}${sc.score ? '<br>%{text}' : ''}<extra></extra>`,
      }
    })
    const ev = sc.explained.map((e) => `${(e * 100).toFixed(0)}%`)
    cards.push(
      <div className="card wide" key="scatter">
        <div className="card-head"><h3>{anomaly ? '이상치 위치' : '군집 지도'} · 주성분 2D</h3></div>
        <Plot height={340} data={traces} layout={{ xaxis: { title: { text: `PC1 (분산 ${ev[0]})` } }, yaxis: { title: { text: `PC2 (분산 ${ev[1]})` } } }} />
        <p className="muted">모든 피처를 주성분 분석(PCA)으로 두 축에 펼친 지도입니다. 두 축이 설명하는 분산이 작으면 실제로는 떨어진 {anomaly ? '점' : '군집'}이 겹쳐 보일 수 있습니다.</p>
      </div>,
    )
  }
  const prof = r.profile
  if (prof && prof.numeric.length) {
    const feats = prof.numeric.slice(0, 14)
    const glabels = prof.groups.map((g) => (anomaly ? g : g === '-1' ? '잡음' : `군집 ${g}`))
    cards.push(
      <div className="card" key="profile">
        <div className="card-head"><h3>{anomaly ? '이상치 vs 정상' : '군집별 특징'} · 평균의 z값</h3></div>
        <Plot height={Math.max(220, 70 + feats.length * 22)} data={[{
          type: 'heatmap', x: glabels, y: feats.map((f) => f.feature), z: feats.map((f) => f.z),
          zmid: 0, colorscale: [[0, '#d1495b'], [0.5, '#f7f7f9'], [1, '#3d5afe']],
          text: feats.map((f) => f.z.map((v) => fmt(v, 1))), texttemplate: glabels.length <= 8 ? '%{text}' : '',
          hovertemplate: '%{y} · %{x}<br>z = %{z:.2f}<extra></extra>',
        }]} layout={{ margin: { l: 110, r: 10, t: 10, b: 40 }, yaxis: { autorange: 'reversed' }, xaxis: { type: 'category' } }} />
        <p className="muted">전체 평균보다 표준편차 몇 개만큼 높은지(파랑) 낮은지(빨강).</p>
      </div>,
    )
    if (!anomaly) {
      cards.push(
        <div className="card" key="sizes">
          <div className="card-head"><h3>군집 크기</h3></div>
          <Plot height={240} data={[{
            type: 'bar', x: glabels, y: prof.sizes, marker: { color: prof.groups.map((g, i) => (g === '-1' ? '#9aa0b4' : PALETTE[i % PALETTE.length])) },
            text: prof.sizes.map(String), textposition: 'auto', hovertemplate: '%{x}: %{y}행<extra></extra>',
          }]} layout={{ xaxis: { type: 'category' }, margin: { l: 44, r: 10, t: 10, b: 40 } }} />
        </div>,
      )
    }
  }
  if (pl.k_scan) {
    const ks = pl.k_scan
    const cur = Number(exp.hyperparams.n_clusters ?? exp.hyperparams.n_components)
    const second = ks.bic ? { y: ks.bic, name: 'BIC (낮을수록 좋음)' } : ks.inertia ? { y: ks.inertia, name: '군집 내 제곱합 (엘보)' } : null
    cards.push(
      <div className="card" key="kscan">
        <div className="card-head"><h3>군집 수 고르기</h3></div>
        <Plot height={270} data={[
          { type: 'scatter', mode: 'lines+markers', x: ks.k, y: ks.silhouette, name: '실루엣 (높을수록 좋음)', line: { color: PALETTE[0], width: 2.5 } },
          ...(second ? [{ type: 'scatter', mode: 'lines+markers', x: ks.k, y: second.y, name: second.name, yaxis: 'y2', line: { color: PALETTE[1], width: 2, dash: 'dot' } }] : []),
        ]} layout={{
          xaxis: { title: { text: '군집 수 k' }, dtick: 1 }, yaxis: { title: { text: '실루엣' } },
          ...(second ? { yaxis2: { overlaying: 'y', side: 'right', showgrid: false, tickformat: '.3s' } } : {}),
          shapes: Number.isFinite(cur) ? [{ type: 'line', x0: cur, x1: cur, yref: 'paper', y0: 0, y1: 1, line: { color: PALETTE[3], dash: 'dash' } }] : [],
          margin: { l: 52, r: 56, t: 52, b: 44 },
        }} />
        <p className="muted">빨간 점선 = 현재 군집 수. {ks.bic ? 'BIC가 가장 낮은 곳이나 ' : ks.inertia ? '제곱합 곡선이 꺾이는(엘보) 곳이나 ' : ''}실루엣이 가장 높은 k가 후보입니다.</p>
      </div>,
    )
  }
  if (pl.dendrogram) {
    const d = pl.dendrogram
    cards.push(
      <div className="card wide" key="dendro">
        <div className="card-head"><h3>덴드로그램 (마지막 30번의 합치기)</h3></div>
        <Plot height={300} data={[
          ...d.icoord.map((xs, i) => ({ type: 'scatter', mode: 'lines', x: xs, y: d.dcoord[i], line: { color: '#5b6178', width: 1.2 }, hoverinfo: 'skip', showlegend: false })),
        ]} layout={{
          xaxis: { tickvals: d.labels.map((_, i) => 5 + i * 10), ticktext: d.labels, tickangle: -60, tickfont: { size: 9 }, showgrid: false },
          yaxis: { title: { text: '합칠 때의 거리' } },
          shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: d.cut, y1: d.cut, line: { color: PALETTE[3], dash: 'dash' } }],
          margin: { l: 56, r: 10, t: 10, b: 70 },
        }} />
        <p className="muted">아래에서 위로 가까운 묶음끼리 합쳐집니다. 빨간 점선 높이에서 자르면 지금의 군집 수가 됩니다. 아래 숫자는 행 번호(0부터), 괄호 안 숫자는 미리 합쳐진 행 수입니다.</p>
      </div>,
    )
  }
  if (pl.kdist) {
    const kd = pl.kdist
    cards.push(
      <div className="card" key="kdist">
        <div className="card-head"><h3>k-거리 그래프 (eps 고르기)</h3></div>
        <Plot height={270} data={[
          { type: 'scatter', mode: 'lines', x: kd.rank, y: kd.dist, name: 'k번째 이웃까지 거리', line: { color: PALETTE[0], width: 2 } },
        ]} layout={{
          xaxis: { title: { text: '행 (거리 순 정렬)' } }, yaxis: { title: { text: '거리' } },
          shapes: [
            { type: 'line', xref: 'paper', x0: 0, x1: 1, y0: kd.eps, y1: kd.eps, line: { color: PALETTE[3], dash: 'dash' } },
            { type: 'line', xref: 'paper', x0: 0, x1: 1, y0: kd.suggest, y1: kd.suggest, line: { color: PALETTE[2], dash: 'dot' } },
          ],
          showlegend: false,
        }} />
        <p className="muted">빨간 점선 = 현재 eps {fmt(kd.eps, 3)} · 초록 점선 = 곡선이 꺾이는 추천값 {fmt(kd.suggest, 3)}. 선 아래 행은 군집, 위로 튀는 행은 잡음이 됩니다.</p>
      </div>,
    )
  }
  if (pl.score_hist) {
    const h = pl.score_hist
    const mids = h.counts.map((_, i) => (h.edges[i] + h.edges[i + 1]) / 2)
    cards.push(
      <div className="card" key="score">
        <div className="card-head"><h3>이상 점수 분포</h3></div>
        <Plot height={270} data={[{
          type: 'bar', x: mids, y: h.counts, width: h.edges[1] - h.edges[0],
          marker: { color: mids.map((m) => (h.threshold != null && m >= h.threshold ? PALETTE[3] : PALETTE[0])), line: { color: '#fff', width: 1 } },
          hovertemplate: '점수 %{x:.3g}: %{y}행<extra></extra>',
        }]} layout={{
          bargap: 0, xaxis: { title: { text: '이상 점수 (클수록 이상)' } }, yaxis: { title: { text: '행 수' }, type: 'log' },
          shapes: h.threshold != null ? [{ type: 'line', x0: h.threshold, x1: h.threshold, yref: 'paper', y0: 0, y1: 1, line: { color: PALETTE[3], dash: 'dash' } }] : [],
          margin: { l: 50, r: 10, t: 10, b: 44 },
        }} />
        <p className="muted">빨간 점선 오른쪽(빨간 막대)이 이상치로 표시된 행입니다. 세로축은 로그 눈금입니다.</p>
      </div>,
    )
  }
  return cards
}

// ---------------------------------------------------------------- 차원축소 그래프
function reductionCards(exp: Experiment): React.ReactNode[] {
  const r = exp.result!
  const pl = r.plots
  const red = r.reduction
  const method = red?.method ?? exp.algorithm_id
  const cards: React.ReactNode[] = []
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
        marker: { size: 5, opacity: 0.7, color: g === '(없음)' ? '#9aa0b4' : g == null ? PALETTE[0] : PALETTE[i % PALETTE.length] },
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
          font: { size: 11, color: '#1b1f3b' }, bgcolor: 'rgba(255,255,255,0.75)' },
      ])
    }
    const ref = r.reference?.column
    cards.push(
      <div className="card wide" key="embed">
        <div className="card-head"><h3>{method === 'tsne' ? 't-SNE 2D 지도' : method === 'pca' ? '주성분 지도 (바이플롯)' : method === 'ica' ? '독립성분 지도' : method === 'nmf' ? 'NMF 성분 가중치 지도' : '요인 점수 지도'}{ref ? ` · 색 = ${ref}` : ''}</h3></div>
        <Plot height={400} data={traces} layout={{
          xaxis: { title: { text: axisTitle(0) }, zeroline: true }, yaxis: { title: { text: em.axes.length > 1 ? axisTitle(1) : '' }, zeroline: true },
          annotations: arrows, showlegend: !!em.group && groups.length <= 30,
        }} />
        <p className="muted">
          {method === 'tsne'
            ? '가까운 점 = 원래 공간에서도 이웃인 행. 덩어리 사이의 거리와 덩어리 크기는 의미가 없습니다.'
            : `점 = 행(최대 3,000개). 화살표 = 변수 방향: 화살표 쪽에 있는 행일수록 그 변수 값이 큽니다. 같은 방향 화살표끼리는 서로 상관이 높습니다.`}
          {ref ? ` 색은 정답 비교 열 ${ref}이며 계산에는 쓰지 않았습니다.` : ' 정답 비교 열을 고르면 그 값으로 색을 칠합니다.'}
        </p>
      </div>,
    )
  }
  if (pl.scree) {
    const sc = pl.scree
    const xs = sc.ratio.map((_, i) => `PC${i + 1}`)
    const k = Number(exp.hyperparams.n_components)
    cards.push(
      <div className="card" key="scree">
        <div className="card-head"><h3>스크리 그래프 · 주성분별 설명 분산</h3></div>
        <Plot height={290} data={[
          { type: 'bar', x: xs, y: sc.ratio, name: '주성분별', marker: { color: sc.ratio.map((_, i) => (i < k ? PALETTE[0] : '#c5c9d8')) },
            hovertemplate: '%{x}: %{y:.1%}<extra></extra>' },
          { type: 'scatter', mode: 'lines+markers', x: xs, y: sc.cumulative, name: '누적', line: { color: PALETTE[1], width: 2 },
            hovertemplate: '%{x}까지 누적 %{y:.1%}<extra></extra>' },
        ]} layout={{
          xaxis: { type: 'category', tickangle: xs.length > 12 ? -45 : 0 }, yaxis: { tickformat: '.0%', range: [0, 1.05] },
          shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0.8, y1: 0.8, line: { color: PALETTE[3], dash: 'dash' } }],
          legend: { orientation: 'h', y: 1.12 }, margin: { l: 48, r: 10, t: 36, b: 44 },
        }} />
        <p className="muted">진한 막대 = 남긴 주성분 {k}개. 빨간 점선 = 누적 80%. 막대가 급히 낮아지다 평평해지는 곳(팔꿈치) 앞까지가 의미 있는 주성분입니다.</p>
      </div>,
    )
  }
  if (pl.loadings) {
    const lo = pl.loadings
    cards.push(
      <div className="card" key="loadings">
        <div className="card-head"><h3>적재량 · 변수와 {method === 'pca' ? '주성분' : '요인'}의 관계</h3></div>
        <Plot height={Math.max(240, 80 + lo.features.length * 20)} data={[{
          type: 'heatmap', x: lo.components, y: lo.features, z: lo.values, zmid: 0, zmin: -1, zmax: 1,
          colorscale: [[0, '#d1495b'], [0.5, '#f7f7f9'], [1, '#3d5afe']],
          text: lo.values.map((row) => row.map((v) => fmt(v, 2))), texttemplate: lo.components.length <= 8 ? '%{text}' : '',
          hovertemplate: '%{y} · %{x}<br>적재량 %{z:.3f}<extra></extra>',
        }]} layout={{ margin: { l: 120, r: 10, t: 10, b: 40 }, yaxis: { autorange: 'reversed', automargin: true }, xaxis: { type: 'category', side: 'top' } }} />
        <p className="muted">파랑 = 그 축이 커질 때 함께 커지는 변수, 빨강 = 반대로 작아지는 변수. 변수는 가장 크게 묶인 축 순서로 정렬했습니다{method === 'factor_analysis' ? ' (|값| 0.4 이상이면 그 요인에 속한다고 보는 경우가 많음)' : ''}.</p>
      </div>,
    )
  }
  if (red?.communality && red.features) {
    const rows = red.features.map((f, i) => ({ f, c: red.communality![i] })).sort((a, b) => a.c - b.c)
    cards.push(
      <div className="card" key="communality">
        <div className="card-head"><h3>공통성 · 요인으로 설명되는 몫</h3></div>
        <Plot height={Math.max(220, 70 + rows.length * 18)} data={[{
          type: 'bar', orientation: 'h', y: rows.map((x) => x.f), x: rows.map((x) => x.c),
          marker: { color: rows.map((x) => (x.c < 0.2 ? PALETTE[3] : PALETTE[0])) }, hovertemplate: '%{y}: %{x:.2f}<extra></extra>',
        }]} layout={{ xaxis: { range: [0, 1] }, margin: { l: 120, r: 10, t: 10, b: 36 }, yaxis: { automargin: true } }} />
        <p className="muted">1에 가까울수록 공통 요인으로 잘 설명되는 변수, 빨간 막대(0.2 미만)는 다른 변수와 공유하는 것이 거의 없는 변수입니다.</p>
      </div>,
    )
  }
  return cards
}

// ---------------------------------------------------------------- 실험 비교
const SELECT_ALGOS = ['mutual_info', 'rfe', 'lasso_select', 'permutation_select'] // 특성 선택 실험은 모델 성능 비교에서 뺌 (기준 선형 모델 점수라 의미가 다름)

function CompareViz({ history, target, task: curTask, algoName, onPick, current }: {
  history: ExperimentSummary[]; target: string; task: Task; algoName: (id: string) => string; onPick: (id: number) => void; current?: number
}) {
  const unsup = isUnsupervised(curTask)
  const rows = useMemo(() => {
    // 지도학습은 같은 타겟끼리, 비지도학습은 같은 과제(군집/이상치)끼리 비교
    const ok = history.filter((h) => h.status === 'success' && h.metrics && !SELECT_ALGOS.includes(h.algorithm_id) && (unsup ? h.task === curTask : h.target === target))
    const task = unsup ? curTask : ok.find((h) => h.id === current)?.task ?? ok[0]?.task
    return ok.filter((h) => h.task === task).slice(0, 20).reverse()
  }, [history, target, current, unsup, curTask])
  if (rows.length === 0) return <Empty text={unsup ? `${TASK_LABEL[curTask]} 실험이 쌓이면 여기서 비교합니다.` : '같은 타겟으로 성공한 실험이 쌓이면 여기서 비교합니다.'} />
  const task = rows[rows.length - 1].task
  const UNSCALED = ['rmse', 'mae', 'calinski_harabasz', 'inertia', 'bic', 'n_clusters', 'n_anomalies', 'kl_divergence', 'components_for_80', 'n_components',
    'mean_abs_kurtosis', 'rmse_all', 'n_selected', 'n_features', 'naive_rmse', 'aic', 'n', 'n_events', 'median_survival', 'logrank_chi2', 'lr_chi2'] // 0~1 막대와 함께 그리기 어려운 지표
  const metricKeys = [...new Set(rows.flatMap((h) => Object.keys(h.metrics ?? {})))].filter((k) => task !== 'test' || k === 'p_value')
  const primary = PRIMARY_METRIC[task]
  // 같은 알고리즘을 여러 번 돌려도 구분되도록 번호와 실행 날짜를 함께 표시
  const labels = rows.map((h) => `#${h.id} ${algoName(h.algorithm_id).replace(/ \(.*\)$/, '')} · ${runDate(h.created_at, true)}`)
  return (
    <div className="viz-grid">
      <div className="card wide">
        <div className="card-head"><h3>실험별 성능 · {unsup ? TASK_LABEL[task] : `타겟 ${target}`}</h3></div>
        <Plot height={380} data={metricKeys.filter((k) => !UNSCALED.includes(k)).map((k, i) => ({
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
