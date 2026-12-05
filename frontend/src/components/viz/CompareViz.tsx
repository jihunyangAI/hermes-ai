import { useMemo, useState } from 'react'
import type { ExperimentSummary, Task } from '../../api'
import { METRIC_LABEL, PRIMARY_METRIC, TASK_LABEL, fmt, isUnsupervised } from '../../api'
import { Plot } from '../../Plot'
import { ChartCard } from './ChartCard'
import { C, Empty, runDate } from './common'

const SELECT_ALGOS = ['mutual_info', 'rfe', 'lasso_select', 'permutation_select'] // 특성 선택 실험은 모델 성능 비교에서 뺌 (기준 선형 모델 점수라 의미가 다름)
/** 낮을수록 좋은 지표 */
const LOWER_BETTER = new Set(['rmse', 'mae', 'mape', 'wape', 'backtest_wape', 'naive_rmse', 'rmse_all', 'davies_bouldin', 'inertia', 'bic', 'aic', 'p_value', 'kl_divergence', 'noise_ratio', 'relative_error', 'rmsr', 'bartlett_p', 'lr_p_value'])
/** 좋고 나쁨이 없는 지표 (개수·크기) — 비교 대상 지표 목록에서 뺌 */
const NEUTRAL = new Set(['n_clusters', 'n_anomalies', 'anomaly_rate', 'n', 'n_events', 'n_components', 'n_selected', 'n_features', 'components_for_80', 't', 'df', 'F', 'df_num', 'df_denom', 'U', 'median_survival', 'logrank_chi2', 'lr_chi2', 'n_users', 'n_items', 'n_eval_users', 'density', 'n_rules', 'n_test_ratings', 'n_series', 'zero_share', 'n_up', 'n_down', 'trend_strength', 'seasonal_strength', 'interval_coverage'])

export function CompareViz({ history, target, task: curTask, algoName, onPick, current }: {
  history: ExperimentSummary[]; target: string; task: Task; algoName: (id: string) => string; onPick: (id: number) => void; current?: number
}) {
  const unsup = isUnsupervised(curTask)
  const rows = useMemo(() => {
    // 지도학습은 같은 타겟끼리, 비지도학습은 같은 과제(군집/이상치)끼리 비교
    const ok = history.filter((h) => h.status === 'success' && h.metrics && !SELECT_ALGOS.includes(h.algorithm_id) && (unsup ? h.task === curTask : h.target === target))
    const ref = unsup ? undefined : ok.find((h) => h.id === current) ?? ok[0]
    const task = unsup ? curTask : ref?.task
    const rating = (h: ExperimentSummary) => h.task === 'recommend' && h.metrics?.rmse != null // 추천 안에서도 평점 예측(RMSE)과 상위 K 추천(NDCG)은 따로 비교
    return ok.filter((h) => h.task === task && (!ref || rating(h) === rating(ref))).slice(0, 30).reverse()
  }, [history, target, current, unsup, curTask])
  const task = rows[rows.length - 1]?.task
  // 표에는 모든 지표, 그래프·선택 상자에는 좋고 나쁨이 있는 지표만 (없으면 개수형 지표라도 그림)
  const tableKeys = useMemo(() => [...new Set(rows.flatMap((h) => Object.keys(h.metrics ?? {})))]
    .filter((k) => task !== 'test' || k === 'p_value'), [rows, task])
  const metricKeys = useMemo(() => {
    const good = tableKeys.filter((k) => !NEUTRAL.has(k))
    return good.length ? good : tableKeys
  }, [tableKeys])
  const [picked, setPicked] = useState('')
  const [view, setView] = useState<'rank' | 'time'>('rank')
  if (rows.length === 0 || !task || metricKeys.length === 0) return <Empty text={unsup ? `${TASK_LABEL[curTask]} 실험이 쌓이면 여기서 비교합니다.` : '같은 타겟으로 성공한 실험이 쌓이면 여기서 비교합니다.'} />

  const primary = PRIMARY_METRIC[task]
  const metric = metricKeys.includes(picked) ? picked : metricKeys.includes(primary) ? primary : metricKeys[0]
  const neutral = NEUTRAL.has(metric)
  const lower = LOWER_BETTER.has(metric)
  const label = (h: ExperimentSummary) => `#${h.id} ${algoName(h.algorithm_id).replace(/ \(.*\)$/, '')}`
  const withVal = rows.filter((h) => h.metrics?.[metric] != null)
  const best = neutral ? null : withVal.reduce<ExperimentSummary | null>((b, h) => (b == null || (lower ? h.metrics![metric] < b.metrics![metric] : h.metrics![metric] > b.metrics![metric]) ? h : b), null)
  const colorOf = (h: ExperimentSummary) => (h === best ? C.actual : h.id === current ? C.model : '#8f96ad')

  let plot
  if (view === 'rank') {
    // 좋은 것이 위로 오게 정렬한 막대사탕(lollipop): 선 = 0(또는 최소값)에서 값까지
    const sorted = [...withVal].sort((a, b) => (lower ? b.metrics![metric] - a.metrics![metric] : a.metrics![metric] - b.metrics![metric]))
    const vals = sorted.map((h) => h.metrics![metric])
    const base = Math.min(0, ...vals)
    const ys = sorted.map(label)
    plot = (
      <Plot height={Math.max(220, 60 + sorted.length * 28)} data={[
        { type: 'scatter', mode: 'lines', name: '막대', x: sorted.flatMap((h) => [base, h.metrics![metric], null]), y: sorted.flatMap((h) => [label(h), label(h), null]),
          line: { color: '#d5d9e4', width: 3 }, hoverinfo: 'skip', showlegend: false },
        { type: 'scatter', mode: 'markers+text', name: METRIC_LABEL[metric] ?? metric, x: vals, y: ys,
          text: vals.map((v) => fmt(v, 4)), textposition: 'middle right', textfont: { size: 11, color: C.ink },
          customdata: sorted.map((h) => runDate(h.created_at)),
          marker: { size: sorted.map((h) => (h === best || h.id === current ? 13 : 10)), color: sorted.map(colorOf), line: { width: sorted.map((h) => (h.id === current ? 2 : 0)), color: C.ink } },
          hovertemplate: '%{y}<br>%{customdata}<br>%{x:.4f}<extra></extra>' },
      ]} layout={{ yaxis: { type: 'category', automargin: true }, xaxis: { title: { text: `${METRIC_LABEL[metric] ?? metric}${neutral ? '' : ` (${lower ? '낮을수록' : '높을수록'} 좋음)`}` }, automargin: true }, showlegend: false, margin: { l: 10, r: 60, t: 10, b: 44 } }} />
    )
  } else {
    plot = (
      <Plot height={300} data={[
        { type: 'scatter', mode: 'lines+markers', name: METRIC_LABEL[metric] ?? metric, x: withVal.map((h) => h.created_at), y: withVal.map((h) => h.metrics![metric]),
          text: withVal.map((h) => `${label(h)} · ${runDate(h.created_at)}`), line: { color: C.muted, width: 1.5 },
          marker: { size: withVal.map((h) => (h === best || h.id === current ? 13 : 9)), color: withVal.map(colorOf) },
          hovertemplate: '%{text}<br>%{y:.4f}<extra></extra>' },
      ]} layout={{ xaxis: { type: 'date', automargin: true }, yaxis: { title: { text: METRIC_LABEL[metric] ?? metric } }, showlegend: false }} />
    )
  }

  return (
    <div className="viz-grid">
      <ChartCard wide name="실험_비교" title={`어떤 실험이 가장 좋았나 · ${unsup ? TASK_LABEL[task] : `타겟 ${target}`}`}
        badges={best ? [{ label: '최고', value: `#${best.id} · ${fmt(best.metrics![metric], 4)}`, tone: 'good' }] : undefined}
        tools={(
          <>
            <select value={metric} onChange={(e) => setPicked(e.target.value)} aria-label="비교할 지표">
              {metricKeys.map((k) => <option key={k} value={k}>{METRIC_LABEL[k] ?? k}{k === primary ? ' (기본)' : ''}</option>)}
            </select>
            <div className="mini-seg" role="group" aria-label="보기 방식">
              <button className={view === 'rank' ? 'on' : ''} onClick={() => setView('rank')}>순위</button>
              <button className={view === 'time' ? 'on' : ''} onClick={() => setView('time')}>시간순</button>
            </div>
          </>
        )}
        note={rows.length > withVal.length ? `이 지표가 없는 실험 ${rows.length - withVal.length}개는 빠졌습니다.` : undefined}
        help="황동 점 = 이 지표로 가장 좋은 실험, 파란 점(테두리) = 지금 보고 있는 실험. 순위 보기는 좋은 실험이 위로 오고, 시간순 보기는 실험을 거듭하며 나아졌는지 보여 줍니다. 점수 차이가 아주 작으면 데이터 분할에 따른 우연일 수 있으니 교차검증 결과도 함께 보세요.">
        {plot}
      </ChartCard>
      <div className="card wide">
        <table className="tbl">
          <thead><tr><th>실험</th><th>실행 날짜</th><th>알고리즘</th>{tableKeys.map((k) => <th key={k}>{METRIC_LABEL[k] ?? k}</th>)}<th>시간</th></tr></thead>
          <tbody>
            {[...rows].reverse().map((h) => (
              <tr key={h.id} className={h.id === current ? 'cur' : ''} onClick={() => onPick(h.id)}>
                <td>#{h.id}{h === best ? ' ★' : ''}</td><td className="date">{runDate(h.created_at)}</td><td>{algoName(h.algorithm_id)}</td>
                {tableKeys.map((k) => <td key={k} className={k === metric ? 'pm' : ''}>{fmt(h.metrics?.[k])}</td>)}
                <td>{h.runtime_sec}s</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted">행을 클릭하면 그 실험의 결과·설정을 불러옵니다. ★ = 고른 지표로 가장 좋은 실험.</p>
      </div>
    </div>
  )
}
