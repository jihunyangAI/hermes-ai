import { useEffect, useMemo, useState } from 'react'
import type { CleanKeep, Column, DatasetPayload, PairData, Relation } from '../../api'
import { api, fmt, isUnsupervised } from '../../api'
import { PALETTE, Plot } from '../../Plot'
import { ChartCard } from './ChartCard'
import type { Badge } from './ChartCard'
import { C, DIVERGING, Empty } from './common'
import { CleanedNote, QualityCard } from './QualityCard'

// ---------------------------------------------------------------- 데이터 탐색 탭
// 한눈에 보기(전체 열) → 타겟과 관련 큰 변수 순위 → 고른 변수와 타겟의 관계 · 분포 → 두 변수 산점도 → 날짜 추세 → 연관 행렬 → 결측

/** 백엔드 탐색 집계를 불러오는 작은 훅 (인자가 바뀌면 다시, 늦게 온 이전 응답은 버림) */
function useExplore<T>(load: (() => Promise<T>) | null, deps: unknown[]): { data: T | null; error: string; loading: boolean } {
  const [st, setSt] = useState<{ data: T | null; error: string; loading: boolean }>({ data: null, error: '', loading: false })
  useEffect(() => {
    if (!load) { setSt({ data: null, error: '', loading: false }); return }
    let alive = true
    setSt({ data: null, error: '', loading: true }) // 인자가 바뀌면 이전 결과를 바로 지움 (새 제목에 옛 그림이 남지 않게)
    load().then((data) => { if (alive) setSt({ data, error: '', loading: false }) })
      .catch((e: unknown) => { if (alive) setSt({ data: null, error: e instanceof Error ? e.message : String(e), loading: false }) })
    return () => { alive = false }
  }, deps) // eslint-disable-line react-hooks/exhaustive-deps
  return st
}

function Loading({ st }: { st: { error: string; loading: boolean } }) {
  if (st.error) return <div className="empty bad-text">{st.error}</div>
  return <div className="empty"><span className="spinner" /> 계산 중…</div>
}

const KIND_LABEL: Record<Column['kind'], string> = { numeric: '수치', categorical: '범주', boolean: '참/거짓', datetime: '날짜' }

export function DataViz({ payload, target, keep, onDataset, onNotify, onDropFeature }: { payload: DatasetPayload | null; target: string; keep?: CleanKeep; onDataset?: (p: DatasetPayload) => void; onNotify?: (m: string) => void; onDropFeature?: (c: string) => void }) {
  const cols = useMemo(() => payload?.profile.columns ?? [], [payload])
  const [picked, setPicked] = useState('')
  const id = payload?.profile.dataset.id ?? ''
  const hasTarget = !!target && cols.some((c) => c.name === target)
  // 고른 변수: 직접 고른 것 → 없으면 타겟이 아닌 첫 열
  const colName = picked && cols.some((c) => c.name === picked) ? picked
    : cols.find((c) => c.name !== target && !c.id_like)?.name ?? cols[0]?.name ?? ''
  useEffect(() => { setPicked('') }, [id])
  // 점검 카드의 '분포 보기': 열을 바꾸고 아래쪽 분포 카드까지 스크롤해 잠깐 강조 (그대로 두면 화면 위쪽에선 바뀐 게 안 보임)
  const showColumn = (c: string) => {
    setPicked(c)
    let tries = 0
    const go = () => {
      const el = document.querySelector<HTMLElement>(`[data-chart="${CSS.escape(`분포_${c}`)}"]`)
      if (!el) { if (++tries < 20) setTimeout(go, 50); return }
      el.scrollIntoView({ behavior: 'smooth', block: 'start' })
      el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash')
    }
    setTimeout(go, 0)
  }
  // 회귀면 불균형 점검 안 함 · 시계열·생존 등은 그대로 넘겨 맞지 않는 점검(결측-타겟·누수)을 건너뜀 · 비지도는 정답 비교 열이라 타겟 유형 없이
  const qTask = !keep || isUnsupervised(keep.task) ? null : keep.task
  const qst = useExplore(id ? () => api.explore(id, 'quality', { a: hasTarget ? target : null, b: qTask }) : null, [id, hasTarget ? target : '', qTask])
  const flags = useMemo(() => {
    const m = new Map<string, 'bad' | 'warn'>()
    for (const i of qst.data?.issues ?? []) if (i.level !== 'info') for (const c of i.columns) if (m.get(c) !== 'bad') m.set(c, i.level as 'bad' | 'warn')
    return m
  }, [qst.data])
  if (!payload) return <Empty text="데이터를 불러오면 분포·관계·상관·결측을 바로 볼 수 있습니다." />

  const col = cols.find((c) => c.name === colName)
  const tcol = cols.find((c) => c.name === target)
  const n = payload.profile.n_rows

  return (
    <div className="viz-grid">
      {payload.cleaned && <CleanedNote cleaned={payload.cleaned} />}
      {qst.data ? <QualityCard q={qst.data} cols={cols} onPick={showColumn} datasetId={id} target={hasTarget ? target : ''} keep={keep} onDataset={onDataset} onNotify={onNotify} onDropFeature={onDropFeature} />
        : <ChartCard wide exportable={false} name="데이터_점검" title="데이터에 이상한 곳이 있나"><Loading st={qst} /></ChartCard>}
      <OverviewCard cols={cols} n={n} target={target} current={colName} onPick={showColumn} flags={flags} />
      {hasTarget && <AssocCard id={id} target={target} current={colName} onPick={setPicked} />}
      {hasTarget && colName && colName !== target && <RelationCard id={id} x={colName} target={target} cols={cols} onPick={setPicked} />}
      {col && <DistributionCard col={col} cols={cols} n={n} onPick={setPicked} />}
      {tcol && tcol.name !== colName && (
        <ChartCard title={`타겟 ${tcol.name}은 어떻게 퍼져 있나`} name={`타겟분포_${tcol.name}`}
          badges={targetBadges(tcol)}
          help="분류라면 클래스가 한쪽에 몰려 있는지(불균형 — 소수 클래스가 10% 미만이면 정확도보다 F1·재현율을 보세요), 회귀라면 극단값이나 긴 꼬리가 있는지 확인하세요.">
          <Distribution col={tcol} n={n} />
        </ChartCard>
      )}
      <PairCard id={id} cols={cols} target={target} />
      <TrendCard id={id} cols={cols} />
      <MatrixCard id={id} target={hasTarget ? target : ''} />
      <MissingCard id={id} cols={cols} n={n} />
    </div>
  )
}

function targetBadges(c: Column): Badge[] {
  const counts = c.values?.map((v) => v.count) ?? (c.kind !== 'numeric' ? c.top?.map((t) => t.count) : undefined)
  if (counts && counts.length >= 2 && counts.length <= 20) {
    const share = Math.min(...counts) / counts.reduce((a, b) => a + b, 0)
    return [{ label: '가장 작은 클래스', value: `${(share * 100).toFixed(0)}%`, tone: share < 0.1 ? 'bad' : share < 0.25 ? 'warn' : 'good' }]
  }
  return c.box ? [{ label: 'IQR 밖 값', value: `${c.box.outliers}개`, tone: c.box.outliers ? 'warn' : 'good' }] : []
}

// ---------------------------------------------------------------- D3 · 모든 열 한눈에 보기 (작은 분포 그림 격자)
function OverviewCard({ cols, n, target, current, onPick, flags }: { cols: Column[]; n: number; target: string; current: string; onPick: (c: string) => void; flags: Map<string, 'bad' | 'warn'> }) {
  const nMiss = cols.filter((c) => c.missing > 0).length
  return (
    <ChartCard wide exportable={false} name="열_한눈에" title={`어떤 열이 있나 · ${cols.length}개 열, ${n.toLocaleString()}행`}
      badges={[{ label: '수치형', value: `${cols.filter((c) => c.kind === 'numeric').length}` }, { label: '결측 있는 열', value: `${nMiss}`, tone: nMiss ? 'warn' : 'good' }]}
      help="칸 하나 = 열 하나의 모양(수치형은 히스토그램, 범주형은 많이 나온 값 막대)입니다. 칸을 누르면 아래 분포·관계 그래프가 그 열로 바뀝니다. 흐린 칸은 ID처럼 보여 분석에서 기본으로 빠지는 열, 황동 테두리는 타겟입니다.">
      <div className="col-strip">
        {cols.map((c) => {
          const miss = c.missing / Math.max(1, n)
          return (
            <button key={c.name} className={`col-tile${c.name === current ? ' on' : ''}${c.name === target ? ' target' : ''}${c.id_like ? ' dim' : ''}`}
              onClick={() => onPick(c.name)} title={`${c.name} · ${KIND_LABEL[c.kind]} · 고유값 ${c.unique}${c.missing ? ` · 결측 ${(miss * 100).toFixed(1)}%` : ''}`}>
              <span className="ct-name">{c.name}</span>
              <Spark col={c} />
              <span className="ct-meta">
                <span className={`badge k-${c.kind}`}>{KIND_LABEL[c.kind]}</span>
                {c.missing > 0 && <span className="badge miss">결측 {miss < 0.01 ? '<1' : (miss * 100).toFixed(0)}%</span>}
                {flags.has(c.name) && <span className={`badge qflag ${flags.get(c.name)}`} title="데이터 점검에서 문제가 있는 열 — 맨 위 카드 참고">점검</span>}
              </span>
            </button>
          )
        })}
      </div>
    </ChartCard>
  )
}

/** 가벼운 SVG 막대 그림 (열이 많아도 Plotly를 수십 개 띄우지 않으려고) */
function Spark({ col }: { col: Column }) {
  const vals = col.values ? col.values.map((v) => v.count) : col.hist ? col.hist.counts : (col.top ?? []).slice(0, 12).map((t) => t.count)
  if (!vals.length) return <svg className="spark" viewBox="0 0 100 28" />
  const max = Math.max(...vals) || 1
  const w = 100 / vals.length
  const color = col.kind === 'numeric' ? C.model : col.kind === 'boolean' ? C.good : C.actual
  return (
    <svg className="spark" viewBox="0 0 100 28" preserveAspectRatio="none" aria-hidden="true">
      {vals.map((v, i) => {
        const h = Math.max(v > 0 ? 1.5 : 0, (v / max) * 26)
        return <rect key={i} x={i * w + (col.hist && !col.values ? 0 : w * 0.12)} width={col.hist && !col.values ? w : w * 0.76} y={28 - h} height={h} fill={color} />
      })}
    </svg>
  )
}

// ---------------------------------------------------------------- D2 · 타겟과 관련이 큰 변수 순위
const METHOD_TEXT: Record<string, string> = { '|r|': '|피어슨 r| (수치-수치)', 'η': '상관비 η (수치-범주)', V: '크라메르 V (범주-범주)' }
const METHOD_COLOR: Record<string, string> = { '|r|': C.model, 'η': '#7a5cd6', V: C.actual }

function AssocCard({ id, target, current, onPick }: { id: string; target: string; current: string; onPick: (c: string) => void }) {
  const st = useExplore(() => api.explore(id, 'association', { a: target }), [id, target])
  const rows = st.data ? [...st.data.rows].slice(0, 20).reverse() : []
  const top = st.data?.rows[0]
  const methods = [...new Set(rows.map((r) => r.method))]
  return (
    <ChartCard name={`타겟_연관도_${target}`} title={`${target}과 관련이 큰 변수는 무엇인가`}
      badges={top ? [{ label: '가장 큼', value: `${top.feature} ${fmt(top.value, 2)}`, tone: top.value >= 0.3 ? 'good' : 'plain' }] : undefined}
      note={st.data && st.data.rows.length > 20 ? `상위 20개만 표시 (전체 ${st.data.rows.length}개)` : undefined}
      help={<>막대 = 타겟과의 연관 강도(0 무관 ~ 1 완전히 결정). 변수 종류에 따라 {methods.map((m) => METHOD_TEXT[m]).join(', ')}로 재서 0~1로 맞췄습니다. 마우스를 올리면 상호정보량(MI)도 보입니다 — 막대는 짧은데 MI가 크면 직선이 아닌 관계가 있다는 신호입니다. <b>막대를 누르면 옆 관계 그래프가 그 변수로 바뀝니다.</b> 연관은 원인이 아닙니다.</>}>
      {!st.data ? <Loading st={st} /> : rows.length === 0 ? <Empty text="연관을 잴 수 있는 변수가 없습니다." /> : (
        <Plot height={Math.max(200, 50 + rows.length * 22)} onPoint={(p) => onPick(String(p.y))} data={methods.map((m) => {
          const rs = rows.filter((r) => r.method === m)
          return {
            type: 'bar', orientation: 'h', name: m, y: rs.map((r) => r.feature), x: rs.map((r) => r.value),
            customdata: rs.map((r) => (r.mi == null ? '—' : fmt(r.mi, 3))),
            marker: { color: METHOD_COLOR[m], opacity: rs.map((r) => (r.feature === current ? 1 : 0.75)), line: { color: C.ink, width: rs.map((r) => (r.feature === current ? 2 : 0)) } },
            hovertemplate: `%{y}<br>${m} = %{x:.3f}<br>상호정보량 %{customdata}<extra></extra>`,
          }
        })} layout={{
          barmode: 'overlay', margin: { l: 120, r: 16, t: 10, b: 36 }, xaxis: { range: [0, 1], title: { text: '연관 강도' } },
          yaxis: { type: 'category', categoryorder: 'array', categoryarray: rows.map((r) => r.feature) }, showlegend: methods.length > 1, legend: { orientation: 'h', y: 1.02, yanchor: 'bottom' },
        }} />
      )}
    </ChartCard>
  )
}

// ---------------------------------------------------------------- D1 · 고른 변수와 타겟의 관계
function RelationCard({ id, x, target, cols, onPick }: { id: string; x: string; target: string; cols: Column[]; onPick: (c: string) => void }) {
  const st = useExplore(() => api.explore(id, 'relation', { a: x, b: target }), [id, x, target])
  const r = st.data
  const badges: Badge[] = r?.strength != null ? [{ label: r.method, value: fmt(r.strength, 2), tone: r.strength >= 0.3 ? 'good' : r.strength >= 0.1 ? 'warn' : 'plain' }] : []
  return (
    <ChartCard name={`관계_${x}_${target}`} title={`${x}에 따라 ${target}이 달라지나`} badges={badges}
      tools={(
        <select value={x} onChange={(e) => onPick(e.target.value)} aria-label="변수 고르기">
          {cols.filter((c) => c.name !== target).map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
        </select>
      )}
      help={r ? RELATION_HELP[r.kind] : undefined}>
      {!r ? <Loading st={st} /> : <RelationPlot r={r} />}
    </ChartCard>
  )
}

const RELATION_HELP: Record<Relation['kind'], string> = {
  num_by_class: '위: 클래스별 상자그림(가운데 50% 범위와 중앙값), 아래: 클래스별 분포(같은 구간에서 센 비율). 클래스마다 상자 위치나 분포 모양이 많이 다를수록 이 변수로 클래스를 잘 가를 수 있습니다.',
  cat_by_class: '막대 하나 = 이 변수의 값 하나, 색 = 타겟 클래스 비율(100% 누적). 값마다 색 비율이 크게 다르면 이 변수가 타겟과 관련이 큽니다. 막대 위 n은 그 값의 행 수입니다(작은 값은 비율이 불안정).',
  num_num: '점 = 행(최대 2,000개 표본), 빨간 선 = 국소 회귀(LOWESS) 추세. 추세선이 기울어 있으면 관계가 있고, 휘어 있으면 직선이 아닌 관계입니다(트리 모델이 유리하거나 변환이 필요).',
  target_by_cat: '상자 하나 = 이 변수의 값 하나에서 타겟의 분포. 상자 위치가 값마다 크게 다르면 이 변수가 타겟을 잘 설명합니다.',
}

function RelationPlot({ r }: { r: Relation }) {
  if (r.kind === 'num_by_class') {
    const mids = r.edges.slice(0, -1).map((e, i) => (e + r.edges[i + 1]) / 2)
    const gs = r.groups.filter((g) => g.box)
    return (
      <Plot height={320} data={[
        ...gs.map((g, i) => ({
          type: 'box', orientation: 'h', name: `${r.target}=${g.level}`, y: [`${g.level}`], q1: [g.box!.q1], median: [g.box!.median], q3: [g.box!.q3],
          lowerfence: [g.box!.lowerfence], upperfence: [g.box!.upperfence], mean: [g.box!.mean], xaxis: 'x', yaxis: 'y2',
          marker: { color: PALETTE[i % PALETTE.length] }, line: { width: 1.5 }, fillcolor: PALETTE[i % PALETTE.length] + '33', showlegend: false,
          hovertemplate: `${r.target}=${g.level} (n=${g.n})<extra></extra>`,
        })),
        ...gs.map((g, i) => ({
          type: 'scatter', mode: 'lines', name: `${r.target}=${g.level} (n=${g.n})`, x: mids, y: g.density, line: { shape: 'hvh', color: PALETTE[i % PALETTE.length], width: 2 },
          fill: 'tozeroy', fillcolor: PALETTE[i % PALETTE.length] + '1f', xaxis: 'x', yaxis: 'y', hovertemplate: `${r.x} %{x:.3g}<br>비율 %{y:.1%}<extra>${g.level}</extra>`,
        })),
      ]} layout={{
        xaxis: { title: { text: r.x }, anchor: 'y' }, yaxis: { domain: [0, 0.62], title: { text: '비율' }, tickformat: '.0%' },
        yaxis2: { domain: [0.7, 1], type: 'category', title: { text: r.target } }, legend: { orientation: 'h', y: -0.22 },
        margin: { l: 60, r: 16, t: 10, b: 60 },
      }} />
    )
  }
  if (r.kind === 'cat_by_class') {
    const totals = r.counts.map((row) => row.reduce((a, b) => a + b, 0))
    return (
      <Plot height={320} data={[
        ...r.y_levels.map((yl, j) => ({
          type: 'bar', name: `${r.target}=${yl}`, x: r.x_levels, y: r.counts.map((row, i) => (totals[i] ? row[j] / totals[i] : 0)),
          customdata: r.counts.map((row) => row[j]), marker: { color: PALETTE[j % PALETTE.length] },
          text: r.counts.map((row, i) => (totals[i] && row[j] / totals[i] >= 0.08 ? `${((row[j] / totals[i]) * 100).toFixed(0)}%` : '')), textposition: 'inside', insidetextanchor: 'middle',
          hovertemplate: `%{x}<br>${r.target}=${yl}: %{y:.1%} (%{customdata}행)<extra></extra>`,
        })),
        { type: 'scatter', mode: 'text', name: '행 수', x: r.x_levels, y: r.x_levels.map(() => 1.04), text: totals.map((t) => `n=${t}`), textfont: { size: 10, color: C.train }, hoverinfo: 'skip', showlegend: false },
      ]} layout={{ barmode: 'stack', xaxis: { type: 'category', title: { text: r.x } }, yaxis: { tickformat: '.0%', range: [0, 1.1], title: { text: '비율' } }, legend: { orientation: 'h', y: 1.12 } }} />
    )
  }
  if (r.kind === 'num_num') {
    return (
      <>
      <p className="muted plot-cap">피어슨 r {fmt(r.pearson, 2)} · 스피어만 ρ {fmt(r.spearman, 2)}{r.n > r.points.x.length ? ` · ${r.n.toLocaleString()}행 중 ${r.points.x.length.toLocaleString()}행 표본` : ''}</p>
      <Plot height={320} data={[
        { type: 'scattergl', mode: 'markers', name: '행', x: r.points.x, y: r.points.y, marker: { size: 5, color: C.model, opacity: 0.4 }, hovertemplate: `${r.x} %{x:.3g}<br>${r.target} %{y:.3g}<extra></extra>` },
        ...(r.trend ? [{ type: 'scatter', mode: 'lines', name: '추세 (LOWESS)', x: r.trend.x, y: r.trend.y, line: { color: C.bad, width: 2.5 }, hoverinfo: 'skip' }] : []),
      ]} layout={{ xaxis: { title: { text: r.x } }, yaxis: { title: { text: r.target } }, legend: { orientation: 'h', y: 1.1 } }} />
      </>
    )
  }
  return (
    <Plot height={320} data={r.groups.map((g, i) => ({
      type: 'box', name: g.level, x: [g.level], q1: [g.box.q1], median: [g.box.median], q3: [g.box.q3], lowerfence: [g.box.lowerfence], upperfence: [g.box.upperfence], mean: [g.box.mean],
      marker: { color: PALETTE[i % PALETTE.length] }, fillcolor: PALETTE[i % PALETTE.length] + '33', hovertemplate: `${g.level} (n=${g.box.n})<extra></extra>`,
    }))} layout={{ xaxis: { type: 'category', title: { text: r.x } }, yaxis: { title: { text: r.target } }, showlegend: false }} />
  )
}

// ---------------------------------------------------------------- D4 · 한 변수 분포 (상자 띠 · 로그 보기 · 값별 막대 · 상위 범주 + 기타)
function DistributionCard({ col, cols, n, onPick }: { col: Column; cols: Column[]; n: number; onPick: (c: string) => void }) {
  const [log, setLog] = useState(false)
  const badges: Badge[] = []
  if (col.box) badges.push({ label: 'IQR 밖 값', value: `${col.box.outliers}개`, tone: col.box.outliers / Math.max(1, col.box.n) > 0.05 ? 'warn' : 'plain' })
  if (col.missing) badges.push({ label: '결측', value: `${((col.missing / Math.max(1, n)) * 100).toFixed(1)}%`, tone: 'warn' })
  if (!col.stats) badges.push({ label: '고유값', value: `${col.unique}개` })
  return (
    <ChartCard name={`분포_${col.name}`} title={`${col.name}은 어떻게 퍼져 있나`} badges={badges}
      tools={(
        <>
          {col.hist_log && !col.values && (
            <div className="mini-seg" role="group" aria-label="눈금">
              <button className={!log ? 'on' : ''} onClick={() => setLog(false)}>기본</button>
              <button className={log ? 'on' : ''} onClick={() => setLog(true)}>로그</button>
            </div>
          )}
          <select value={col.name} onChange={(e) => onPick(e.target.value)} aria-label="변수 고르기">
            {cols.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
          </select>
        </>
      )}
      note={col.stats && (
        <span className="stat-row">
          {(['mean', 'std', 'min', 'median', 'max'] as const).map((k) => (
            <span key={k}><em>{{ mean: '평균', std: '표준편차', min: '최소', median: '중앙값', max: '최대' }[k]}</em>{fmt(col.stats![k], 3)}</span>
          ))}
        </span>
      )}
      help={col.kind === 'numeric'
        ? '위 띠 = 상자그림(가운데 50% 범위와 중앙값, 수염 밖 점선 영역은 IQR 1.5배 밖 값), 아래 = 값 구간별 행 수. 오른쪽으로 꼬리가 길면 "로그" 보기로 바꿔 보세요 — 로그 눈금에서 종 모양이면 로그 변환이 도움이 됩니다.'
        : '많이 나온 값 순서의 막대입니다(상위 10개, 나머지는 "기타"). 한두 값이 대부분이면 정보가 적은 열이고, 값 종류가 아주 많으면 묶어서 쓰는 것을 고려하세요.'}>
      <Distribution col={col} n={n} log={log && !!col.hist_log} />
    </ChartCard>
  )
}

export function Distribution({ col, n, log = false, height = 250 }: { col: Column; n: number; log?: boolean; height?: number }) {
  if (col.values) {
    const v = col.values
    return (
      <Plot height={height} data={[{ type: 'bar', name: col.name, x: v.map((x) => String(x.value)), y: v.map((x) => x.count), marker: { color: C.model },
        text: v.map((x) => `${((x.count / Math.max(1, n)) * 100).toFixed(0)}%`), textposition: 'outside', cliponaxis: false, hovertemplate: '%{x}: %{y}행<extra></extra>' }]}
        layout={{ margin: { l: 44, r: 10, t: 16, b: 36 }, xaxis: { type: 'category' } }} />
    )
  }
  if (col.hist) {
    // 로그 보기: 값의 log10 공간에서 같은 폭 막대로 그리고 눈금만 원래 단위(10, 100, 1k …)로 단다
    const h = log && col.hist_log ? col.hist_log : col.hist
    const tf = (v: number) => (log ? Math.log10(v) : v)
    const e = h.edges.map(tf)
    const mids = h.counts.map((_, i) => (e[i] + e[i + 1]) / 2)
    const widths = h.counts.map((_, i) => e[i + 1] - e[i])
    const orig = h.counts.map((_, i) => `${fmt(h.edges[i], 3)} ~ ${fmt(h.edges[i + 1], 3)}`)
    const b = col.box && (!log || col.box.lowerfence > 0) ? col.box : null
    // 눈금: 10의 거듭제곱, 범위가 한 자릿수(10배) 안쪽이면 1·2·5 배수까지
    const dec = (m: number[]) => { const out: number[] = []; for (let p = Math.floor(e[0]); p <= Math.ceil(e[e.length - 1]); p++) for (const k of m) { const v = p + Math.log10(k); if (v >= e[0] && v <= e[e.length - 1]) out.push(v) } return out }
    const ticks = log ? (dec([1]).length >= 2 ? dec([1]) : dec([1, 2, 5])) : null
    const tickText = (p: number) => { const v = +(10 ** p).toPrecision(3); return v >= 1e6 ? `${v / 1e6}M` : v >= 1e3 ? `${v / 1e3}k` : String(+v.toPrecision(3)) }
    return (
      <Plot height={height + 30} data={[
        { type: 'bar', name: col.name, x: mids, y: h.counts, width: widths, customdata: orig, marker: { color: C.model, line: { color: '#fff', width: 1 } }, xaxis: 'x', yaxis: 'y',
          hovertemplate: '%{customdata}: %{y}행<extra></extra>' },
        ...(b ? [{ type: 'box', orientation: 'h', name: '상자', y: [''], q1: [tf(b.q1)], median: [tf(b.median)], q3: [tf(b.q3)], lowerfence: [tf(b.lowerfence)], upperfence: [tf(b.upperfence)], mean: [tf(b.mean)],
          marker: { color: C.ink }, fillcolor: C.modelSoft, line: { color: C.ink, width: 1.2 }, xaxis: 'x', yaxis: 'y2', hoverinfo: 'skip' }] : []),
      ]} layout={{
        bargap: 0, showlegend: false, margin: { l: 44, r: 10, t: 10, b: 36 },
        xaxis: { anchor: 'y', ...(ticks ? { tickvals: ticks, ticktext: ticks.map(tickText), title: { text: `${col.name} (로그 눈금)` } } : {}) },
        yaxis: { domain: [0, 0.8], title: { text: '행 수' } },
        yaxis2: { domain: [0.84, 1], showticklabels: false, showgrid: false, zeroline: false },
        ...(b ? { shapes: [b.lowerfence, b.upperfence].map((x) => ({ type: 'line', x0: tf(x), x1: tf(x), yref: 'paper', y0: 0, y1: 0.8, line: { color: C.muted, dash: 'dot', width: 1 } })) } : {}),
      }} />
    )
  }
  const top = (col.top ?? []).slice(0, 10)
  const rest = Math.max(0, n - col.missing - top.reduce((a, t) => a + t.count, 0))
  const bars = rest > 0 ? [...top, { value: '기타', count: rest }] : top
  return (
    <Plot height={height} data={[{ type: 'bar', name: col.name, x: bars.map((t) => t.value), y: bars.map((t) => t.count),
      marker: { color: bars.map((t) => (t.value === '기타' && rest > 0 && t === bars[bars.length - 1] ? C.faint : C.actual)) },
      text: bars.map((t) => `${((t.count / Math.max(1, n)) * 100).toFixed(0)}%`), textposition: 'outside', cliponaxis: false, hovertemplate: '%{x}: %{y}행<extra></extra>' }]}
      layout={{ margin: { l: 44, r: 10, t: 16, b: 50 }, xaxis: { type: 'category' } }} />
  )
}

// ---------------------------------------------------------------- D5 · 두 수치 변수 산점도 (+ 색)
function PairCard({ id, cols, target }: { id: string; cols: Column[]; target: string }) {
  const nums = cols.filter((c) => c.kind === 'numeric' && !c.id_like && c.unique > 2)
  const tc = cols.find((c) => c.name === target)
  // 기본 축은 값이 연속적인 열(고유값 10개 초과)을 먼저 — 값이 몇 개뿐인 열은 점이 세로줄로만 쌓임
  const cont = [...nums].sort((a, b) => Number(b.unique > 10) - Number(a.unique > 10))
  const defX = cont.find((c) => c.name !== target)?.name ?? ''
  const defY = (tc?.kind === 'numeric' && tc.unique > 10 && nums.some((c) => c.name === target) ? target : cont.find((c) => c.name !== target && c.name !== defX)?.name ?? cont.find((c) => c.name !== defX)?.name) ?? ''
  const defColor = tc && (tc.kind !== 'numeric' || tc.unique <= 10) ? target : ''
  const [x, setX] = useState(''), [y, setY] = useState(''), [color, setColor] = useState<string | null>(null)
  useEffect(() => { setX(''); setY(''); setColor(null) }, [id])
  const ax = nums.some((c) => c.name === x) ? x : defX
  const yOk = (n: string) => n !== ax && nums.some((c) => c.name === n)
  const ay = yOk(y) ? y : yOk(defY) ? defY : nums.find((c) => c.name !== ax)?.name ?? ''
  const ac = color ?? defColor
  const st = useExplore(ax && ay ? () => api.explore(id, 'pair', { a: ax, b: ay, c: ac || null }) : null, [id, ax, ay, ac])
  if (nums.length < 2) return null
  const pd = st.data
  return (
    <ChartCard wide name={`산점도_${ax}_${ay}`} title={`${ax}와 ${ay}는 어떤 관계인가`}
      badges={pd?.pearson != null ? [{ label: '피어슨 r', value: fmt(pd.pearson, 2), tone: Math.abs(pd.pearson) >= 0.5 ? 'good' : 'plain' }] : undefined}
      tools={(
        <>
          <label className="tool-lbl">가로<select value={ax} onChange={(e) => setX(e.target.value)}>{nums.map((c) => <option key={c.name}>{c.name}</option>)}</select></label>
          <label className="tool-lbl">세로<select value={ay} onChange={(e) => setY(e.target.value)}>{nums.filter((c) => c.name !== ax).map((c) => <option key={c.name}>{c.name}</option>)}</select></label>
          <label className="tool-lbl">색<select value={ac} onChange={(e) => setColor(e.target.value)}>
            <option value="">없음</option>{cols.filter((c) => !c.id_like).map((c) => <option key={c.name}>{c.name}</option>)}
          </select></label>
        </>
      )}
      note={pd?.sampled ? `${pd.n.toLocaleString()}행 중 2,000행을 무작위로 뽑아 그렸습니다.` : undefined}
      help="점 = 행, 빨간 선 = 국소 회귀(LOWESS) 추세. 색을 고르면 그 열의 값으로 점을 칠합니다 — 색깔별로 점 구름이 갈라지면 세 변수가 함께 작용하는 것입니다. 피어슨 r은 직선 관계의 세기(−1 ~ 1)입니다.">
      {!pd ? <Loading st={st} /> : <PairPlot d={pd} />}
    </ChartCard>
  )
}

function PairPlot({ d }: { d: PairData }) {
  const base = { type: 'scattergl', mode: 'markers' }
  let traces: object[]
  if (d.color?.type === 'categorical') {
    const cv = d.color.values
    traces = d.color.levels.map((lv, i) => {
      const idx = cv.map((v, j) => (v === lv ? j : -1)).filter((j) => j >= 0)
      return { ...base, name: `${d.color!.name}=${lv}`, x: idx.map((j) => d.points.x[j]), y: idx.map((j) => d.points.y[j]),
        marker: { size: 5, opacity: 0.55, color: lv === '(결측)' ? C.muted : PALETTE[i % PALETTE.length] }, hovertemplate: `${lv}<br>%{x:.3g}, %{y:.3g}<extra></extra>` }
    })
  } else if (d.color?.type === 'numeric') {
    traces = [{ ...base, name: '행', x: d.points.x, y: d.points.y, marker: { size: 5, opacity: 0.6, color: d.color.values, colorscale: [[0, '#dfe4f7'], [1, C.model]],
      showscale: true, colorbar: { title: { text: d.color.name }, thickness: 10 } }, hovertemplate: '%{x:.3g}, %{y:.3g}<br>색 %{marker.color:.3g}<extra></extra>' }]
  } else {
    traces = [{ ...base, name: '행', x: d.points.x, y: d.points.y, marker: { size: 5, opacity: 0.4, color: C.model }, hovertemplate: '%{x:.3g}, %{y:.3g}<extra></extra>' }]
  }
  if (d.trend) traces.push({ type: 'scatter', mode: 'lines', name: '추세 (LOWESS)', x: d.trend.x, y: d.trend.y, line: { color: C.bad, width: 2.5 }, hoverinfo: 'skip' })
  return <Plot height={360} data={traces as Record<string, unknown>[]} layout={{ xaxis: { title: { text: d.x } }, yaxis: { title: { text: d.y } }, legend: { orientation: 'h', y: 1.1 } }} />
}

// ---------------------------------------------------------------- D6 · 날짜 열 추세
function TrendCard({ id, cols }: { id: string; cols: Column[] }) {
  const dates = cols.filter((c) => c.date_like || c.kind === 'datetime')
  const nums = cols.filter((c) => c.kind === 'numeric' && !c.id_like)
  const [date, setDate] = useState(''), [value, setValue] = useState('')
  useEffect(() => { setDate(''); setValue('') }, [id])
  const ad = dates.some((c) => c.name === date) ? date : dates[0]?.name ?? ''
  const av = nums.some((c) => c.name === value) ? value : ''
  const st = useExplore(ad ? () => api.explore(id, 'trend', { a: ad, b: av || null }) : null, [id, ad, av])
  if (!dates.length) return null
  const t = st.data
  return (
    <ChartCard wide name={`추세_${ad}`} title={av ? `${av}의 평균은 시간에 따라 어떻게 변하나` : '시간에 따라 행이 얼마나 쌓였나'}
      badges={t ? [{ label: '묶음 단위', value: t.unit }, { label: '기간', value: `${t.x[0]} ~ ${t.x[t.x.length - 1]}` }] : undefined}
      tools={(
        <>
          <label className="tool-lbl">날짜<select value={ad} onChange={(e) => setDate(e.target.value)}>{dates.map((c) => <option key={c.name}>{c.name}</option>)}</select></label>
          <label className="tool-lbl">값<select value={av} onChange={(e) => setValue(e.target.value)}>
            <option value="">행 수만</option>{nums.map((c) => <option key={c.name}>{c.name}</option>)}
          </select></label>
        </>
      )}
      help="막대 = 기간(일·주·월 등 자동)마다 행 수, 선 = 고른 값의 기간별 평균. 막대가 비거나 갑자기 줄면 데이터가 빠진 기간입니다. 선에 규칙적인 오르내림이 보이면 계절성이 있는 것이니 시계열 파트의 모델을 고려하세요.">
      {!t ? <Loading st={st} /> : (
        <Plot height={300} data={[
          // 막대(행 수)는 뒤 축, 평균 선은 위에 겹치는 오른쪽 축 — 겹치는 축이 앞에 그려지므로 선이 막대에 가리지 않는다
          { type: 'bar', name: '행 수', x: t.x, y: t.count, marker: { color: av ? '#e3e7f3' : C.model }, yaxis: 'y', hovertemplate: '%{x}: %{y}행<extra></extra>' },
          ...(av && t.mean ? [{ type: 'scatter', mode: 'lines', name: `${av} 평균`, x: t.x, y: t.mean, line: { color: C.model, width: 2.2 }, yaxis: 'y2', connectgaps: false, hovertemplate: `%{x}<br>${av} 평균 %{y:.4g}<extra></extra>` }] : []),
        ]} layout={{
          xaxis: { type: 'date', rangeslider: { visible: true, thickness: 0.07 } }, legend: { orientation: 'h', y: 1.12 },
          yaxis: { title: { text: '행 수' }, ...(av ? { showgrid: false } : {}) },
          ...(av ? { yaxis2: { overlaying: 'y', side: 'right', title: { text: `${av} 평균` }, automargin: true }, margin: { l: 56, r: 20, t: 36, b: 40 } } : {}),
        }} />
      )}
    </ChartCard>
  )
}

// ---------------------------------------------------------------- D7 · 연관 행렬 (수치·범주 함께, 순서 바꾸기, 아래 삼각형만)
function MatrixCard({ id, target }: { id: string; target: string }) {
  const st = useExplore(() => api.explore(id, 'matrix', { a: target || null }), [id, target])
  const [order, setOrder] = useState<'target' | 'cluster' | 'orig'>('target')
  const m = st.data
  const view = useMemo(() => {
    if (!m || m.columns.length < 2) return null
    const k = m.columns.length
    let idx = [...Array(k).keys()]
    if (order === 'cluster') idx = m.cluster_order
    else if (order === 'target' && target && m.columns[0] === target) idx = [0, ...idx.slice(1).sort((a, b) => Math.abs(m.matrix[0][b] ?? 0) - Math.abs(m.matrix[0][a] ?? 0))]
    const names = idx.map((i) => m.columns[i])
    // 아래 삼각형만 (같은 값이 두 번 나오지 않게)
    const z = idx.map((i, r) => idx.map((j, c) => (c <= r ? m.matrix[i][j] : null)))
    const meth = idx.map((i) => idx.map((j) => (i === j ? '' : m.methods[i][j])))
    return { names, z, meth }
  }, [m, order, target])
  const strongPairs = useMemo(() => {
    if (!m) return 0
    let c = 0
    for (let i = 0; i < m.columns.length; i++) for (let j = i + 1; j < m.columns.length; j++) if (Math.abs(m.matrix[i][j] ?? 0) >= 0.8) c++
    return c
  }, [m])
  if (m && m.columns.length < 2) return null
  return (
    <ChartCard wide name="연관_행렬" title="변수끼리 얼마나 함께 움직이나 (수치·범주 함께)"
      badges={m ? [{ label: '|값| ≥ 0.8인 쌍', value: `${strongPairs}`, tone: strongPairs ? 'warn' : 'good' }] : undefined}
      tools={(
        <div className="mini-seg" role="group" aria-label="순서">
          {target && <button className={order === 'target' ? 'on' : ''} onClick={() => setOrder('target')}>타겟 연관 순</button>}
          <button className={order === 'cluster' ? 'on' : ''} onClick={() => setOrder('cluster')}>비슷한 것끼리</button>
          <button className={order === 'orig' || (order === 'target' && !target) ? 'on' : ''} onClick={() => setOrder('orig')}>원래 순서</button>
        </div>
      )}
      note={m?.truncated ? `열이 많아 ${target ? '타겟과 연관이 큰 ' : '앞쪽 '}${m.columns.length}개만 표시했습니다.` : undefined}
      help="수치끼리는 피어슨 r(−1 ~ 1, 파랑 = 함께 커짐, 빨강 = 반대로 움직임), 범주가 끼면 상관비 η나 크라메르 V(0 ~ 1, 방향 없음)입니다. 칸에 마우스를 올리면 어떤 방법으로 쟀는지 보입니다. |값|이 0.8을 넘는 쌍은 거의 같은 정보라 하나만 써도 됩니다. '비슷한 것끼리' 순서는 서로 연관이 큰 변수를 붙여 놓아 묶음을 찾기 쉽게 합니다.">
      {!m || !view ? <Loading st={st} /> : (
        <Plot height={Math.min(560, 130 + view.names.length * 26)} data={[{
          type: 'heatmap', name: '연관', z: view.z, x: view.names, y: view.names, zmin: -1, zmax: 1, colorscale: DIVERGING, customdata: view.meth,
          text: view.z.map((r) => r.map((v) => (v == null ? '' : fmt(v, 2)))), texttemplate: view.names.length <= 14 ? '%{text}' : '',
          hovertemplate: '%{y} × %{x}<br>%{customdata} = %{z:.3f}<extra></extra>', xgap: 1, ygap: 1, hoverongaps: false,
        }]} layout={{ margin: { l: 10, r: 16, t: 10, b: 10 }, yaxis: { autorange: 'reversed', type: 'category', automargin: true }, xaxis: { type: 'category', tickangle: -45, automargin: true } }} />
      )}
    </ChartCard>
  )
}

// ---------------------------------------------------------------- D8 · 결측 (열별 비율 + 함께 비는 조합)
function MissingCard({ id, cols, n }: { id: string; cols: Column[]; n: number }) {
  const missing = cols.filter((c) => c.missing > 0)
  const st = useExplore(missing.length ? () => api.explore(id, 'missing') : null, [id, missing.length])
  const mp = st.data
  const complete = mp ? mp.complete_rows / Math.max(1, mp.n_rows) : 1
  return (
    <ChartCard wide name="결측" title="비어 있는 값은 어디에, 어떻게 몰려 있나"
      badges={[{ label: '결측 있는 열', value: `${missing.length}개`, tone: missing.length ? 'warn' : 'good' },
        ...(missing.length ? [{ label: '빈 곳 없는 행', value: `${(complete * 100).toFixed(0)}%`, tone: (complete >= 0.9 ? 'good' : complete >= 0.6 ? 'warn' : 'bad') as Badge['tone'] }] : [])]}
      help="왼쪽: 열별 결측 비율 — 50%를 넘으면 열을 빼는 것도 고려하세요. 오른쪽: 행마다 어떤 열들이 함께 비었는지의 조합별 행 수 — 여러 열이 늘 같이 비면 같은 원인(설문 문항 건너뜀, 장비 고장 등)일 수 있어 무작위 결측이 아닙니다. 통계 모델은 결측 행을 빼므로 '빈 곳 없는 행' 비율만큼만 쓰입니다.">
      {missing.length === 0 ? <Empty text="결측치가 없습니다 ✓" /> : (
        <div className="viz-split">
          <Plot height={Math.max(180, 60 + missing.length * 26)} data={[{
            type: 'bar', orientation: 'h', y: missing.map((c) => c.name), name: '결측 비율(%)',
            x: missing.map((c) => (c.missing / n) * 100), marker: { color: missing.map((c) => (c.missing / n > 0.5 ? C.bad : C.actual)) },
            text: missing.map((c) => `${((c.missing / n) * 100).toFixed(1)}%`), textposition: 'outside', cliponaxis: false,
            hovertemplate: '%{y}: %{x:.1f}%<extra></extra>',
          }]} layout={{ xaxis: { title: { text: '결측 비율 (%)' }, range: [0, 110] }, margin: { l: 100, r: 30, t: 10, b: 44 } }} />
          {!mp ? <Loading st={st} /> : (
            <Plot height={Math.max(180, 60 + mp.patterns.length * 26)} data={[{
              type: 'bar', orientation: 'h', name: '행 수', y: mp.patterns.map((p) => (p.columns.length ? p.columns.join(' + ') : '빈 곳 없음')).reverse(),
              x: mp.patterns.map((p) => p.count).reverse(), marker: { color: mp.patterns.map((p) => (p.columns.length === 0 ? C.good : p.columns.length > 1 ? C.bad : C.actual)).reverse() },
              hovertemplate: '%{y}<br>%{x}행<extra></extra>',
            }]} layout={{ xaxis: { title: { text: '행 수' } }, yaxis: { type: 'category', automargin: true }, margin: { l: 10, r: 16, t: 10, b: 44 } }} />
          )}
        </div>
      )}
    </ChartCard>
  )
}
