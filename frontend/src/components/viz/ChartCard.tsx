import Plotly from 'plotly.js-dist-min'
import { useContext, useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { PlotExpanded } from '../../Plot'
import { AskCtx } from './common'

// 모든 그래프 카드의 공통 틀: 질문형 제목 · 요약 배지 · 도구(크게 보기, PNG, 데이터 CSV) · 접히는 "읽는 법"

export type Section = 'summary' | 'diag' | 'explain'
export const SECTION_LABEL: Record<Section, string> = { summary: '한눈에 보기', diag: '진단', explain: '무엇이 영향을 주나' }

export interface Badge { label: string; value: string; tone?: 'good' | 'bad' | 'warn' | 'plain' }

interface Props {
  title: string
  badges?: Badge[]
  wide?: boolean
  /** 모델 결과 탭에서 어느 묶음에 놓일지 (ModelViz가 이 값으로 나눔) */
  section?: Section
  /** 제목 옆 조작(선택 상자·토글) */
  tools?: ReactNode
  /** 그래프 아래 항상 보이는 짧은 사실 */
  note?: ReactNode
  /** 접히는 "읽는 법" */
  help?: ReactNode
  /** PNG·CSV 버튼을 보일지 (Plotly 그래프가 없는 카드는 false) */
  exportable?: boolean
  /** '헤르메스에게 묻기' 버튼 (배지에 범주 이름이 들어가는 카드는 false) */
  ask?: boolean
  /** CSV 파일 이름 (확장자 없이) */
  name?: string
  children: ReactNode
}

export function ChartCard(p: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const [big, setBig] = useState(false)
  const askFn = useContext(AskCtx)

  useEffect(() => {
    if (!big) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setBig(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [big])

  // 크게 보기 모달도 카드 안에 그려지고 그동안 카드 본문은 숨기므로, 같은 querySelector로 보이는 그래프를 찾는다
  const plots = () => [...(ref.current?.querySelectorAll('.js-plotly-plot') ?? [])] as HTMLElement[]
  const fileName = (p.name ?? p.title).replace(/[\\/:*?"<>|·]/g, '').replace(/\s+/g, '_').slice(0, 60) || 'hermes_chart'

  const savePng = () => {
    const el = plots()[0]
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    if (el) (Plotly as any).downloadImage(el, { format: 'png', scale: 2, filename: fileName })
  }
  const saveCsv = () => {
    const csv = plotsToCsv(plots())
    if (!csv) return
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([String.fromCharCode(0xfeff) + csv], { type: 'text/csv;charset=utf-8' })) // BOM: 엑셀에서 한글이 안 깨지게
    a.download = `${fileName}.csv`
    document.body.appendChild(a)
    a.click()
    a.remove()
    setTimeout(() => URL.revokeObjectURL(a.href), 2000) // 다운로드가 시작된 뒤에 해제
  }

  // 헤르메스에게는 그래프 이름과 배지(요약 수치)만 보낸다 — 제목에는 클래스 이름이 들어갈 수 있어 빼고, 원본 값·범주 이름은 보내지 않음
  const ask = askFn && p.ask !== false && p.name ? () => {
    const label = p.name!.replace(/_/g, ' ')
    const stats = (p.badges ?? []).map((b) => `${b.label} ${b.value}`).join(', ')
    askFn(`모델 결과의 '${label}' 그래프를 보고 있어.${stats ? ` 그래프 요약: ${stats}.` : ''} 이 그래프가 이 실험에 대해 무엇을 말해 주는지, 조심해서 읽을 점, 다음에 해 볼 것을 짧게 알려줘.`)
  } : null

  const head = (inModal: boolean) => (
    <div className="card-head">
      <h3>{p.title}</h3>
      <div className="card-tools">
        {p.badges?.map((b) => (
          <span key={b.label} className={`chip-badge ${b.tone ?? 'plain'}`}><small>{b.label}</small>{b.value}</span>
        ))}
        {p.tools}
        {ask && !inModal && <button className="icon-mini ask" title="헤르메스에게 묻기 (그래프 요약 수치만 보냅니다)" onClick={ask} aria-label="헤르메스에게 묻기">💬</button>}
        {p.exportable !== false && (
          <>
            <button className="icon-mini" title="그래프 이미지(PNG) 저장" onClick={savePng} aria-label="PNG 저장">⤓</button>
            <button className="icon-mini" title="그래프에 쓰인 데이터(CSV) 저장" onClick={saveCsv} aria-label="CSV 저장">CSV</button>
          </>
        )}
        {inModal
          ? <button className="icon-mini" title="닫기 (Esc)" onClick={() => setBig(false)} aria-label="닫기">✕</button>
          : <button className="icon-mini" title="크게 보기" onClick={() => setBig(true)} aria-label="크게 보기">⛶</button>}
      </div>
    </div>
  )

  return (
    <div className={`card${p.wide ? ' wide' : ''}`} ref={ref} data-chart={p.name}>
      {head(false)}
      {!big && p.children}
      {p.note && <p className="muted card-note">{p.note}</p>}
      {p.help && (
        <details className="card-help">
          <summary>읽는 법</summary>
          <div>{p.help}</div>
        </details>
      )}
      {big && (
        <div className="modal-back" onClick={() => setBig(false)}>
          <div className="chart-modal" onClick={(e) => e.stopPropagation()}>
            {head(true)}
            <PlotExpanded.Provider value={true}>{p.children}</PlotExpanded.Provider>
            {p.note && <p className="muted card-note">{p.note}</p>}
            {p.help && <div className="card-help open">{p.help}</div>}
          </div>
        </div>
      )}
    </div>
  )
}

/** Plotly 그래프의 trace 데이터를 그대로 CSV로 (원본 행이 아니라 화면에 그려진 집계·표본 값) */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function plotsToCsv(els: any[]): string {
  const rows: (string | number | null)[][] = []
  const esc = (v: unknown) => {
    if (v == null) return ''
    let s = String(v)
    if (typeof v === 'string' && /^[=+\-@]/.test(s) && Number.isNaN(Number(s))) s = `'${s}` // 엑셀이 수식으로 읽지 않게
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
  }
  const out = () => rows.map((r) => r.map(esc).join(',')).join('\n')
  const traces = els.flatMap((el) => (el.data ?? []) as Record<string, unknown>[])
  // 평행좌표(탐색 결과)는 축(dimensions)마다 한 열
  const pc = traces.find((t) => t.type === 'parcoords')
  if (pc) {
    const dims = (pc.dimensions ?? []) as { label: string; values: number[]; ticktext?: string[] }[]
    rows.push(dims.map((d) => d.label))
    const n = Math.max(0, ...dims.map((d) => d.values.length))
    for (let i = 0; i < n; i++) rows.push(dims.map((d) => (d.ticktext ? d.ticktext[d.values[i]] : d.values[i])))
    return out()
  }
  const hasZ = traces.some((t) => Array.isArray(t.z))
  rows.push(hasZ ? ['계열', 'x', 'y', '값'] : ['계열', 'x', 'y'])
  for (const [ti, tr] of traces.entries()) {
    const name = (tr.name as string) || `계열 ${ti + 1}`
    if (Array.isArray(tr.z)) {
      const xs = (tr.x as unknown[]) ?? [], ys = (tr.y as unknown[]) ?? []
      ;(tr.z as unknown[][]).forEach((row, i) => row.forEach((v, j) => { if (v != null) rows.push([name, String(xs[j] ?? j), String(ys[i] ?? i), v as number]) }))
      continue
    }
    const xs = tr.x as unknown[] | undefined, ys = tr.y as unknown[] | undefined
    if (!xs && !ys) continue
    const n = Math.max(xs?.length ?? 0, ys?.length ?? 0)
    for (let i = 0; i < n; i++) {
      if (xs?.[i] === null && ys?.[i] === null) continue // 선 끊기용 빈칸
      rows.push([name, (xs?.[i] ?? i) as number, (ys?.[i] ?? null) as number])
    }
  }
  return rows.length > 1 ? out() : ''
}
