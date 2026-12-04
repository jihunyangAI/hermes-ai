import Plotly from 'plotly.js-dist-min'
import { useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { PlotExpanded } from '../../Plot'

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
  /** CSV 파일 이름 (확장자 없이) */
  name?: string
  children: ReactNode
}

export function ChartCard(p: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const [big, setBig] = useState(false)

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
    a.href = URL.createObjectURL(new Blob(['﻿' + csv], { type: 'text/csv;charset=utf-8' }))
    a.download = `${fileName}.csv`
    a.click()
    URL.revokeObjectURL(a.href)
  }

  const head = (inModal: boolean) => (
    <div className="card-head">
      <h3>{p.title}</h3>
      <div className="card-tools">
        {p.badges?.map((b) => (
          <span key={b.label} className={`chip-badge ${b.tone ?? 'plain'}`}><small>{b.label}</small>{b.value}</span>
        ))}
        {p.tools}
        <button className="icon-mini" title="그래프 이미지(PNG) 저장" onClick={savePng} aria-label="PNG 저장">⤓</button>
        <button className="icon-mini" title="그래프에 쓰인 데이터(CSV) 저장" onClick={saveCsv} aria-label="CSV 저장">CSV</button>
        {inModal
          ? <button className="icon-mini" title="닫기 (Esc)" onClick={() => setBig(false)} aria-label="닫기">✕</button>
          : <button className="icon-mini" title="크게 보기" onClick={() => setBig(true)} aria-label="크게 보기">⛶</button>}
      </div>
    </div>
  )

  return (
    <div className={`card${p.wide ? ' wide' : ''}`} ref={ref}>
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
    const s = String(v)
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
  }
  for (const el of els) {
    for (const [ti, tr] of ((el.data ?? []) as Record<string, unknown>[]).entries()) {
      const name = (tr.name as string) || `계열 ${ti + 1}`
      if (Array.isArray(tr.z)) {
        if (!rows.length || rows[0][0] !== '계열') rows.push(['계열', 'x', 'y', '값'])
        const xs = (tr.x as unknown[]) ?? [], ys = (tr.y as unknown[]) ?? []
        ;(tr.z as unknown[][]).forEach((row, i) => row.forEach((v, j) => rows.push([name, String(xs[j] ?? j), String(ys[i] ?? i), v as number])))
        continue
      }
      const xs = tr.x as unknown[] | undefined, ys = tr.y as unknown[] | undefined
      if (!xs && !ys) continue
      if (!rows.length) rows.push(['계열', 'x', 'y'])
      const n = Math.max(xs?.length ?? 0, ys?.length ?? 0)
      for (let i = 0; i < n; i++) rows.push([name, (xs?.[i] ?? i) as number, (ys?.[i] ?? null) as number])
    }
  }
  return rows.map((r) => r.map(esc).join(',')).join('\n')
}
