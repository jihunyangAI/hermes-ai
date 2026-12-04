import Plotly from 'plotly.js-dist-min'
import { useRef, useState } from 'react'
import type { Experiment } from '../../api'
import { api } from '../../api'

// 실험 리포트 저장: 화면의 그래프를 PNG로 찍어 지표·헤르메스 해설과 함께 HTML / PDF / Word 한 파일로

type Fmt = 'html' | 'pdf' | 'docx'
const LABEL: Record<Fmt, string> = { html: 'HTML', pdf: 'PDF', docx: 'Word' }

async function captureCharts(root: HTMLElement) {
  const out: { title: string; note: string; section: string; png: string }[] = []
  for (const card of root.querySelectorAll<HTMLElement>('.card')) {
    const title = card.querySelector('h3')?.textContent?.trim() ?? ''
    const note = card.querySelector('.card-note')?.textContent?.trim() ?? ''
    const section = card.closest('.viz-section')?.querySelector('h4')?.textContent ?? ''
    const plots = [...card.querySelectorAll<HTMLElement>('.js-plotly-plot')]
    for (const [i, el] of plots.entries()) {
      const w = Math.max(480, el.clientWidth || 700), h = Math.max(220, el.clientHeight || 300)
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const png: string = await (Plotly as any).toImage(el, { format: 'png', width: w, height: h, scale: 2 })
      out.push({ title: plots.length > 1 ? `${title} (${i + 1}/${plots.length})` : title, note, section, png })
    }
  }
  return out
}

export function ReportBar({ exp, onNotify }: { exp: Experiment; onNotify: (m: string) => void }) {
  const [busy, setBusy] = useState<Fmt | null>(null)
  const inFlight = useRef(false) // 빠른 두 번 클릭 막기 (state는 다음 렌더에야 바뀜)
  const save = async (fmt: Fmt, e: React.MouseEvent<HTMLButtonElement>) => {
    const root = e.currentTarget.closest('.viz-body') as HTMLElement | null
    if (!root || inFlight.current) return
    inFlight.current = true
    setBusy(fmt)
    try {
      const charts = await captureCharts(root)
      const { path } = await api.saveReport(exp.id, fmt, charts)
      onNotify(`리포트(${LABEL[fmt]})를 저장했습니다: ${path} — 변수를 고르는 그래프는 지금 고른 변수만 들어갑니다.`)
      api.openPath(path).catch(() => {})
    } catch (err) {
      onNotify(`리포트를 저장하지 못했습니다: ${(err as Error).message}`)
    } finally {
      inFlight.current = false
      setBusy(null)
    }
  }
  return (
    <div className="report-bar">
      <span className="muted">실험 #{exp.id} 리포트 저장 <small>(그래프 · 지표 · 헤르메스 해설)</small></span>
      {(Object.keys(LABEL) as Fmt[]).map((f) => (
        <button key={f} className="btn-soft" disabled={!!busy} onClick={(e) => save(f, e)}>{busy === f ? '만드는 중…' : LABEL[f]}</button>
      ))}
    </div>
  )
}
