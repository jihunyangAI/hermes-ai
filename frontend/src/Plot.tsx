import Plotly from 'plotly.js-dist-min'
import { useEffect, useRef } from 'react'

// Plotly.js 얇은 래퍼. 데이터만 받아 그린다 (백엔드는 차트용 데이터만 JSON으로 준다).
type AnyObj = Record<string, unknown>

export const PALETTE = ['#3d5afe', '#e8a33d', '#2a9d8f', '#d1495b', '#7b61ff', '#5b8e3e', '#c0587e', '#6c757d']

export function Plot({ data, layout, height = 280 }: { data: AnyObj[]; layout?: AnyObj; height?: number }) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const base: AnyObj = {
      height,
      margin: { l: 56, r: 16, t: 36, b: 48 },
      font: { family: 'Pretendard, "Malgun Gothic", system-ui, sans-serif', size: 11, color: '#2b2f45' },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      colorway: PALETTE,
      xaxis: { gridcolor: '#eceef4', zerolinecolor: '#d6d9e4' },
      yaxis: { gridcolor: '#eceef4', zerolinecolor: '#d6d9e4' },
      legend: { orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom' },
    }
    const merged: AnyObj = { ...base, ...layout }
    for (const ax of ['xaxis', 'yaxis'] as const) {
      merged[ax] = { ...(base[ax] as AnyObj), ...((layout?.[ax] as AnyObj) ?? {}) }
    }
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    ;(Plotly as any).react(el, data, merged, {
      displaylogo: false,
      responsive: true,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
      toImageButtonOptions: { format: 'png', scale: 2 },
    })
  }, [data, layout, height])

  useEffect(() => {
    const el = ref.current
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    return () => { if (el) (Plotly as any).purge(el) }
  }, [])

  return <div ref={ref} className="plot" style={{ height }} />
}
