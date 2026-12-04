import Plotly from 'plotly.js-dist-min'
import { createContext, useContext, useEffect, useRef } from 'react'

// Plotly.js 얇은 래퍼. 데이터만 받아 그린다 (백엔드는 차트용 데이터만 JSON으로 준다).
type AnyObj = Record<string, unknown>

export const PALETTE = ['#3451d1', '#c99a3e', '#1e8a6e', '#c43d4e', '#7a5cd6', '#4f8a3a', '#b8527a', '#6b7280'] // 파랑·황동·초록·빨강… (index.css 토큰과 같은 색)

/** 크게 보기(모달) 안에서는 그래프 높이를 화면에 맞춰 키운다 */
export const PlotExpanded = createContext(false)

export function Plot({ data, layout, height: baseHeight = 280 }: { data: AnyObj[]; layout?: AnyObj; height?: number }) {
  const ref = useRef<HTMLDivElement>(null)
  const expanded = useContext(PlotExpanded)
  const height = expanded ? Math.max(baseHeight, Math.round(window.innerHeight * 0.72)) : baseHeight

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const base: AnyObj = {
      height,
      margin: { l: 56, r: 16, t: 36, b: 48 },
      font: { family: 'Pretendard, "Malgun Gothic", system-ui, sans-serif', size: 11, color: '#2e3650' },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      colorway: PALETTE,
      xaxis: { gridcolor: '#edeff4', zerolinecolor: '#cfd4e0', linecolor: '#dde1ea' },
      yaxis: { gridcolor: '#edeff4', zerolinecolor: '#cfd4e0', linecolor: '#dde1ea' },
      legend: { orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom' },
      hoverlabel: { bgcolor: '#18213a', bordercolor: '#18213a', font: { color: '#fff', size: 12 } },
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
