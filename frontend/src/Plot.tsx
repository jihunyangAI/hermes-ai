import Plotly from 'plotly.js-dist-min'
import { createContext, useContext, useEffect, useRef } from 'react'

// Plotly.js 얇은 래퍼. 데이터만 받아 그린다 (백엔드는 차트용 데이터만 JSON으로 준다).
type AnyObj = Record<string, unknown>

export const PALETTE = ['#3451d1', '#c99a3e', '#1e8a6e', '#c43d4e', '#7a5cd6', '#4f8a3a', '#b8527a', '#6b7280'] // 파랑·황동·초록·빨강… (index.css 토큰과 같은 색)

/** 크게 보기(모달) 안에서는 그래프 높이를 화면에 맞춰 키운다 */
export const PlotExpanded = createContext(false)

/** onPoint: 점·막대를 클릭하면 그 점의 x, y, 계열 이름을 넘긴다 (예: 순위 막대 → 그 변수 보기)
 *  onHover: 마우스를 올린 계열의 legendgroup(없으면 이름), 벗어나면 null (예: 군집 지도 → 군집 특징 열 강조) */
export function Plot({ data, layout, height: baseHeight = 280, onPoint, onHover }: {
  data: AnyObj[]; layout?: AnyObj; height?: number; onPoint?: (p: { x: unknown; y: unknown; name: string }) => void
  onHover?: (group: string | null) => void
}) {
  const ref = useRef<HTMLDivElement>(null)
  const expanded = useContext(PlotExpanded)
  const clickRef = useRef(onPoint)
  clickRef.current = onPoint
  const hoverRef = useRef(onHover)
  hoverRef.current = onHover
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
    // 클릭 연결: react()는 같은 div를 재사용하므로 이전 처리기를 지우고 다시 단다 (최신 onPoint는 ref로)
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const gd = el as any
    gd.removeAllListeners?.('plotly_click')
    if (clickRef.current) {
      gd.on?.('plotly_click', (ev: { points?: { x: unknown; y: unknown; data?: { name?: string } }[] }) => {
        const pt = ev.points?.[0]
        if (pt) clickRef.current?.({ x: pt.x, y: pt.y, name: pt.data?.name ?? '' })
      })
    }
    gd.removeAllListeners?.('plotly_hover')
    gd.removeAllListeners?.('plotly_unhover')
    if (hoverRef.current) {
      gd.on?.('plotly_hover', (ev: { points?: { data?: { name?: string; legendgroup?: string } }[] }) => {
        const d = ev.points?.[0]?.data
        hoverRef.current?.(d ? (d.legendgroup || d.name || null) : null)
      })
      gd.on?.('plotly_unhover', () => hoverRef.current?.(null))
    }
  }, [data, layout, height, !!onPoint, !!onHover]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const el = ref.current
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    return () => { if (el) (Plotly as any).purge(el) }
  }, [])

  return <div ref={ref} className={onPoint ? 'plot clickable' : 'plot'} style={{ height }} />
}
