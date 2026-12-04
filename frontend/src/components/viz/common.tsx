// 시각화 공통: 색의 의미, 빈 상태, 날짜 표시, 작은 통계 도구
import { createContext } from 'react'

/** 색의 의미는 모든 그래프에서 같다: 파랑 = 모델·예측, 황동 = 실제값·기준, 빨강 = 오류·위험·기준선, 회색 = 무작위·유의하지 않음 */
export const C = {
  model: '#3451d1',
  modelSoft: 'rgba(52,81,209,0.14)',
  actual: '#c99a3e',
  actualSoft: 'rgba(201,154,62,0.2)',
  ink: '#18213a',
  train: '#687089',
  bad: '#c43d4e',
  good: '#1e8a6e',
  muted: '#a3a9bb',
  faint: '#c9cedb',
}
export const DIVERGING: [number, string][] = [[0, '#c43d4e'], [0.5, '#f7f7f9'], [1, '#3451d1']]

export function Empty({ text }: { text: string }) {
  return <div className="empty">{text}</div>
}

/** '2026-12-03T21:48:16' → '2026-12-03 21:48' (short: '12/03 21:48') */
export function runDate(iso: string, short = false): string {
  const [d, t = ''] = iso.split('T')
  const hm = t.slice(0, 5)
  return short ? `${d.slice(5).replace('-', '/')} ${hm}` : `${d} ${hm}`
}

/** 표준정규 분위수 (Acklam 근사, 상대오차 1e-9 수준) — 정규 QQ 그림용 */
export function normInv(p: number): number {
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239]
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572]
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416]
  const lo = 0.02425
  if (p < lo) {
    const q = Math.sqrt(-2 * Math.log(p))
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
  }
  if (p > 1 - lo) return -normInv(1 - p)
  const q = p - 0.5, r = q * q
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
}

export function mean(xs: number[]): number { return xs.reduce((s, v) => s + v, 0) / (xs.length || 1) }
export function sd(xs: number[]): number {
  const m = mean(xs)
  return Math.sqrt(xs.reduce((s, v) => s + (v - m) ** 2, 0) / Math.max(1, xs.length - 1))
}

/** 카드끼리 주고받는 작은 공유 상태 (같은 화면의 다른 카드에 마우스 위치를 알릴 때) */
export function makeStore<T>(init: T) {
  let v = init
  const subs = new Set<() => void>()
  return {
    get: () => v,
    set: (n: T) => { if (n !== v) { v = n; subs.forEach((f) => f()) } },
    sub: (f: () => void) => { subs.add(f); return () => { subs.delete(f) } },
  }
}
/** 군집 지도에서 마우스를 올린 묶음 (군집 번호 문자열 또는 '이상치'/'정상') */
export const hoverGroup = makeStore<string | null>(null)
/** 변수 중요도 막대를 클릭하면 부분의존도 카드가 그 변수로 바뀐다 ('실험 번호:변수') */
export const pdpPick = makeStore<string | null>(null)

/** 모델 결과 탭의 카드 '헤르메스에게 묻기' — 있으면 카드에 💬 버튼이 생긴다 */
export const AskCtx = createContext<((msg: string) => void) | null>(null)
