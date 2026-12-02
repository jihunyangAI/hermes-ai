import { useEffect, useState } from 'react'
import type { RunProgress as P } from '../api'
import { api } from '../api'

/** 실행 중인 실험의 진행률·현재 단계·경과 시간 (0.5초마다 엔진에 물어본다). */
export function RunProgress({ label }: { label: string }) {
  const [p, setP] = useState<Extract<P, { running: true }> | null>(null)
  useEffect(() => {
    let alive = true
    const tick = () => api.runProgress().then((x) => { if (alive && x.running) setP(x) }).catch(() => {})
    tick()
    const id = setInterval(tick, 500)
    return () => { alive = false; clearInterval(id) }
  }, [])
  const pct = p?.pct ?? 2
  return (
    <div className="run-progress">
      <div className="rp-head">
        <span className="spinner" />
        <b>{label}</b>
        <span className="rp-step">{p ? p.step : '시작하는 중'}</span>
        <span className="muted rp-time">{p ? `${Math.floor(p.elapsed_sec)}초` : ''}</span>
        <button className="ghost small" onClick={() => api.cancelRun().catch(() => {})}>■ 중지</button>
      </div>
      <div className="rp-bar"><div style={{ width: `${pct}%` }} /></div>
    </div>
  )
}
