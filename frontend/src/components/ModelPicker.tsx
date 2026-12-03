import { useEffect, useRef, useState } from 'react'
import type { AssistantStatus } from '../api'

const STATE = (p: AssistantStatus['providers'][number]) =>
  !p.available ? { cls: 'bad', text: '설치 안 됨' } : !p.logged_in ? { cls: 'warn', text: '로그인 필요' } : { cls: 'ok', text: '사용 가능' }

const code = (t: string) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/`([^`]+)`/g, '<code>$1</code>')

/** 맨 위 바의 AI 모델 표시·선택 (Claude Code · Codex(ChatGPT) · Gemini CLI). */
export default function ModelPicker({ status, onSelect, onRefresh, busy }: {
  status: AssistantStatus | null
  onSelect: (provider: string, model: string) => Promise<unknown>
  onRefresh: () => Promise<unknown>
  busy: boolean
}) {
  const [open, setOpen] = useState(false)
  const [saving, setSaving] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const close = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false) }
    window.addEventListener('mousedown', close)
    return () => window.removeEventListener('mousedown', close)
  }, [open])

  const pick = async (provider: string, model: string) => {
    setSaving(true)
    setErr(null)
    try {
      await onSelect(provider, model)
      setOpen(false)
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setSaving(false)
    }
  }
  const ready = status && status.available && status.logged_in
  return (
    <div className="model-picker" ref={box}>
      <button className={`model-btn${ready ? '' : ' warn'}`} onClick={() => setOpen((o) => !o)}
        title="헤르메스와 대화할 AI 모델을 고릅니다">
        <span className="ico">🤖</span>
        <span className="lbl">{status ? status.label : 'AI 확인 중…'}</span>
        {status && !ready && <span className="dot" title={status.reason === 'not_installed' ? '설치 안 됨' : '로그인 필요'}>!</span>}
        <span className="caret">▾</span>
      </button>
      {open && status && (
        <div className="model-pop">
          <div className="mp-head">
            <b>헤르메스 대화 모델</b>
            <button className="link" onClick={() => onRefresh()}>상태 다시 확인</button>
          </div>
          {status.providers.map((p) => {
            const st = STATE(p)
            const usable = p.available && p.logged_in
            return (
              <div key={p.id} className={`mp-prov${p.id === status.provider ? ' cur' : ''}`}>
                <div className="mp-prov-head">
                  <b>{p.name}</b><span className="muted">{p.vendor} · {p.product}</span>
                  <span className={`mp-state ${st.cls}`}>{st.text}</span>
                </div>
                {!usable && (
                  <p className="mp-hint" dangerouslySetInnerHTML={{ __html: code(p.available ? p.login_hint : p.install_hint) }} />
                )}
                <div className="mp-models">
                  {p.models.map((m) => {
                    const cur = p.id === status.provider && m.id === status.model
                    return (
                      <button key={m.id || 'default'} className={cur ? 'on' : ''} disabled={!usable || saving || busy || cur}
                        onClick={() => pick(p.id, m.id)} title={m.note}>
                        {cur && '✓ '}{m.label}{m.note && <small>{m.note}</small>}
                      </button>
                    )
                  })}
                </div>
                {!p.streams && usable && <p className="mp-note">답변이 글자 단위가 아니라 문단 단위로 한꺼번에 표시됩니다.</p>}
              </div>
            )
          })}
          {err && <p className="mp-err">{err}</p>}
          <p className="mp-foot">
            {busy ? '답변이 끝난 뒤 바꿀 수 있습니다. ' : ''}다른 회사 AI로 바꾸면 새 대화로 시작합니다.
            어떤 AI에도 데이터 원본 행은 보내지 않고 요약·결과만 전달합니다.
          </p>
        </div>
      )}
    </div>
  )
}
