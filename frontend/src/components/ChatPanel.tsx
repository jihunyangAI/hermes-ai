import { useEffect, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import type { AssistantStatus, ChatAction, ChatRequest } from '../api'
import { api, chatStream } from '../api'

interface Msg {
  id?: number
  role: 'user' | 'assistant'
  text: string
  tools?: string[]
  actions?: ChatAction[]
  applied?: boolean[]
  error?: boolean
  pending?: boolean
}

interface Props {
  datasetId: string | null
  experimentId: number | null
  current: ChatRequest['current']
  algoName: (id: string) => string
  onApply: (a: ChatAction) => void
  request: { text: string; nonce: number } | null // 다른 탭(레퍼런스 등)에서 보낸 질문
  hidden: boolean
}

const QUICK = [
  '이 결과를 해설해줘',
  '성능을 더 올리려면 어떻게 해야 해?',
  '과적합이나 데이터 누수 위험이 있어?',
  '이 데이터에 맞는 다른 알고리즘을 추천해줘',
]

// 스트리밍 중에는 설정 변경안 JSON 블록이 화면에 보이지 않게 자른다
const visible = (t: string) => {
  const i = t.indexOf('```hermes-actions')
  return i >= 0 ? t.slice(0, i) : t
}

export function ChatPanel(p: Props) {
  const [status, setStatus] = useState<AssistantStatus | null>(null)
  const [msgs, setMsgs] = useState<Msg[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const session = useRef<string | null>(null)
  const abort = useRef<AbortController | null>(null)
  const bottom = useRef<HTMLDivElement>(null)
  const lastNonce = useRef(0)

  useEffect(() => {
    api.assistantStatus().then(setStatus).catch(() => setStatus(null))
  }, [])
  // 이 데이터셋의 마지막 대화 불러오기 (새로고침해도 유지)
  useEffect(() => {
    if (!p.datasetId) return
    api.chatHistory(p.datasetId)
      .then((h) => {
        if (!h.session_id) return
        session.current = h.session_id
        setMsgs((ms) => (ms.length ? ms : h.messages.map((m) => ({
          id: m.id, role: m.role, text: m.text, tools: m.tools, actions: m.actions, applied: m.applied, error: m.error,
        }))))
      })
      .catch(() => {})
  }, [p.datasetId])
  useEffect(() => () => abort.current?.abort(), [])
  useEffect(() => {
    bottom.current?.scrollIntoView({ block: 'end' })
  }, [msgs])

  const patchLast = (f: (m: Msg) => Msg) => setMsgs((ms) => [...ms.slice(0, -1), f(ms[ms.length - 1])])

  const send = async (text: string) => {
    const q = text.trim()
    if (!q || busy || !p.datasetId) return
    setInput('')
    setBusy(true)
    setMsgs((ms) => [...ms, { role: 'user', text: q }, { role: 'assistant', text: '', tools: [], pending: true }])
    const ctrl = new AbortController()
    abort.current = ctrl
    try {
      await chatStream(
        { dataset_id: p.datasetId, experiment_id: p.experimentId, session_id: session.current, message: q, current: p.current },
        (e) => {
          if (e.type === 'delta') patchLast((m) => ({ ...m, text: m.text + e.text }))
          else if (e.type === 'tool') patchLast((m) => ({ ...m, tools: [...(m.tools ?? []), e.label] }))
          else if (e.type === 'done') {
            session.current = e.session_id
            patchLast((m) => ({ ...m, id: e.message_id, text: e.text, actions: e.actions, applied: e.actions.map(() => false), pending: false }))
          } else if (e.type === 'error') {
            if (e.session_id) session.current = e.session_id
            patchLast((m) => ({ ...m, text: e.message, error: true, pending: false }))
            if (e.message.includes('/login')) api.assistantStatus(true).then(setStatus).catch(() => {})
          }
        },
        ctrl.signal,
      )
      patchLast((m) => (m.pending ? { ...m, pending: false, text: m.text || '(응답 없음)' } : m))
    } catch (err) {
      const stopped = ctrl.signal.aborted
      patchLast((m) => ({ ...m, pending: false, error: !stopped, text: stopped ? visible(m.text) + '\n\n_(중지됨)_' : (err as Error).message }))
    } finally {
      setBusy(false)
      abort.current = null
    }
  }

  // 레퍼런스 탭 등에서 요청한 질문 자동 전송
  useEffect(() => {
    if (p.request && p.request.nonce !== lastNonce.current) {
      lastNonce.current = p.request.nonce
      send(p.request.text)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p.request])

  const apply = (mi: number, ai: number, a: ChatAction) => {
    p.onApply(a)
    const id = msgs[mi]?.id
    if (id) api.chatApplied(id, ai).catch(() => {})
    setMsgs((ms) => ms.map((m, i) => (i === mi ? { ...m, applied: m.applied?.map((v, j) => (j === ai ? true : v)) } : m)))
  }

  const newChat = () => {
    abort.current?.abort()
    session.current = null
    setMsgs([])
  }

  const blocked = status && (!status.available || !status.logged_in)

  return (
    <div className="chat" style={p.hidden ? { display: 'none' } : undefined}>
      {blocked && (
        <div className="chat-banner">
          {status.reason === 'not_installed' ? (
            <>Claude Code가 설치되어 있지 않습니다. <a href="https://claude.com/claude-code" target="_blank" rel="noreferrer">설치</a> 후 로그인하면 헤르메스와 대화할 수 있습니다.</>
          ) : (
            <>Claude Code 로그인이 필요합니다. PowerShell에서 <code>claude</code>를 실행하고 <code>/login</code>으로 로그인한 뒤{' '}
              <button className="link" onClick={() => api.assistantStatus(true).then(setStatus)}>다시 확인</button>을 누르세요.</>
          )}
        </div>
      )}
      <div className="chat-log">
        {msgs.length === 0 && (
          <div className="chat-empty">
            <p>
              헤르메스에게 실험에 대해 물어보세요. 현재 데이터 요약·설정·실험 결과가 함께 전달되며 <b>원본 데이터 행은 보내지 않습니다</b>.
              답변은 PC에 로그인된 Claude Code({status?.model ?? 'sonnet'})로 만들어집니다.
            </p>
            <div className="chips">
              {QUICK.map((q) => (
                <button key={q} disabled={!p.datasetId || busy} onClick={() => send(q)}>{q}</button>
              ))}
            </div>
          </div>
        )}
        {msgs.map((m, i) => (
          <div key={i} className={`msg ${m.role}${m.error ? ' error' : ''}`}>
            {m.role === 'assistant' && <img className="avatar" src="/favicon.svg" alt="" />}
            <div className="bubble">
              {m.tools && m.tools.length > 0 && (
                <div className="tools">{m.tools.map((t, j) => <div key={j}>🔎 {t}</div>)}</div>
              )}
              {m.role === 'assistant' ? (
                <div className="md">
                  <Markdown components={{ a: (props) => <a {...props} target="_blank" rel="noreferrer" /> }}>
                    {m.pending ? visible(m.text) : m.text}
                  </Markdown>
                  {m.pending && <span className="typing"><i /><i /><i /></span>}
                </div>
              ) : (
                <div className="md">{m.text}</div>
              )}
              {m.actions && m.actions.length > 0 && (
                <div className="actions">
                  {m.actions.map((a, j) => (
                    <div key={j} className="action">
                      <div>
                        <b>{describe(a, p.algoName)}</b>
                        {a.reason && <span className="muted"> — {a.reason}</span>}
                      </div>
                      <button disabled={m.applied?.[j]} onClick={() => apply(i, j, a)}>{m.applied?.[j] ? '적용됨' : '적용'}</button>
                    </div>
                  ))}
                  <div className="muted small">적용하면 설정만 바뀝니다. ▶ 실행으로 결과를 확인하세요.</div>
                </div>
              )}
            </div>
          </div>
        ))}
        <div ref={bottom} />
      </div>
      <form className="chat-input" onSubmit={(e) => { e.preventDefault(); send(input) }}>
        <textarea
          value={input}
          placeholder={p.datasetId ? '질문을 입력하세요 (Enter 전송, Shift+Enter 줄바꿈)' : '먼저 데이터를 불러오세요'}
          disabled={!p.datasetId}
          rows={2}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(input) }
          }}
        />
        {busy ? (
          <button type="button" className="stop" onClick={() => abort.current?.abort()}>■ 중지</button>
        ) : (
          <button type="submit" disabled={!input.trim() || !p.datasetId}>보내기</button>
        )}
        <button type="button" className="ghost" onClick={newChat} disabled={msgs.length === 0}>새 대화</button>
      </form>
    </div>
  )
}

function describe(a: ChatAction, algoName: (id: string) => string): string {
  const hp = a.hyperparams && Object.keys(a.hyperparams).length
    ? Object.entries(a.hyperparams).map(([k, v]) => `${k}=${v}`).join(', ')
    : ''
  if (a.type === 'set_algorithm') return `알고리즘 → ${a.algorithm_name ?? algoName(a.algorithm_id ?? '')}${hp ? ` (${hp})` : ''}`
  if (a.type === 'set_hyperparams') return `하이퍼파라미터 → ${hp}`
  return `피처 → ${a.features?.join(', ')}`
}
