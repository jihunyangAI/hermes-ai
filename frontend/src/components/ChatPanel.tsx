import { useEffect, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { ChatAction } from '../api'
import { TASK_LABEL } from '../api'
import type { Chat } from '../useChat'

// 안내 문구의 `명령`만 코드 모양으로 (나머지는 이스케이프)
const codeMd = (t: string) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/`([^`]+)`/g, '<code>$1</code>')

// 표(GFM)를 지원하고, 좁은 대화창에서는 표를 가로 스크롤 상자에 넣는다
const MD_COMPONENTS = {
  a: (props: React.ComponentProps<'a'>) => <a {...props} target="_blank" rel="noreferrer" />,
  table: (props: React.ComponentProps<'table'>) => <div className="md-table"><table {...props} /></div>,
}
import { visible } from '../useChat'

interface Props {
  chat: Chat
  datasetReady: boolean
  algoName: (id: string) => string
  onApply: (a: ChatAction) => void
  onScenario: (a: ChatAction, run: boolean) => boolean
  running: boolean
  hidden?: boolean
  compact?: boolean // 데이터 패널의 '목표 정하기' (좁은 칸)
}

const QUICK = [
  '이 결과를 해설해줘',
  '성능을 더 올리려면 어떻게 해야 해?',
  '과적합이나 데이터 누수 위험이 있어?',
  '이 데이터에 맞는 다른 알고리즘을 추천해줘',
]
const GOAL_EXAMPLES = [
  '어떤 변수가 타겟에 영향을 주는지 알고 싶어',
  '타겟을 최대한 정확하게 예측하고 싶어',
  '그룹 사이에 차이가 있는지 검정하고 싶어',
]

export function ChatPanel(p: Props) {
  const { chat } = p
  const [input, setInput] = useState('')
  const bottom = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!p.hidden) bottom.current?.scrollIntoView({ block: 'nearest' })
  }, [chat.msgs, p.hidden])

  const send = (text: string) => {
    if (!text.trim() || chat.busy || !p.datasetReady) return
    setInput('')
    chat.send(text)
  }
  const st = chat.status
  const blocked = st && (!st.available || !st.logged_in)

  return (
    <div className={`chat${p.compact ? ' compact' : ''}`} style={p.hidden ? { display: 'none' } : undefined}>
      {blocked && (
        <div className="chat-banner">
          {st.reason === 'not_installed' ? (
            <>{st.product}가 설치되어 있지 않습니다. <span dangerouslySetInnerHTML={{ __html: codeMd(st.install_hint) }} />{' '}
              맨 위 <b>🤖 모델</b>에서 다른 AI를 고를 수도 있습니다.</>
          ) : (
            <>{st.product} 로그인이 필요합니다. <span dangerouslySetInnerHTML={{ __html: codeMd(st.login_hint) }} />{' '}
              <button className="link" onClick={chat.refreshStatus}>다시 확인</button></>
          )}
        </div>
      )}
      {chat.note && <div className="chat-note">{chat.note}</div>}
      <div className="chat-log">
        {chat.msgs.length === 0 && (
          <div className="chat-empty">
            {p.compact ? (
              <p>무엇을 알고 싶은지 말해 주세요. 헤르메스가 <b>분석 전략</b>과 실행할 수 있는 <b>시나리오</b>를 제안합니다. 데이터 요약만 전달되고 <b>원본 행은 보내지 않습니다</b>.</p>
            ) : (
              <p>
                헤르메스에게 실험에 대해 물어보세요. 현재 데이터 요약·설정·실험 결과가 함께 전달되며 <b>원본 데이터 행은 보내지 않습니다</b>.
                답변은 PC에 로그인된 <b>{st?.label ?? 'Claude'}</b>로 만들어집니다 (맨 위 🤖에서 변경).
              </p>
            )}
            <div className="chips">
              {(p.compact ? GOAL_EXAMPLES : QUICK).map((q) => (
                <button key={q} disabled={!p.datasetReady || chat.busy} onClick={() => (p.compact ? setInput(q) : send(q))}>{q}</button>
              ))}
            </div>
          </div>
        )}
        {chat.msgs.map((m, i) => {
          const scenarios = (m.actions ?? []).map((a, j) => [a, j] as const).filter(([a]) => a.type === 'scenario')
          const settings = (m.actions ?? []).map((a, j) => [a, j] as const).filter(([a]) => a.type.startsWith('set_'))
          const advice = (m.actions ?? []).filter((a) => a.type === 'model_advice')
          return (
            <div key={i} className={`msg ${m.role}${m.error ? ' error' : ''}`}>
              {m.role === 'assistant' && !p.compact && <img className="avatar" src="/favicon.svg" alt="" />}
              <div className="bubble">
                {m.tools && m.tools.length > 0 && (
                  <div className="tools">{m.tools.map((t, j) => <div key={j}>🔎 {t}</div>)}</div>
                )}
                {m.role === 'assistant' ? (
                  <div className="md">
                    <Markdown remarkPlugins={[remarkGfm]} components={MD_COMPONENTS}>
                      {m.pending ? visible(m.text) : m.text}
                    </Markdown>
                    {m.pending && <span className="typing"><i /><i /><i /></span>}
                    {!m.pending && m.model && <div className="msg-model">— {m.model}</div>}
                  </div>
                ) : (
                  <div className="md">{m.text}</div>
                )}
                {scenarios.length > 0 && (
                  <div className="scenarios">
                    {scenarios.map(([a, j], k) => (
                      <div key={j} className={`scenario${m.applied?.[j] ? ' done' : ''}`}>
                        <div className="scn-head"><span className="scn-no">{k + 1}</span><b>{a.title}</b></div>
                        <div className="scn-spec">
                          <span className="badge">{a.algorithm_name}</span>
                          <span>{a.group ? `${a.target} ← 그룹 ${a.group}` : a.target ? `${a.target} · ${TASK_LABEL[a.task ?? 'classification']}` : TASK_LABEL[a.task ?? 'clustering']}</span>
                          {!a.group && <span title={a.features?.join(', ')}>피처 {a.features?.length}개</span>}
                          {!!a.cv_folds && <span>{a.cv_folds}겹 CV</span>}
                          {a.hyperparams && Object.keys(a.hyperparams).length > 0 && (
                            <span>{Object.entries(a.hyperparams).map(([hk, v]) => `${hk}=${v}`).join(', ')}</span>
                          )}
                        </div>
                        {a.reason && <div className="scn-why">{a.reason}</div>}
                        <div className="scn-btns">
                          <button className="primary" disabled={p.running} onClick={() => { if (p.onScenario(a, true)) chat.markApplied(i, j) }}>
                            ▶ 이 시나리오로 실행
                          </button>
                          <button onClick={() => { if (p.onScenario(a, false)) chat.markApplied(i, j) }}>설정만 적용</button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
                {advice.length > 0 && (
                  <div className="muted small advice-note">
                    모델 목록에 이 목표 기준의 추천(★)·비추천(흐리게)을 표시했습니다. 비추천 모델도 직접 고를 수 있습니다.
                  </div>
                )}
                {settings.length > 0 && (
                  <div className="actions">
                    {settings.map(([a, j]) => (
                      <div key={j} className="action">
                        <div>
                          <b>{describe(a, p.algoName)}</b>
                          {a.reason && <span className="muted"> — {a.reason}</span>}
                        </div>
                        <button disabled={m.applied?.[j]} onClick={() => { p.onApply(a); chat.markApplied(i, j) }}>{m.applied?.[j] ? '적용됨' : '적용'}</button>
                      </div>
                    ))}
                    <div className="muted small">적용하면 설정만 바뀝니다. ▶ 실행으로 결과를 확인하세요.</div>
                  </div>
                )}
              </div>
            </div>
          )
        })}
        <div ref={bottom} />
      </div>
      <form className="chat-input" onSubmit={(e) => { e.preventDefault(); send(input) }}>
        <textarea
          value={input}
          placeholder={!p.datasetReady ? '먼저 데이터를 불러오세요'
            : p.compact ? '분석 목표를 적어 주세요 (Enter 전송)' : '질문을 입력하세요 (Enter 전송, Shift+Enter 줄바꿈)'}
          disabled={!p.datasetReady}
          rows={p.compact ? 3 : 2}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(input) }
          }}
        />
        <div className="chat-btns">
          {chat.busy ? (
            <button type="button" className="stop" onClick={chat.stop}>■ 중지</button>
          ) : (
            <button type="submit" disabled={!input.trim() || !p.datasetReady}>보내기</button>
          )}
          <button type="button" className="ghost" onClick={chat.reset} disabled={chat.msgs.length === 0 || chat.busy}>새 대화</button>
        </div>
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
