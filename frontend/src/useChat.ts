import { useCallback, useEffect, useRef, useState } from 'react'
import type { AssistantStatus, ChatAction, ChatRequest } from './api'
import { api, chatStream } from './api'

export interface Msg {
  id?: number
  role: 'user' | 'assistant'
  text: string
  tools?: string[]
  actions?: ChatAction[]
  applied?: boolean[]
  error?: boolean
  pending?: boolean
  model?: string // 답한 AI 모델 표시 이름
}

export type Chat = ReturnType<typeof useChat>

// 스트리밍 중에는 설정 변경안 JSON 블록이 화면에 보이지 않게 자른다
export const visible = (t: string) => {
  const i = t.indexOf('```hermes-actions')
  return i >= 0 ? t.slice(0, i) : t
}

/** 헤르메스 대화 상태. 데이터 패널(목표 정하기)과 결과 패널(대화 탭)이 같은 대화를 공유한다. */
export function useChat(datasetId: string | null, experimentId: number | null, current: ChatRequest['current']) {
  const [status, setStatus] = useState<AssistantStatus | null>(null)
  const [msgs, setMsgs] = useState<Msg[]>([])
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null) // 다른 AI와 나눈 지난 대화를 불러왔을 때 안내
  const providerRef = useRef<string | null>(null)
  providerRef.current = status?.provider ?? null
  const session = useRef<string | null>(null)
  const abort = useRef<AbortController | null>(null)
  const ctx = useRef({ datasetId, experimentId, current })
  const msgsRef = useRef<Msg[]>([])
  msgsRef.current = msgs
  ctx.current = { datasetId, experimentId, current }

  useEffect(() => {
    api.assistantStatus().then(setStatus).catch(() => setStatus(null))
  }, [])
  // 데이터셋이 바뀌면 그 데이터셋의 마지막 대화를 불러온다 (새로고침해도 유지)
  const supersede = () => {
    const c = abort.current
    abort.current = null // 먼저 비워 두면 끊긴 요청의 늦은 콜백이 새 대화를 건드리지 않는다
    c?.abort()
  }
  useEffect(() => {
    supersede()
    setBusy(false)
    session.current = null
    setMsgs([])
    setNote(null)
    if (!datasetId) return
    let alive = true
    api.chatHistory(datasetId)
      .then((h) => {
        // 기록이 오기 전에 이미 새 질문을 보냈다면 기록(과 그 세션)은 쓰지 않는다
        if (!alive || !h.session_id || session.current || abort.current || msgsRef.current.length) return
        // 다른 AI와 나눈 대화는 보여 주기만 하고 이어 가지 않는다 (다음 질문은 새 대화)
        if (h.other_provider) setNote(`지난 대화는 ${h.other_provider}와 나눈 것입니다. 새 질문은 지금 모델로 새 대화를 시작합니다.`)
        else session.current = h.session_id
        setMsgs(h.messages.map((m) => ({
          id: m.id, role: m.role, text: m.text, tools: m.tools, actions: m.actions, applied: m.applied, error: m.error, model: m.model_label,
        })))
      })
      .catch(() => {})
    return () => { alive = false }
  }, [datasetId])
  useEffect(() => () => supersede(), [])

  // 마지막 메시지가 응답 대기 중인 헤르메스 메시지일 때만 고친다
  const patchLast = (f: (m: Msg) => Msg) => setMsgs((ms) => {
    const last = ms[ms.length - 1]
    return last && last.role === 'assistant' && last.pending ? [...ms.slice(0, -1), f(last)] : ms
  })

  const send = useCallback(async (text: string): Promise<boolean> => {
    const q = text.trim()
    const { datasetId: ds, experimentId: exp, current: cur } = ctx.current
    if (!q || abort.current || !ds) return false
    setBusy(true)
    setNote(null)
    setMsgs((ms) => [...ms, { role: 'user', text: q }, { role: 'assistant', text: '', tools: [], pending: true }])
    const ctrl = new AbortController()
    abort.current = ctrl
    try {
      await chatStream(
        { dataset_id: ds, experiment_id: exp, session_id: session.current, message: q, current: cur },
        (e) => {
          if (abort.current !== ctrl) return // 데이터셋 전환·새 대화로 대체된 요청
          if (e.type === 'delta') patchLast((m) => ({ ...m, text: m.text + e.text }))
          else if (e.type === 'tool') patchLast((m) => ({ ...m, tools: [...(m.tools ?? []), e.label] }))
          else if (e.type === 'done') {
            session.current = e.session_id
            patchLast((m) => ({ ...m, id: e.message_id, text: e.text, actions: e.actions, applied: e.actions.map(() => false), pending: false, model: e.model_label }))
          } else if (e.type === 'error') {
            if (e.session_id) session.current = e.session_id
            patchLast((m) => ({ ...m, text: e.message, error: true, pending: false }))
            if (e.message.includes('/login')) api.assistantStatus(true).then(setStatus).catch(() => {})
          }
        },
        ctrl.signal,
      )
      if (abort.current === ctrl) patchLast((m) => ({ ...m, pending: false, text: m.text || '(응답 없음)' }))
    } catch (err) {
      if (abort.current !== ctrl) return true
      const stopped = ctrl.signal.aborted
      setMsgs((ms) => {
        const last = ms[ms.length - 1]
        if (!last?.pending) return ms
        // 아무 답도 오기 전에 중지했으면 질문까지 지운다 (엔진도 기록하지 않음)
        if (stopped && !visible(last.text).trim()) return ms.slice(0, -2)
        return [...ms.slice(0, -1), { ...last, pending: false, error: !stopped,
          text: stopped ? visible(last.text).trim() + '\n\n_(답변 도중 중지됨)_' : (err as Error).message }]
      })
    } finally {
      if (abort.current === ctrl) {
        abort.current = null
        setBusy(false)
      }
    }
    return true
  }, [])

  const markApplied = useCallback((mi: number, ai: number) => {
    const id = msgsRef.current[mi]?.id
    if (id) api.chatApplied(id, ai).catch(() => {})
    setMsgs((ms) => ms.map((m, i) => (i === mi ? { ...m, applied: m.applied?.map((v, j) => (j === ai ? true : v)) } : m)))
  }, [])

  const stop = useCallback(() => abort.current?.abort(), [])
  const reset = useCallback(() => {
    supersede()
    setBusy(false)
    session.current = null
    setNote(null)
    setMsgs([])
  }, [])
  const refreshStatus = useCallback(() => api.assistantStatus(true).then(setStatus).catch(() => {}), [])
  // 다른 AI의 대화 세션은 이어 갈 수 없으므로, 모델을 바꾸면 새 대화로 시작한다 (예전 대화는 화면에서만 지움)
  const selectModel = useCallback(async (provider: string, model: string) => {
    const before = providerRef.current
    const st = await api.setAssistantModel(provider, model)
    const changedProvider = before !== null && st.provider !== before
    setStatus(st)
    if (changedProvider) {
      supersede()
      setBusy(false)
      session.current = null
      setMsgs([])
    }
    return st
  }, [])

  return { status, msgs, busy, note, send, stop, reset, markApplied, refreshStatus, selectModel }
}

/** 가장 최근 답변의 모델 평가 (목표에 비춰 추천 / 비추천). 새 목표를 말하면 갱신된다. */
export function latestAdvice(msgs: Msg[]): Record<string, { level: 'recommended' | 'not_recommended'; reason: string }> {
  for (let i = msgs.length - 1; i >= 0; i--) {
    const adv = (msgs[i].actions ?? []).filter((a) => a.type === 'model_advice')
    if (adv.length) return Object.fromEntries(adv.map((a) => [a.algorithm_id!, { level: a.level!, reason: a.reason }]))
  }
  return {}
}
