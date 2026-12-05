import { useEffect, useId, useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import type { CleanKeep, Column, DatasetPayload, MissingMode, Quality, QualityFix } from '../../api'
import { api, fmt } from '../../api'
import { ChartCard } from './ChartCard'
import type { Badge } from './ChartCard'
import { Empty } from './common'

// ---------------------------------------------------------------- D0 · 데이터 점검 (비정상이 있으면 맨 위에서 알려 줌)
const FIX_LABEL: Record<QualityFix, string> = {
  hidden_na: "빈 값 표기('?', '-', 빈칸 등)를 결측으로",
  numeric_text: '문자로 읽힌 숫자 열을 숫자로',
  inf: '무한대를 결측으로',
  sentinel: '특수 코드(-999 등)를 결측으로',
  labels: '대소문자·공백만 다른 범주 표기를 통일',
  constant: '값이 하나뿐인 열 빼기',
  duplicates: '완전히 같은 행 지우기',
}
const FIX_ORDER: QualityFix[] = ['hidden_na', 'numeric_text', 'inf', 'sentinel', 'labels', 'constant', 'duplicates']
const MISSING_LABEL: Record<MissingMode, string> = {
  keep: '그대로 두기 (모델이 알아서 처리)',
  drop: '빈 칸이 있는 행 지우기',
  impute: '채우기 (수치 중앙값 · 범주 최빈값)',
  impute_flag: "채우기 + 열마다 '_결측' 표시 열 추가",
}
const LEVEL_TEXT = { bad: '심각', warn: '주의', info: '참고' } as const

/** `열 이름`을 코드 글꼴로 */
function ticks(s: string): ReactNode[] {
  return s.split('`').map((part, i) => (i % 2 ? <code key={i}>{part}</code> : part))
}

const FEATURE_RISK = (i: Quality['issues'][number]) => (i.id === 'leakage' || i.id === 'missing_target') && i.level === 'bad'

export function QualityCard({ q, cols, onPick, datasetId, target, keep, onDataset, onNotify, onDropFeature }: {
  q: Quality; cols: Column[]; onPick: (c: string) => void; datasetId: string; target: string; keep?: CleanKeep
  onDataset?: (p: DatasetPayload) => void; onNotify?: (m: string) => void; onDropFeature?: (c: string) => void
}) {
  const missingLinked = q.issues.some((i) => i.id === 'missing_target' && i.level === 'warn')
  const fixable = useMemo(() => FIX_ORDER.filter((f) => q.issues.some((i) => i.fix === f)), [q])
  const hasMissing = cols.some((c) => c.missing > 0) || fixable.some((f) => f !== 'labels' && f !== 'constant' && f !== 'duplicates')
  // 진짜 값을 잃을 수 있는 정리(숫자로 못 읽는 값이 많은 열 변환 · ID 없는 데이터의 중복 행)는 기본으로 체크하지 않음
  const preset = useMemo(() => fixable.filter((f) => q.issues.some((i) => i.fix === f && !i.optional)), [fixable, q])
  const radio = useId()
  const [fixes, setFixes] = useState<QualityFix[]>(preset)
  const [missing, setMissing] = useState<MissingMode>('keep')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [recode, setRecode] = useState<Record<string, Record<string, string>>>({}) // 범주 값 직접 합치기 {열: {원래 값: 새 값}}
  useEffect(() => { setFixes(preset); setMissing('keep'); setErr(''); setRecode({}) }, [preset])
  const nRecode = Object.values(recode).reduce((n, m) => n + Object.values(m).filter((v) => v.trim()).length, 0)
  const recodable = cols.filter((c) => (c.kind === 'categorical' || c.kind === 'boolean') && !c.id_like && (c.top?.length ?? 0) > 1)
  const count = (l: 'bad' | 'warn' | 'info') => q.issues.filter((i) => i.level === l).length
  const badges: Badge[] = q.issues.length
    ? [{ label: '심각', value: `${count('bad')}`, tone: count('bad') ? 'bad' : 'good' }, { label: '주의', value: `${count('warn')}`, tone: count('warn') ? 'warn' : 'good' },
      ...(count('info') ? [{ label: '참고', value: `${count('info')}` }] : [])]
    : [{ label: '점검', value: '이상 없음', tone: 'good' }]
  const out = q.outliers.filter((o) => o.mild > 0).slice(0, 12)
  const known = new Set(cols.map((c) => c.name))
  const run = async () => {
    setBusy(true); setErr('')
    try {
      const p = await api.cleanDataset(datasetId, { target: target || null, fixes, missing, keep: keep ?? { task: 'classification', features: [], algorithm: null }, recode })
      onDataset?.(p)
      onNotify?.(`정리한 사본을 새 데이터셋으로 불러왔습니다 (${p.cleaned?.n_before.toLocaleString()} → ${p.cleaned?.n_after.toLocaleString()}행). 원본 파일은 그대로입니다.`)
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  return (
    <ChartCard wide exportable={false} name="데이터_점검" title="데이터에 이상한 곳이 있나" badges={badges}
      help="올린 데이터를 자동으로 점검합니다: 빈 값을 뜻하는 표기('?', '-', 빈칸), 숫자 열이 문자로 읽힘, 특수 코드(-999 등), 있을 수 없는 음수, 같은 범주의 다른 표기, 값이 하나뿐인 열, 중복 행, 극단값, 결측이 많은 열, 그리고 타겟을 고르면 클래스 불균형, 누수 의심, 결측이 타겟과 관련 있는지(무작위 결측인지)까지. 누수 의심 열은 피처에서 자동으로 뺍니다. 열 이름을 누르면 아래 분포 그래프가 그 열로 바뀝니다. 고칠 수 있는 항목은 '정리한 사본 만들기'로 새 데이터셋을 만들 수 있고, 원본 파일은 바뀌지 않습니다.">
      {q.issues.length === 0 ? <Empty text="눈에 띄는 비정상이 없습니다 ✓ (숨은 결측 표기·특수 코드·중복 행·표기 흔들림·극단값 모두 점검)" /> : (
        <ul className="qc-list">
          {q.issues.map((i, k) => (
            <li key={k} className={`qc-item ${i.level}`}>
              <span className={`qc-level ${i.level}`}>{LEVEL_TEXT[i.level]}</span>
              <div className="qc-body">
                <div className="qc-title">{ticks(i.title)}</div>
                <div className="qc-detail">{ticks(i.detail)}</div>
                {i.columns.length > 1 && (
                  <div className="qc-cols">{i.columns.filter((c) => known.has(c)).slice(0, 12).map((c) => (
                    <button key={c} className="chip" onClick={() => onPick(c)} title="이 열의 분포 보기">{c}</button>
                  ))}</div>
                )}
              </div>
              {i.columns.length === 1 && known.has(i.columns[0]) && (
                <div className="qc-actions">
                  <button className="qc-see" onClick={() => onPick(i.columns[0])} title="이 열의 분포 보기">분포 보기</button>
                  {FEATURE_RISK(i) && onDropFeature && keep && (keep.features.includes(i.columns[0])
                    ? <button className="qc-see qc-drop" onClick={() => { onDropFeature(i.columns[0]); onNotify?.(`'${i.columns[0]}'을(를) 피처에서 뺐습니다.`) }}>피처에서 빼기</button>
                    : <span className="qc-out" title="지금 모델 피처에 들어 있지 않습니다">피처에서 빠짐 ✓</span>)}
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
      {out.length > 0 && (
        <div className="qc-outliers">
          <h4>열별 이상치 <span className="muted">— 상자그림(IQR) 기준, 많은 순. 행을 누르면 분포를 봅니다</span></h4>
          <table className="tbl cmp">
            <thead><tr><th>열</th><th>상자 1.5배 밖</th><th>3배 밖 (극단)</th><th>보통 범위</th></tr></thead>
            <tbody>
              {out.map((o) => (
                <tr key={o.column} className="clickable" onClick={() => onPick(o.column)}>
                  <td>{o.column}{o.log && <span className="muted" title="오른쪽 꼬리가 긴 양수 열이라 로그 눈금에서 판단했습니다"> (로그)</span>}</td>
                  <td>{o.mild.toLocaleString()} <span className="muted">({((o.mild / o.n) * 100).toFixed(1)}%)</span></td>
                  <td className={o.extreme ? 'cell-flag' : ''}>{o.extreme.toLocaleString()}</td>
                  <td className="muted">{fmt(o.lo, 4)} ~ {fmt(o.hi, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {onDataset && (fixable.length > 0 || hasMissing || recodable.length > 0) && (
        <details className="qc-fix">
          <summary>정리한 사본 만들기 <span className="muted">— 고른 항목만 고쳐 새 데이터셋으로 불러옵니다 (원본은 그대로)</span></summary>
          {fixable.length > 0 && (
            <fieldset>
              <legend>고칠 것</legend>
              {fixable.map((f) => (
                <label key={f} className="check">
                  <input type="checkbox" checked={fixes.includes(f)} onChange={(e) => setFixes(e.target.checked ? [...fixes, f] : fixes.filter((x) => x !== f))} />
                  {FIX_LABEL[f]}
                </label>
              ))}
            </fieldset>
          )}
          {recodable.length > 0 && <RecodeBox cols={recodable} recode={recode} onChange={setRecode} />}
          <fieldset>
            <legend>빈 칸(결측) 처리</legend>
            {(Object.keys(MISSING_LABEL) as MissingMode[]).map((m) => (
              <label key={m} className="check">
                <input type="radio" name={radio} checked={missing === m} onChange={() => setMissing(m)} />
                {MISSING_LABEL[m]}{m === 'impute_flag' && missingLinked && onDropFeature && <b className="qc-rec"> (권장 — 비어 있는 행의 타겟이 다름)</b>}
              </label>
            ))}
            <p className="muted">채우기는 데이터 전체의 중앙값·최빈값을 쓰므로 테스트 행 정보가 아주 조금 섞입니다. 비교용으로 쓰고, 모델이 학습 구간만으로 채우는 '그대로 두기'가 기본입니다.
              '_결측' 표시 열은 '비어 있었다는 사실' 자체가 예측에 도움이 될 때 씁니다. 타겟이 빈 행은 지우기·채우기 모두에서 지웁니다.</p>
          </fieldset>
          {err && <div className="bad-text">{err}</div>}
          <button className="primary" onClick={run} disabled={busy || (!fixes.length && missing === 'keep' && !nRecode)}>{busy ? '정리 중…' : '정리해서 새 데이터로 불러오기'}</button>
        </details>
      )}
    </ChartCard>
  )
}

/** 정리한 사본을 불러왔을 때: 무엇을 고쳤는지 */
export function CleanedNote({ cleaned }: { cleaned: NonNullable<DatasetPayload['cleaned']> }) {
  return (
    <div className="qc-cleaned">
      <b>정리한 사본입니다</b> <span className="muted">— 원본 {cleaned.from} · {cleaned.n_before.toLocaleString()} → {cleaned.n_after.toLocaleString()}행</span>
      <ul>{cleaned.log.map((l, i) => <li key={i}>{ticks(l)}</li>)}</ul>
    </div>
  )
}

/** 범주 값 합치기: 약어(M/F)·다른 언어(Seoul/서울)처럼 자동으로 못 찾는 같은 뜻의 값을 직접 묶는다 (값별 개수가 많은 위 20개) */
function RecodeBox({ cols, recode, onChange }: { cols: Column[]; recode: Record<string, Record<string, string>>; onChange: (r: Record<string, Record<string, string>>) => void }) {
  const [col, setCol] = useState(cols[0]?.name ?? '')
  const listId = useId()
  const c = cols.find((x) => x.name === col) ?? cols[0]
  if (!c) return null
  const m = recode[c.name] ?? {}
  const set = (from: string, to: string) => {
    const next = { ...m, [from]: to }
    if (!to.trim()) delete next[from]
    const r = { ...recode, [c.name]: next }
    if (!Object.keys(next).length) delete r[c.name]
    onChange(r)
  }
  const top = c.top ?? []
  const changed = Object.entries(recode).flatMap(([k, mm]) => Object.entries(mm).filter(([, v]) => v.trim()).map(([f, t]) => ({ k, f, t })))
  return (
    <fieldset className="qc-recode">
      <legend>범주 값 합치기 <span className="muted">— 약어·다른 표기(M → 남, Seoul → 서울)를 직접 묶기</span></legend>
      <label className="qc-recode-col">
        열
        <select value={c.name} onChange={(e) => setCol(e.target.value)}>
          {cols.map((x) => <option key={x.name} value={x.name}>{x.name} ({x.unique}종){recode[x.name] ? ' ✎' : ''}</option>)}
        </select>
      </label>
      <datalist id={listId}>{top.map((t) => <option key={t.value} value={t.value} />)}</datalist>
      <table className="tbl qc-recode-tbl">
        <thead><tr><th>지금 값</th><th>개수</th><th>바꿀 값 <span className="muted">(비우면 그대로)</span></th></tr></thead>
        <tbody>
          {top.map((t) => (
            <tr key={t.value} className={m[t.value]?.trim() ? 'qc-recode-on' : ''}>
              <td><code title={JSON.stringify(t.value)}>{t.value.replace(/^\s+|\s+$/g, (w) => '␣'.repeat(w.length)) || '(빈 문자열)'}</code></td>
              <td>{t.count.toLocaleString()}</td>
              <td><input type="text" list={listId} value={m[t.value] ?? ''} placeholder="그대로" aria-label={`${t.value} 바꿀 값`} onChange={(e) => set(t.value, e.target.value)} /></td>
            </tr>
          ))}
        </tbody>
      </table>
      {c.unique > top.length && <p className="muted small">많이 나온 {top.length}종만 보입니다 (전체 {c.unique.toLocaleString()}종).</p>}
      {changed.length > 0 && (
        <p className="small">바꿀 값 {changed.length}개: {changed.slice(0, 8).map(({ k, f, t }) => <span key={`${k}|${f}`} className="chip">{k}: {f} → {t}</span>)}{changed.length > 8 ? ' …' : ''}
          {' '}<button className="link small" onClick={() => onChange({})}>모두 취소</button></p>
      )}
    </fieldset>
  )
}
