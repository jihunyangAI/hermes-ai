import { useRef, useState } from 'react'
import type { Experiment, Prediction } from '../api'
import { api, fmt } from '../api'

const cell = (v: string | number | boolean | null) =>
  v === null ? '' : typeof v === 'number' && !Number.isInteger(v) ? fmt(v) : String(v) // 정수(ID·날짜)는 그대로

const short = (p: string) => p.split(/[\\/]/).slice(-3).join('\\')

/** 결과 요약 아래: 학습된 모델 저장(zip) · 새 CSV로 예측하기. */
export function ModelPredict({ exp, running, onNotify }: { exp: Experiment; running: boolean; onNotify: (m: string) => void }) {
  const [saved, setSaved] = useState<string | null>(null)
  const [busy, setBusy] = useState<'save' | 'predict' | null>(null)
  const [pred, setPred] = useState<Prediction | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  if (exp.status !== 'success') return null
  if (!exp.has_model) {
    return (
      <div className="model-box muted-box">
        <b>💾 모델 저장 · 🔮 예측하기</b>
        <p className="muted">이 실험에는 저장된 모델이 없습니다. 통계 검정(t-검정·ANOVA 등)이거나 이 기능이 생기기 전에 실행한 실험입니다.
          같은 설정으로 <b>▶ 실행</b>하면 모델이 함께 저장됩니다.</p>
      </div>
    )
  }
  const open = (path: string) => api.openPath(path).catch((e: Error) => onNotify(e.message))
  const save = async () => {
    setBusy('save'); setErr(null)
    try {
      const r = await api.exportModel(exp.id)
      setSaved(r.path)
      onNotify(`모델 저장됨: ${short(r.path)}`)
    } catch (e) { setErr((e as Error).message) } finally { setBusy(null) }
  }
  const predict = async (f: File | undefined) => {
    if (!f) return
    setBusy('predict'); setErr(null); setPred(null)
    try {
      const r = await api.predict(exp.id, f)
      setPred(r)
      onNotify(`예측 완료: ${r.n_predicted.toLocaleString()}행 → ${short(r.path)}`)
    } catch (e) { setErr((e as Error).message) } finally {
      setBusy(null)
      if (fileRef.current) fileRef.current.value = ''
    }
  }
  const predIdx = pred ? pred.columns.indexOf(pred.pred_column) : -1
  return (
    <div className="model-box">
      <div className="mb-head">
        <b>학습된 모델</b>
        <span className="muted">#{exp.id} · 타겟 <code>{exp.target}</code> · 피처 {exp.features?.length ?? 0}개 · 학습 데이터 {exp.result?.n_train?.toLocaleString()}행으로 학습</span>
      </div>
      <div className="mb-btns">
        <button onClick={save} disabled={!!busy}>{busy === 'save' ? '저장 중…' : '💾 모델 저장'}</button>
        <button className="primary" onClick={() => fileRef.current?.click()} disabled={!!busy || running}>
          {busy === 'predict' ? '예측 중…' : '🔮 새 데이터로 예측하기'}
        </button>
        <input ref={fileRef} type="file" accept=".csv,.tsv,.txt" hidden onChange={(e) => predict(e.target.files?.[0])} />
      </div>
      <p className="mb-help muted">
        예측할 CSV에는 학습 때 쓴 열(<span title={exp.features?.join(', ')}>{exp.features?.slice(0, 6).join(', ')}{(exp.features?.length ?? 0) > 6 ? ' …' : ''}</span>)이
        같은 이름으로 있어야 합니다. 타겟 열은 없어도 되고, 있으면 성능도 함께 계산합니다. 새 데이터는 PC 밖으로 나가지 않습니다.
      </p>
      {saved && (
        <p className="mb-saved">✔ 저장: <code>{short(saved)}</code> <button className="link" onClick={() => open(saved)}>폴더 열기</button>
          <span className="muted"> — 모델 + 예측 스크립트(predict.py) + 사용법(README)</span></p>
      )}
      {saved && ['knn', 'svm'].includes(exp.algorithm_id) && (
        <p className="warn-line">⚠ KNN·SVM 모델은 예측에 학습 데이터 행을 직접 쓰므로 모델 파일 안에 학습 데이터 일부가 들어 있습니다. 공유할 때 유의하세요.</p>
      )}
      {err && <p className="mp-err">{err}</p>}
      {pred && (
        <div className="pred-result">
          <div className="pred-head">
            <b>🔮 {pred.file_name}</b> · {pred.n_predicted.toLocaleString()} / {pred.n_rows.toLocaleString()}행 예측
            {pred.distribution && <span> · {Object.entries(pred.distribution).map(([k, v]) => `${k}: ${v.toLocaleString()}`).join(', ')}</span>}
            {pred.stats && pred.stats.mean !== undefined && <span> · 평균 {fmt(pred.stats.mean)} (범위 {fmt(pred.stats.min)} ~ {fmt(pred.stats.max)})</span>}
            {pred.score && (
              <span className="pred-score"> · 정답과 비교({pred.score.n.toLocaleString()}행): {pred.score.accuracy !== undefined
                ? `정확도 ${fmt(pred.score.accuracy)}` : `RMSE ${fmt(pred.score.rmse ?? null)}${pred.score.r2 != null ? `, R² ${fmt(pred.score.r2)}` : ''}`}</span>
            )}
          </div>
          <p className="mb-saved">결과 CSV: <code>{short(pred.path)}</code> <button className="link" onClick={() => open(pred.path)}>폴더 열기</button></p>
          {pred.warnings.map((w, i) => <div key={i} className="warn-line">⚠ {w}</div>)}
          <div className="pred-table">
            <table className="tbl">
              <thead><tr>{pred.columns.map((c, i) => <th key={i} className={i === predIdx ? 'pred-col' : ''}>{c}</th>)}</tr></thead>
              <tbody>
                {pred.preview.slice(0, 20).map((row, r) => (
                  <tr key={r}>{row.map((v, i) => <td key={i} className={i === predIdx ? 'pred-col' : ''}>{cell(v)}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
          {pred.n_rows > 20 && <p className="muted">앞 20행만 보여 줍니다. 전체는 결과 CSV를 여세요.</p>}
        </div>
      )}
    </div>
  )
}
