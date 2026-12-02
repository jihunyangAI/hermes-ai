import { useEffect, useState } from 'react'
import type { Settings } from '../api'
import { api } from '../api'

interface Props {
  onClose: () => void
  onSaved: (msg: string) => void
}

export function SettingsDialog({ onClose, onSaved }: Props) {
  const [s, setS] = useState<Settings | null>(null)
  const [dir, setDir] = useState('')
  const [saveCsv, setSaveCsv] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [picking, setPicking] = useState(false)

  const browse = async () => {
    setPicking(true)
    setError(null)
    try {
      const r = await api.pickFolder(dir.trim() || s?.effective_source_dir || null)
      if (r.path) setDir(r.path)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setPicking(false)
    }
  }

  useEffect(() => {
    api.settings()
      .then((x) => { setS(x); setDir((d) => d || (x.source_dir ?? '')); setSaveCsv(x.save_csv) })
      .catch((e) => setError(e.message))
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const save = async () => {
    setSaving(true)
    setError(null)
    try {
      const x = await api.saveSettings({ source_dir: dir.trim() || null, save_csv: saveCsv })
      setS(x)
      onSaved(`설정을 저장했습니다. 다음 실행부터 ${x.effective_source_dir} 에 저장됩니다.`)
      onClose()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setSaving(false)
    }
  }

  const preview = (dir.trim() || s?.default_source_dir || '').replace(/[\\/]+$/, '')
  const d = new Date()
  const today = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}` // 로컬 날짜 (엔진과 동일)

  return (
    <div className="modal-back" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <div className="modal" role="dialog" aria-label="설정">
        <header>
          <h3>⚙ 설정</h3>
          <button className="x" onClick={onClose} aria-label="닫기">×</button>
        </header>

        <section>
          <label className="field-label">실행 소스 저장 폴더</label>
          <div className="dir-row">
            <input
              value={dir}
              disabled={!s} // 불러오기 전에 입력하면 불러온 값에 덮이므로 잠가 둔다
              placeholder={s ? `기본값: ${s.default_source_dir}` : ''}
              onChange={(e) => setDir(e.target.value)}
              spellCheck={false}
            />
            <button className="primary" onClick={browse} disabled={!s || picking}>
              {picking ? '고르는 중…' : '📁 찾아보기…'}
            </button>
            <button className="ghost" onClick={() => setDir('')} disabled={!dir || picking}>기본값으로</button>
          </div>
          <p className="muted">
            {picking
              ? '폴더 선택 창에서 폴더를 고르세요. 창이 보이지 않으면 작업 표시줄을 확인하세요.'
              : <>[찾아보기]로 고르거나 경로를 직접 입력하세요 (예: <code>D:\분석\Hermes</code>). 폴더가 없으면 만들어 줍니다.</>}
          </p>
          <pre className="tree">{`${preview}
├─ python\\${today}\\random_forest_titanic.py
└─ R\\${today}\\random_forest_titanic.R`}</pre>

          <label className="check">
            <input type="checkbox" checked={saveCsv} onChange={(e) => setSaveCsv(e.target.checked)} />
            <span>소스와 함께 데이터 CSV도 저장 <span className="muted">— 저장된 폴더에서 바로 실행할 수 있습니다. 큰 데이터라면 꺼 두세요.</span></span>
          </label>
        </section>

        {error && <div className="error-box small-box">{error}</div>}

        <footer>
          <button className="ghost" onClick={() => api.openSourceFolder().catch((e) => setError(e.message))}>
            📂 현재 저장 폴더 열기
          </button>
          <span className="spacer" />
          <button className="ghost" onClick={onClose}>취소</button>
          <button className="primary" onClick={save} disabled={saving || !s}>{saving ? '저장 중…' : '저장'}</button>
        </footer>
      </div>
    </div>
  )
}
