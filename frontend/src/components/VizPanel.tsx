import type { CleanKeep, DatasetPayload, Experiment, ExperimentSummary, Task } from '../api'
import { CompareViz } from './viz/CompareViz'
import { DataViz } from './viz/DataViz'
import { ModelViz } from './viz/ModelViz'
import { AskCtx } from './viz/common'

// 시각화 패널: 탭만 고르고, 그래프는 viz/ 아래 파일들이 그린다

type Tab = 'data' | 'model' | 'compare'

interface Props {
  payload: DatasetPayload | null
  target: string
  task: Task
  experiment: Experiment | null
  history: ExperimentSummary[]
  algoName: (id: string) => string
  tab: Tab
  onTab: (t: Tab) => void
  onPick: (id: number) => void
  onAsk: (msg: string) => void // 카드의 '헤르메스에게 묻기'
  onNotify: (msg: string) => void
  onDataset: (p: DatasetPayload) => void // 데이터 점검의 '정리한 사본' 불러오기
  keep: CleanKeep // 정리한 사본에서도 이어 갈 지금 설정
  onDropFeature?: (c: string) => void // 데이터 점검의 '피처에서 빼기' (지도학습일 때만)
}

export function VizPanel(p: Props) {
  return (
    <section className="panel viz-panel">
      <header className="panel-head">
        <span className="step">◆</span>
        <h2>시각화</h2>
        <div className="tabs small">
          <button className={p.tab === 'data' ? 'on' : ''} onClick={() => p.onTab('data')}>데이터 탐색</button>
          <button className={p.tab === 'model' ? 'on' : ''} onClick={() => p.onTab('model')} disabled={!p.experiment}>모델 결과</button>
          <button className={p.tab === 'compare' ? 'on' : ''} onClick={() => p.onTab('compare')} disabled={p.history.length === 0}>실험 비교</button>
        </div>
      </header>
      <div className="viz-body">
        {p.tab === 'data' && <DataViz payload={p.payload} target={p.target} keep={p.keep} onDataset={p.onDataset} onNotify={p.onNotify} onDropFeature={p.onDropFeature} />}
        {p.tab === 'model' && p.experiment && <AskCtx.Provider value={p.onAsk}><ModelViz exp={p.experiment} onNotify={p.onNotify} /></AskCtx.Provider>}
        {p.tab === 'compare' && <CompareViz history={p.history} target={p.target} task={p.task} algoName={p.algoName} onPick={p.onPick} current={p.experiment?.id} />}
      </div>
    </section>
  )
}
