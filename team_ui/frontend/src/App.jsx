import { useCallback, useEffect, useState } from 'react'
import Header from './components/Header.jsx'
import WebcamView from './components/WebcamView.jsx'
import StatusBadge from './components/StatusBadge.jsx'
import PredictionCard from './components/PredictionCard.jsx'
import HistoryList from './components/HistoryList.jsx'
import Controls from './components/Controls.jsx'
import ErrorBanner from './components/ErrorBanner.jsx'
import ConnectionBadge from './components/ConnectionBadge.jsx'
import VocabHint from './components/VocabHint.jsx'
import { useSpeechCapture } from './hooks/useSpeechCapture.js'
import { usePredictClient } from './hooks/usePredictClient.js'
import { sequenceToTensor } from './lib/speechCapture.js'
import { fetchVocab } from './lib/api.js'
import { HISTORY_LIMIT } from './constants.js'

// State shape follows DESIGN.md "State (in App)".
//  Week 1 static · Week 2 webcam · Week 3 lip detection · Week 4 speaking capture
//  Week 6: an utterance -> sequenceToTensor -> backend WS -> { word, confidence } -> UI + history
export default function App() {
  const [cameraOn, setCameraOn] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [predicting, setPredicting] = useState(false)
  const [history, setHistory] = useState([])
  const [error, setError] = useState(null)
  const [vocab, setVocab] = useState([])

  const predictClient = usePredictClient({ enabled: cameraOn })

  // Fetch once the backend is actually reachable; retries on every reconnect
  // until it succeeds (harmless no-op once vocab is already loaded).
  useEffect(() => {
    if (predictClient.connState === 'open' && vocab.length === 0) {
      fetchVocab().then(setVocab).catch(() => {})
    }
  }, [predictClient.connState, vocab.length])

  const handleUtterance = useCallback(
    async (sequence) => {
      const tensor = sequenceToTensor(sequence)
      setPredicting(true)
      try {
        // round trip: WebSocket send -> backend preprocessing + model -> reply
        const sentAt = performance.now()
        const res = await predictClient.predict(tensor)
        const latencyMs = Math.round(performance.now() - sentAt)
        setPrediction({ word: res.word, confidence: res.confidence, probs: res.probs, latencyMs })
        setHistory((h) => [
          {
            word: res.word,
            confidence: res.confidence,
            latencyMs,
            time: new Date().toLocaleTimeString(),
          },
          ...h,
        ].slice(0, HISTORY_LIMIT))
      } catch (err) {
        setError(
          err.message === 'backend not connected'
            ? 'Backend not reachable — start it: cd team_ui/backend && uvicorn main:app --port 8000'
            : `Prediction failed: ${err.message}`,
        )
      } finally {
        setPredicting(false)
        speech.ready()
      }
    },
    // predictClient.predict + speech.ready delegate to stable refs
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  )

  const speech = useSpeechCapture({ onUtterance: handleUtterance })

  const status = cameraOn ? speech.status : 'idle'

  function handleStart() {
    setError(null)
    setCameraOn(true)
  }

  function handleCameraError(message) {
    setCameraOn(false)
    speech.reset()
    setError(message)
  }

  function handleStop() {
    setCameraOn(false)
    speech.reset()
  }

  function handleClear() {
  if (window.confirm('Clear all prediction history?')) {
    setHistory([])
  }
}


  return (
    <div className="mx-auto flex min-h-full max-w-5xl flex-col">
      <Header />

      <main className="flex flex-1 flex-col gap-4 p-4 sm:p-5 lg:flex-row">
        {/* Left column - webcam + controls */}
        <section className="flex min-w-0 flex-col gap-3 lg:w-3/5">
          <WebcamView
            cameraOn={cameraOn}
            onReady={() => {}}
            onError={handleCameraError}
            onLipData={speech.feed}
          />
          <Controls
            cameraOn={cameraOn}
            calibrated={speech.calibrated}
            calibrating={speech.status === 'calibrating'}
            onStart={handleStart}
            onStop={handleStop}
            onCalibrate={speech.calibrate}
            onClear={handleClear}
          />
          <ConnectionBadge connState={predictClient.connState} modelKind={predictClient.modelKind} />
          <ErrorBanner message={error} onDismiss={() => setError(null)} />
        </section>

        {/* Right column - status, prediction, history */}
        <aside className="flex min-w-0 flex-col gap-4 lg:w-2/5">
          <div className="card p-4">
            <StatusBadge status={status} />
          </div>
          <div className="card p-4">
            <VocabHint vocab={vocab} />
          </div>
          <div className="card p-4">
            <PredictionCard prediction={prediction} predicting={predicting} vocab={vocab} />
          </div>
          <div className="card p-4">
            <HistoryList history={history} />
          </div>
        </aside>
      </main>

      <footer className="border-t border-line px-5 py-3 text-xs text-slate-600">
        webcam → lip detection → speaking capture → backend prediction
      </footer>
    </div>
  )
}
