import { useEffect, useMemo, useRef, useState } from 'react'
import type { ChangeEvent, DragEvent, ReactNode } from 'react'
import './App.css'

const API_BASE_URL = (import.meta.env.VITE_API_URL ?? '').replace(/\/+$/, '')
const MAX_UPLOAD_BYTES = 20 * 1024 * 1024

type CountEstimate = {
  count: number
  expected_count: number | null
  range_90: [number, number] | null
}

type Detection = {
  class: string
  confidence: number
  calibrated_probability: number | null
  bbox: [number, number, number, number]
}

type DetectionResponse = {
  model: string
  image_size: { width: number; height: number }
  detections: Detection[]
  counts: Record<string, CountEstimate>
  processing_time_ms: number
}

type ModelScores = {
  map50_95: number | null
  precision: number | null
  recall: number | null
  f1: number | null
}

type ModelInfo = {
  name: string
  validation: ModelScores | null
  test: ModelScores | null
  training_data: string | string[] | null
  license: string | null
}

type ModelsResponse = {
  default_model: string | null
  models: ModelInfo[]
}

type ApiErrorPayload = {
  error?: { code?: string; message?: string }
  detail?: { code?: string; message?: string } | string
}

const CLASS_COLORS: Record<string, string> = {
  drone: '#e0a12b',
  military_aircraft: '#2c8b85',
  military_helicopter: '#8064b5',
  military_truck: '#d16e49',
  missile: '#ba5067',
  missile_launcher: '#5378b9',
  tank: '#4d8b57',
  warship: '#397d9d',
}

const FALLBACK_COLORS = [
  '#e0a12b',
  '#2c8b85',
  '#8064b5',
  '#d16e49',
  '#ba5067',
  '#5378b9',
  '#4d8b57',
  '#397d9d',
]

function apiUrl(path: string): string {
  return `${API_BASE_URL}${path}`
}

async function responseError(response: Response): Promise<string> {
  const payload = (await response.json().catch(() => null)) as ApiErrorPayload | null
  if (payload?.error?.message) return payload.error.message
  if (typeof payload?.detail === 'string') return payload.detail
  if (payload?.detail?.message) return payload.detail.message
  return `Request failed (${response.status} ${response.statusText}).`
}

function colorForClass(className: string): string {
  if (CLASS_COLORS[className]) return CLASS_COLORS[className]
  let hash = 0
  for (const character of className) {
    hash = (hash * 31 + character.charCodeAt(0)) >>> 0
  }
  return FALLBACK_COLORS[hash % FALLBACK_COLORS.length]
}

function detectionScore(detection: Detection): number {
  return detection.calibrated_probability ?? detection.confidence
}

function formatPercent(value: number | null | undefined): string {
  return value == null ? '—' : `${(value * 100).toFixed(1)}%`
}

function formatTrainingData(value: ModelInfo['training_data']): string[] {
  if (Array.isArray(value)) return value
  if (typeof value === 'string' && value.trim()) return [value]
  return []
}

function Icon({
  name,
  size = 18,
}: {
  name: 'image' | 'upload' | 'arrow' | 'info' | 'shield' | 'scan' | 'chevron'
  size?: number
}) {
  const common = {
    width: size,
    height: size,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.8,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    'aria-hidden': true as const,
  }

  switch (name) {
    case 'image':
      return (
        <svg {...common}>
          <rect x="3" y="3" width="18" height="18" rx="3" />
          <circle cx="8.5" cy="8.5" r="1.5" />
          <path d="m21 15-5-5L5 21" />
        </svg>
      )
    case 'upload':
      return (
        <svg {...common}>
          <path d="M12 16V4m-5 5 5-5 5 5" />
          <path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" />
        </svg>
      )
    case 'arrow':
      return (
        <svg {...common}>
          <path d="M5 12h14m-6-6 6 6-6 6" />
        </svg>
      )
    case 'info':
      return (
        <svg {...common}>
          <circle cx="12" cy="12" r="9" />
          <path d="M12 11v5m0-8h.01" />
        </svg>
      )
    case 'shield':
      return (
        <svg {...common}>
          <path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z" />
          <path d="m9 12 2 2 4-4" />
        </svg>
      )
    case 'scan':
      return (
        <svg {...common}>
          <path d="M4 8V5a1 1 0 0 1 1-1h3m8 0h3a1 1 0 0 1 1 1v3m0 8v3a1 1 0 0 1-1 1h-3m-8 0H5a1 1 0 0 1-1-1v-3" />
          <path d="M7 12h10" />
        </svg>
      )
    case 'chevron':
      return (
        <svg {...common}>
          <path d="m7 10 5 5 5-5" />
        </svg>
      )
  }
}

function BrandMark() {
  return (
    <div className="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 32 32" fill="none">
        <circle cx="16" cy="16" r="11.5" stroke="currentColor" strokeWidth="1.5" />
        <circle cx="16" cy="16" r="5.5" stroke="currentColor" strokeWidth="1.5" />
        <path d="M16 2v8m0 12v8M2 16h8m12 0h8" stroke="currentColor" strokeWidth="1.5" />
        <circle cx="16" cy="16" r="2" fill="currentColor" />
      </svg>
    </div>
  )
}

function SectionEyebrow({ children }: { children: ReactNode }) {
  return <div className="section-eyebrow">{children}</div>
}

function App() {
  const [page, setPage] = useState<'workspace' | 'about'>('workspace')
  const [modelsResponse, setModelsResponse] = useState<ModelsResponse | null>(null)
  const [modelsLoading, setModelsLoading] = useState(true)
  const [modelsError, setModelsError] = useState<string | null>(null)
  const [selectedModel, setSelectedModel] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [imageDimensions, setImageDimensions] = useState<{ width: number; height: number } | null>(null)
  const [result, setResult] = useState<DetectionResponse | null>(null)
  const [threshold, setThreshold] = useState(0.05)
  const [isDragging, setIsDragging] = useState(false)
  const [isDetecting, setIsDetecting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const models = modelsResponse?.models ?? []
  const selectedModelInfo = models.find((model) => model.name === selectedModel) ?? null

  useEffect(() => {
    const controller = new AbortController()

    async function loadModels() {
      setModelsLoading(true)
      setModelsError(null)
      try {
        const response = await fetch(apiUrl('/api/models'), { signal: controller.signal })
        if (!response.ok) throw new Error(await responseError(response))
        const payload = (await response.json()) as ModelsResponse
        setModelsResponse(payload)
        const initialModel =
          payload.default_model && payload.models.some((model) => model.name === payload.default_model)
            ? payload.default_model
            : payload.models[0]?.name ?? ''
        setSelectedModel(initialModel)
      } catch (caught) {
        if (controller.signal.aborted) return
        setModelsError(caught instanceof Error ? caught.message : 'Could not load available models.')
      } finally {
        if (!controller.signal.aborted) setModelsLoading(false)
      }
    }

    void loadModels()
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!previewUrl) return

    return () => URL.revokeObjectURL(previewUrl)
  }, [previewUrl])

  const visibleDetections = useMemo(
    () => (result?.detections ?? []).filter((detection) => detectionScore(detection) >= threshold),
    [result, threshold],
  )

  const visibleCounts = useMemo(() => {
    const counts: Record<string, number> = {}
    for (const detection of visibleDetections) {
      counts[detection.class] = (counts[detection.class] ?? 0) + 1
    }
    return counts
  }, [visibleDetections])

  const hasCalibratedScores = result?.detections.some(
    (detection) => detection.calibrated_probability !== null,
  ) ?? false

  function chooseFile(nextFile: File | undefined) {
    if (!nextFile) return
    setError(null)
    if (!nextFile.type.startsWith('image/')) {
      setError('Please choose an image file (JPEG, PNG, WebP, or another supported image format).')
      return
    }
    if (nextFile.size > MAX_UPLOAD_BYTES) {
      setError('This image exceeds the API upload limit of 20 MB.')
      return
    }
    const objectUrl = URL.createObjectURL(nextFile)
    setPreviewUrl(objectUrl)
    setFile(nextFile)
    setResult(null)
    setThreshold(0.05)
    setImageDimensions(null)
  }

  function handleInputChange(event: ChangeEvent<HTMLInputElement>) {
    chooseFile(event.target.files?.[0])
    event.target.value = ''
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setIsDragging(false)
    chooseFile(event.dataTransfer.files?.[0])
  }

  async function runDetection() {
    if (!file || !selectedModel) return
    setIsDetecting(true)
    setError(null)
    setResult(null)

    const formData = new FormData()
    formData.append('image', file)
    formData.append('model_name', selectedModel)

    try {
      const response = await fetch(apiUrl('/api/detect'), {
        method: 'POST',
        body: formData,
      })
      if (!response.ok) throw new Error(await responseError(response))
      const payload = (await response.json()) as DetectionResponse
      setResult(payload)
      setImageDimensions(payload.image_size)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Detection request failed.')
    } finally {
      setIsDetecting(false)
    }
  }

  function clearImage() {
  setFile(null)
  setPreviewUrl(null)
  setImageDimensions(null)
  setResult(null)
  setError(null)
  setThreshold(0.05)
  }

  function renderScoreCard(label: string, scores: ModelScores | null) {
    if (!scores) {
      return (
        <div className="score-empty">
          <span>{label}</span>
          <span>Not recorded</span>
        </div>
      )
    }
    return (
      <div className="score-group">
        <div className="score-group-title">{label}</div>
        <div className="score-grid">
          <div><span>mAP50–95</span><strong>{formatPercent(scores.map50_95)}</strong></div>
          <div><span>Precision</span><strong>{formatPercent(scores.precision)}</strong></div>
          <div><span>Recall</span><strong>{formatPercent(scores.recall)}</strong></div>
          <div><span>F1</span><strong>{formatPercent(scores.f1)}</strong></div>
        </div>
      </div>
    )
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <button className="brand" type="button" onClick={() => setPage('workspace')} aria-label="ADMA home">
            <BrandMark />
            <span className="brand-copy">
              <strong>ADMA</strong>
              <small>Autonomous Detection of Military Assets</small>
            </span>
          </button>
          <div className="topbar-right">
            <div className={`api-indicator ${modelsError ? 'offline' : modelsLoading ? 'checking' : 'online'}`}>
              <span className="status-dot" />
              {modelsLoading ? 'Connecting' : modelsError ? 'API unavailable' : 'API connection'}
            </div>
            <nav className="main-nav" aria-label="Main navigation">
              <button
                type="button"
                className={page === 'workspace' ? 'nav-button active' : 'nav-button'}
                onClick={() => setPage('workspace')}
              >
                Workspace
              </button>
              <button
                type="button"
                className={page === 'about' ? 'nav-button active' : 'nav-button'}
                onClick={() => setPage('about')}
              >
                About
              </button>
            </nav>
          </div>
        </div>
      </header>

      <main className="page-container">
        {page === 'workspace' ? (
          <>
            <section className="page-heading">
              <div>
                <SectionEyebrow>IMAGE ANALYSIS WORKSPACE</SectionEyebrow>
                <h1>Detection overview</h1>
                <p>Inspect model outputs, confidence scores and count estimates from a single image.</p>
              </div>
              <div className="heading-tag"><span /> Research interface</div>
            </section>

            <div className="workspace-grid">
              <section className="primary-column">
                <div className="panel image-panel">
                  <div className="panel-heading">
                    <div>
                      <SectionEyebrow>01 / IMAGE INPUT</SectionEyebrow>
                      <h2>Image preview</h2>
                    </div>
                    {file && (
                      <button className="text-button" type="button" onClick={clearImage}>
                        Remove image
                      </button>
                    )}
                  </div>

                  {!file ? (
                    <div
                      className={`upload-zone ${isDragging ? 'dragging' : ''}`}
                      onDragOver={(event) => { event.preventDefault(); setIsDragging(true) }}
                      onDragLeave={() => setIsDragging(false)}
                      onDrop={handleDrop}
                    >
                      <input
                        ref={fileInputRef}
                        className="visually-hidden"
                        type="file"
                        accept="image/*"
                        onChange={handleInputChange}
                        aria-label="Choose an image"
                      />
                      <div className="upload-icon"><Icon name="upload" size={23} /></div>
                      <h3>Drop an image to begin</h3>
                      <p>Drag and drop a photo here, or browse from your device.</p>
                      <button className="button button-secondary" type="button" onClick={() => fileInputRef.current?.click()}>
                        <Icon name="image" size={17} />
                        Choose image
                      </button>
                      <span className="upload-hint">Images up to 20 MB · JPEG, PNG, WebP and more</span>
                    </div>
                  ) : (
                    <>
                      <div className="image-stage-wrap">
                        <div className="image-stage">
                          {previewUrl && (
                            <img
                              src={previewUrl}
                              alt="Selected image for detection"
                              onLoad={(event) => {
                                if (!result) {
                                  setImageDimensions({
                                    width: event.currentTarget.naturalWidth,
                                    height: event.currentTarget.naturalHeight,
                                  })
                                }
                              }}
                            />
                          )}
                          {result && imageDimensions && (
                            <svg
                              className="detection-overlay"
                              viewBox={`0 0 ${imageDimensions.width} ${imageDimensions.height}`}
                              preserveAspectRatio="none"
                              role="img"
                              aria-label={`${visibleDetections.length} visible detection boxes`}
                            >
                              {visibleDetections.map((detection, index) => {
                                const [x1, y1, x2, y2] = detection.bbox
                                const boxWidth = Math.max(0, x2 - x1)
                                const boxHeight = Math.max(0, y2 - y1)
                                const color = colorForClass(detection.class)
                                const score = detectionScore(detection)
                                const label = `${detection.class.replaceAll('_', ' ')} ${score.toFixed(2)}`
                                const labelWidth = Math.max(92, label.length * 9 + 14)
                                const labelY = Math.max(0, y1 - 27)
                                return (
                                  <g key={`${detection.class}-${index}`}>
                                    <rect
                                      x={x1}
                                      y={y1}
                                      width={boxWidth}
                                      height={boxHeight}
                                      fill={`${color}18`}
                                      stroke={color}
                                      strokeWidth={Math.max(2, imageDimensions.width / 900)}
                                      vectorEffect="non-scaling-stroke"
                                    />
                                    <rect x={x1} y={labelY} width={labelWidth} height="25" rx="3" fill={color} />
                                    <text
                                      x={x1 + 7}
                                      y={labelY + 17}
                                      fill="#ffffff"
                                      fontSize="16"
                                      fontWeight="650"
                                    >
                                      {label}
                                    </text>
                                  </g>
                                )
                              })}
                            </svg>
                          )}
                        </div>
                      </div>
                      <div className="file-caption">
                        <div className="file-caption-icon"><Icon name="image" size={16} /></div>
                        <div className="file-caption-copy">
                          <strong>{file.name}</strong>
                          <span>
                            {imageDimensions ? `${imageDimensions.width} × ${imageDimensions.height}px` : 'Loading image dimensions'}
                            {' · '}{(file.size / (1024 * 1024)).toFixed(2)} MB
                          </span>
                        </div>
                        <button className="icon-button" type="button" onClick={() => fileInputRef.current?.click()} aria-label="Choose another image">
                          <Icon name="upload" size={17} />
                        </button>
                        <input
                          ref={fileInputRef}
                          className="visually-hidden"
                          type="file"
                          accept="image/*"
                          onChange={handleInputChange}
                          aria-label="Choose another image"
                        />
                      </div>
                    </>
                  )}
                </div>

                <div className="panel controls-panel">
                  <div className="panel-heading compact-heading">
                    <div>
                      <SectionEyebrow>02 / DETECTION SETTINGS</SectionEyebrow>
                      <h2>Run analysis</h2>
                    </div>
                    <span className="step-chip">Single image</span>
                  </div>
                  <div className="control-row">
                    <label className="field-label" htmlFor="model-select">Detection model</label>
                    <div className="select-wrap">
                      <select
                        id="model-select"
                        value={selectedModel}
                        onChange={(event) => setSelectedModel(event.target.value)}
                        disabled={modelsLoading || models.length === 0}
                      >
                        {models.length === 0 && <option value="">No models available</option>}
                        {models.map((model) => <option key={model.name} value={model.name}>{model.name}</option>)}
                      </select>
                      <Icon name="chevron" size={16} />
                    </div>
                  </div>
                  <div className="action-row">
                    <div className="model-hint">
                      {modelsLoading
                        ? 'Loading available models…'
                        : modelsError
                          ? 'The model list could not be loaded.'
                          : models.length === 0
                            ? 'No trained model checkpoints were found by the API.'
                            : `${models.length} model${models.length === 1 ? '' : 's'} available`}
                    </div>
                    <button
                      className="button button-primary"
                      type="button"
                      onClick={() => void runDetection()}
                      disabled={!file || !selectedModel || isDetecting || modelsLoading}
                    >
                      {isDetecting ? <span className="button-spinner" /> : <Icon name="scan" size={17} />}
                      {isDetecting ? 'Analysing image…' : 'Run detection'}
                      {!isDetecting && <Icon name="arrow" size={16} />}
                    </button>
                  </div>
                  {modelsError && <div className="inline-error">{modelsError}</div>}
                  {error && <div className="error-banner" role="alert">{error}</div>}
                </div>

                <div className="panel results-panel">
                  <div className="panel-heading">
                    <div>
                      <SectionEyebrow>03 / MODEL OUTPUT</SectionEyebrow>
                      <h2>Detection results</h2>
                    </div>
                    {result && <span className="result-count">{result.detections.length} raw detections</span>}
                  </div>

                  {result ? (
                    <>
                      <div className="result-summary">
                        <div>
                          <span className="summary-label">Visible boxes</span>
                          <strong>{visibleDetections.length}<small> / {result.detections.length}</small></strong>
                        </div>
                        <div>
                          <span className="summary-label">Processing time</span>
                          <strong>{result.processing_time_ms.toFixed(1)}<small> ms</small></strong>
                        </div>
                        <div>
                          <span className="summary-label">Model used</span>
                          <strong className="summary-model">{result.model}</strong>
                        </div>
                      </div>

                      <div className="threshold-control">
                        <div className="threshold-heading">
                          <label htmlFor="threshold-slider">Minimum score</label>
                          <strong>{threshold.toFixed(2)}</strong>
                        </div>
                        <input
                          id="threshold-slider"
                          type="range"
                          min="0.05"
                          max="0.99"
                          step="0.01"
                          value={threshold}
                          onChange={(event) => setThreshold(Number(event.target.value))}
                        />
                        <div className="range-labels"><span>0.05 · More boxes</span><span>0.99 · Fewer boxes</span></div>
                        <p>
                          Filters boxes in this browser only. Uses calibrated probability when available;
                          otherwise it uses the detector confidence score. No new API request is made.
                        </p>
                      </div>

                      {visibleDetections.length > 0 && (
                        <div className="class-legend">
                          {[...new Set(visibleDetections.map((detection) => detection.class))].map((className) => (
                            <span key={className}><i style={{ backgroundColor: colorForClass(className) }} />{className.replaceAll('_', ' ')}</span>
                          ))}
                        </div>
                      )}

                      <div className="table-wrap">
                        <table className="counts-table">
                          <thead>
                            <tr>
                              <th>Asset class</th>
                              <th>Boxes shown</th>
                              <th>Expected</th>
                              <th>90% range</th>
                            </tr>
                          </thead>
                          <tbody>
                            {Object.entries(result.counts).sort(([a], [b]) => a.localeCompare(b)).map(([className, estimate]) => (
                              <tr key={className}>
                                <td>
                                  <span className="class-name-cell">
                                    <i style={{ backgroundColor: colorForClass(className) }} />
                                    {className.replaceAll('_', ' ')}
                                  </span>
                                </td>
                                <td className="numeric-cell">{visibleCounts[className] ?? 0}</td>
                                <td className="numeric-cell">{estimate.expected_count == null ? '—' : estimate.expected_count.toFixed(2)}</td>
                                <td className="numeric-cell">
                                  {estimate.range_90 ? `${estimate.range_90[0]}–${estimate.range_90[1]}` : '—'}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <p className="table-note">
                        “Boxes shown” reflects the current slider. Expected counts and 90% intervals are supplied by the API
                        and are available only when calibrated probabilities are configured for that class.
                      </p>
                      {!hasCalibratedScores && (
                        <div className="notice-box">
                          <Icon name="info" size={17} />
                          <span>This model response contains detector confidence scores, not calibrated probabilities.
                            Expected counts and 90% ranges are therefore unavailable.</span>
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="empty-results">
                      <div className="empty-results-icon"><Icon name="scan" size={22} /></div>
                      <strong>No analysis yet</strong>
                      <span>Choose an image and run detection to see boxes, scores and count estimates here.</span>
                    </div>
                  )}
                </div>
              </section>

              <aside className="side-column">
                <div className="panel model-panel">
                  <div className="panel-heading">
                    <div>
                      <SectionEyebrow>MODEL REFERENCE</SectionEyebrow>
                      <h2>Model information</h2>
                    </div>
                    <span className="model-badge">API</span>
                  </div>
                  {selectedModelInfo ? (
                    <>
                      <div className="model-name-block">
                        <span>Selected checkpoint</span>
                        <strong>{selectedModelInfo.name}</strong>
                      </div>
                      <div className="model-scores">
                        {renderScoreCard('Validation scores', selectedModelInfo.validation)}
                        {renderScoreCard('Test scores', selectedModelInfo.test)}
                      </div>
                      <div className="metadata-list">
                        <div className="metadata-item">
                          <span>Training data</span>
                          {formatTrainingData(selectedModelInfo.training_data).length > 0 ? (
                            <div className="metadata-tags">
                              {formatTrainingData(selectedModelInfo.training_data).map((item) => <span key={item}>{item}</span>)}
                            </div>
                          ) : <strong className="muted-value">Not recorded by API</strong>}
                        </div>
                        <div className="metadata-item">
                          <span>License</span>
                          <strong>{selectedModelInfo.license || 'Not recorded by API'}</strong>
                        </div>
                      </div>
                    </>
                  ) : (
                    <div className="model-unavailable">
                      {modelsLoading ? 'Retrieving model information…' : modelsError ? modelsError : 'No trained model is currently exposed by the API.'}
                    </div>
                  )}
                  <div className="model-footnote">
                    Scores are model-level evaluation metrics, not a guarantee of accuracy on an individual image.
                  </div>
                </div>

                <div className="responsible-card">
                  <div className="responsible-icon"><Icon name="shield" size={20} /></div>
                  <div>
                    <span className="responsible-eyebrow">RESPONSIBLE USE</span>
                    <h3>Research, with human judgement.</h3>
                    <p>ADMA can be wrong. Use it for research and education only; never as the sole basis for decisions about people or targets.</p>
                    <button type="button" className="responsible-link" onClick={() => setPage('about')}>
                      Read responsible-use note <Icon name="arrow" size={14} />
                    </button>
                  </div>
                </div>

                <div className="panel workflow-panel">
                  <SectionEyebrow>HOW TO USE</SectionEyebrow>
                  <ol className="workflow-list">
                    <li><span>1</span><div><strong>Add an image</strong><small>Upload or drop a photo.</small></div></li>
                    <li><span>2</span><div><strong>Choose a model</strong><small>Select an available checkpoint.</small></div></li>
                    <li><span>3</span><div><strong>Review the output</strong><small>Adjust the score threshold and inspect counts.</small></div></li>
                  </ol>
                </div>
              </aside>
            </div>
          </>
        ) : (
          <section className="about-page">
            <SectionEyebrow>ABOUT THE PROJECT</SectionEyebrow>
            <h1>Autonomous Detection of Military Assets</h1>
            <p className="about-lead">
              ADMA is a research and education interface for examining computer-vision model outputs
              on images containing military-asset categories.
            </p>
            <div className="about-grid">
              <article className="panel about-card">
                <div className="about-card-number">01</div>
                <h2>What this application does</h2>
                <p>
                  Upload a still image and send it to the configured ADMA detection API. The selected model
                  returns bounding boxes, class labels and detector confidence scores. When calibration
                  data is available, the API can also return calibrated probabilities and count estimates.
                </p>
              </article>
              <article className="panel about-card">
                <div className="about-card-number">02</div>
                <h2>How to read scores</h2>
                <p>
                  Detector confidence is a model score and should not automatically be interpreted as
                  the probability that a detection is correct. A calibrated probability is a separate
                  estimate produced using calibration data. The interface labels and uses the calibrated
                  value when the API provides one; otherwise it displays confidence.
                </p>
              </article>
              <article className="panel about-card">
                <div className="about-card-number">03</div>
                <h2>How to read count ranges</h2>
                <p>
                  The expected count and 90% range are API-provided estimates based on calibrated
                  per-detection probabilities. They may be unavailable when calibration is not configured.
                  “Boxes shown” is a display count and changes when the score slider is adjusted.
                </p>
              </article>
              <article className="panel about-card responsible-about">
                <div className="about-card-number"><Icon name="shield" size={20} /></div>
                <h2>Responsible use</h2>
                <p>
                  This application is for research and education only. Its outputs can be wrong, incomplete
                  or misleading. It must not be the only basis for any decision about people or targets.
                  Do not treat model detections as verified facts or as a substitute for qualified,
                  independent human assessment.
                </p>
              </article>
            </div>
            <button className="button button-primary about-back" type="button" onClick={() => setPage('workspace')}>
              Return to workspace <Icon name="arrow" size={16} />
            </button>
          </section>
        )}
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <span>ADMA <i>·</i> Research interface</span>
          <span>Research and education only · Outputs may be incorrect</span>
        </div>
      </footer>
    </div>
  )
}

export default App
