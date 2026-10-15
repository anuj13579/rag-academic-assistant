import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, FileText, Loader2, UploadCloud, X } from 'lucide-react'
import { errorMessage, ingestPDF } from '../api/client'
import { slugify } from '../lib/citations'

export default function UploadDialog({ collections, initialCollection, onClose, onUploaded }) {
  const [file, setFile] = useState(null)
  const [name, setName] = useState(initialCollection || '')
  const [touched, setTouched] = useState(!!initialCollection)
  const [drag, setDrag] = useState(false)
  const [stage, setStage] = useState('idle') // idle | uploading | indexing | done
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const inputRef = useRef(null)

  const busy = stage === 'uploading' || stage === 'indexing'
  const slug = slugify(name)
  const nameOk = slug.length >= 3
  const isExisting = collections.includes(slug)

  useEffect(() => {
    const onKey = (e) => e.key === 'Escape' && !busy && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [busy, onClose])

  const pick = (f) => {
    if (!f) return
    if (!f.name.toLowerCase().endsWith('.pdf')) {
      setError('Only PDF files are supported.')
      return
    }
    setError('')
    setFile(f)
    if (!touched) setName(slugify(f.name))
  }

  const submit = async (e) => {
    e.preventDefault()
    if (!file || !nameOk || busy) return
    setError('')
    setStage('uploading')
    setProgress(0)
    try {
      const res = await ingestPDF(slug, file, (p) => {
        setProgress(p)
        if (p >= 1) setStage('indexing')
      })
      setResult(res.data)
      setStage('done')
      setTimeout(() => onUploaded(res.data.collection), 900)
    } catch (err) {
      setError(errorMessage(err, 'Upload failed'))
      setStage('idle')
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center bg-ink/40 p-0 backdrop-blur-sm sm:items-center sm:p-4">
      <div className="absolute inset-0" onClick={() => !busy && onClose()} />
      <form
        onSubmit={submit}
        className="relative w-full max-w-lg animate-rise rounded-t-2xl border border-line bg-surface p-6 shadow-2xl sm:rounded-2xl"
      >
        <div className="mb-5 flex items-start justify-between">
          <div>
            <div className="eyebrow">Ingest</div>
            <h2 className="font-serif text-2xl font-semibold tracking-tight">Add a PDF</h2>
            <p className="mt-1 text-sm text-muted">
              It will be split into overlapping chunks, embedded and indexed for hybrid search.
            </p>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} disabled={busy} aria-label="Close">
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Drop zone */}
        <div
          onClick={() => !busy && inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault()
            setDrag(true)
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDrag(false)
            if (!busy) pick(e.dataTransfer.files?.[0])
          }}
          className={`cursor-pointer rounded-xl border-2 border-dashed px-4 py-8 text-center transition ${
            drag ? 'border-accent bg-accent-soft/50' : 'border-line hover:border-accent/50 hover:bg-sunken/50'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept="application/pdf,.pdf"
            className="hidden"
            onChange={(e) => pick(e.target.files?.[0])}
          />
          {file ? (
            <div className="flex items-center justify-center gap-3">
              <FileText className="h-8 w-8 text-accent" />
              <div className="min-w-0 text-left">
                <div className="truncate text-sm font-medium">{file.name}</div>
                <div className="text-xs text-muted">
                  {(file.size / 1024 / 1024).toFixed(2)} MB · click to change
                </div>
              </div>
            </div>
          ) : (
            <>
              <UploadCloud className="mx-auto h-9 w-9 text-muted" />
              <p className="mt-2 text-sm font-medium">Drop a PDF here, or click to browse</p>
              <p className="text-xs text-muted">Text-based PDFs work best</p>
            </>
          )}
        </div>

        {/* Collection */}
        <label className="mt-5 block">
          <span className="mb-1.5 block text-sm font-medium">Collection</span>
          <input
            list="collection-options"
            value={name}
            onChange={(e) => {
              setName(e.target.value)
              setTouched(true)
            }}
            placeholder="e.g. physics-notes"
            className="field"
            disabled={busy}
          />
          <datalist id="collection-options">
            {collections.map((c) => (
              <option key={c} value={c} />
            ))}
          </datalist>
          <span className="mt-1.5 block text-xs text-muted">
            {name && slug !== name.trim() && nameOk && (
              <>
                Saved as <code className="font-mono text-ink">{slug}</code> ·{' '}
              </>
            )}
            {!name
              ? 'Pick an existing collection or type a new name.'
              : !nameOk
                ? 'Use at least 3 letters or numbers.'
                : isExisting
                  ? 'Adds to an existing collection.'
                  : 'Creates a new collection.'}
          </span>
        </label>

        {error && <p className="mt-4 rounded-lg bg-danger/10 px-3 py-2 text-sm text-danger">{error}</p>}

        {busy && (
          <div className="mt-5">
            <div className="mb-1.5 flex justify-between text-xs text-muted">
              <span>{stage === 'uploading' ? 'Uploading…' : 'Chunking, embedding and indexing…'}</span>
              {stage === 'uploading' && <span className="font-mono">{Math.round(progress * 100)}%</span>}
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-sunken">
              <div
                className={`h-full rounded-full bg-accent transition-all ${stage === 'indexing' ? 'animate-pulse' : ''}`}
                style={{ width: stage === 'indexing' ? '100%' : `${progress * 100}%` }}
              />
            </div>
          </div>
        )}

        {stage === 'done' && result && (
          <p className="mt-5 flex items-center gap-2 rounded-lg bg-accent-soft px-3 py-2 text-sm text-accent">
            <CheckCircle2 className="h-4 w-4" />
            Indexed {result.chunks_indexed} chunks into {result.collection}
          </p>
        )}

        <div className="mt-6 flex justify-end gap-2">
          <button type="button" className="btn-ghost" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="submit" className="btn-primary" disabled={!file || !nameOk || busy || stage === 'done'}>
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <UploadCloud className="h-4 w-4" />}
            {busy ? 'Processing' : 'Upload & index'}
          </button>
        </div>
      </form>
    </div>
  )
}
