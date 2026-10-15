import { FileSearch, Layers, Menu, Quote, RefreshCw, UploadCloud, WifiOff } from 'lucide-react'

const STEPS = [
  { icon: UploadCloud, title: 'Upload', text: 'Add lecture notes, papers or bulletins as PDFs.' },
  { icon: FileSearch, title: 'Retrieve', text: 'BM25 + vector search, fused and reranked.' },
  { icon: Quote, title: 'Answer', text: 'DeepSeek writes an answer citing every passage.' },
]

export default function Welcome({ loading, health, hasCollections, onUpload, onRetry, onOpenNav }) {
  return (
    <section className="flex flex-1 flex-col">
      <div className="flex items-center px-4 py-3 lg:hidden">
        <button className="icon-btn" onClick={onOpenNav} aria-label="Open menu">
          <Menu className="h-5 w-5" />
        </button>
      </div>

      <div className="flex flex-1 items-center justify-center px-6 pb-16">
        {loading ? (
          <div className="flex items-center gap-3 text-muted">
            <RefreshCw className="h-4 w-4 animate-spin" />
            Connecting to the backend…
          </div>
        ) : health.state === 'offline' ? (
          <div className="max-w-md animate-rise text-center">
            <WifiOff className="mx-auto h-10 w-10 text-danger" />
            <h2 className="mt-4 font-serif text-2xl font-semibold">Can’t reach the backend</h2>
            <p className="mt-2 text-sm text-muted">
              Start it with <code className="rounded bg-sunken px-1.5 py-0.5 font-mono text-xs">python main.py</code>{' '}
              inside the <code className="font-mono text-xs">backend</code> folder, then retry.
            </p>
            <button className="btn-primary mt-6" onClick={onRetry}>
              <RefreshCw className="h-4 w-4" />
              Retry
            </button>
          </div>
        ) : (
          <div className="w-full max-w-2xl animate-rise">
            <div className="eyebrow">Retrieval-augmented study companion</div>
            <h1 className="mt-2 font-serif text-4xl font-semibold leading-tight tracking-tight sm:text-5xl">
              Read less.
              <br />
              <span className="text-accent">Understand more.</span>
            </h1>
            <p className="mt-4 max-w-lg text-muted">
              {hasCollections
                ? 'Pick a collection from the sidebar to start asking questions, or add another PDF.'
                : 'Upload a PDF and ask questions about it. Every answer is grounded in your document and cites the exact passages it used.'}
            </p>

            <button className="btn-primary mt-7 px-5 py-2.5" onClick={onUpload}>
              <UploadCloud className="h-4 w-4" />
              {hasCollections ? 'Add a PDF' : 'Upload your first PDF'}
            </button>

            <ol className="mt-12 grid gap-3 sm:grid-cols-3">
              {STEPS.map(({ icon: Icon, title, text }, i) => (
                <li key={title} className="rounded-xl border border-line bg-surface p-4">
                  <div className="flex items-center justify-between">
                    <Icon className="h-5 w-5 text-accent" />
                    <span className="font-mono text-[10px] text-muted">0{i + 1}</span>
                  </div>
                  <div className="mt-3 text-sm font-semibold">{title}</div>
                  <div className="mt-1 text-xs leading-relaxed text-muted">{text}</div>
                </li>
              ))}
            </ol>

            <div className="mt-6 flex items-center gap-2 text-xs text-muted">
              <Layers className="h-3.5 w-3.5" />
              Chunks: 800 chars · 150 overlap · reranked with a cross-encoder
            </div>
          </div>
        )}
      </div>
    </section>
  )
}
