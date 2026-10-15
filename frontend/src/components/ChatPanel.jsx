import { useEffect, useRef, useState } from 'react'
import { ArrowUp, Eraser, FilePlus2, FileText, Menu, Sparkles } from 'lucide-react'
import Message from './Message'

const SUGGESTIONS = [
  'Summarise the key points of this document',
  'What are the important dates and deadlines?',
  'List the eligibility criteria mentioned',
  'Explain the main concepts in simple terms',
]

function Thinking() {
  return (
    <div className="flex animate-rise items-center gap-3 py-2 text-sm text-muted">
      <span className="flex gap-1">
        {[0, 1, 2].map((i) => (
          <span
            key={i}
            className="h-1.5 w-1.5 animate-bounce rounded-full bg-accent"
            style={{ animationDelay: `${i * 0.12}s` }}
          />
        ))}
      </span>
      Searching the collection and drafting a cited answer…
    </div>
  )
}

export default function ChatPanel({
  collection,
  documents,
  messages,
  pending,
  busy,
  topK,
  onTopK,
  onAsk,
  onClear,
  onAddPdf,
  onOpenNav,
  onShowSource,
  evidenceIndex,
  llmReady,
}) {
  const [input, setInput] = useState('')
  const endRef = useRef(null)
  const inputRef = useRef(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages.length, pending])

  useEffect(() => {
    inputRef.current?.focus()
  }, [collection])

  useEffect(() => {
    const el = inputRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = Math.min(el.scrollHeight, 180) + 'px'
  }, [input])

  const submit = (text = input) => {
    if (!text.trim() || busy) return
    onAsk(text.trim())
    setInput('')
  }

  const totalChunks = documents.reduce((n, d) => n + d.chunks, 0)

  return (
    <section className="flex min-w-0 flex-1 flex-col">
      {/* Header */}
      <header className="flex items-center gap-3 border-b border-line bg-paper/80 px-4 py-3 backdrop-blur sm:px-6">
        <button className="icon-btn lg:hidden" onClick={onOpenNav} aria-label="Open menu">
          <Menu className="h-5 w-5" />
        </button>
        <div className="min-w-0 flex-1">
          <div className="eyebrow">Collection</div>
          <h1 className="truncate font-serif text-xl font-semibold tracking-tight">{collection}</h1>
        </div>
        <div className="flex items-center gap-1">
          {messages.length > 0 && (
            <button className="btn-ghost" onClick={onClear} title="Clear conversation">
              <Eraser className="h-4 w-4" />
              <span className="hidden sm:inline">Clear</span>
            </button>
          )}
          <button className="btn-ghost" onClick={onAddPdf} title="Add PDF to this collection">
            <FilePlus2 className="h-4 w-4" />
            <span className="hidden sm:inline">Add PDF</span>
          </button>
        </div>
      </header>

      {/* Documents strip */}
      {documents.length > 0 && (
        <div className="scroll-thin flex items-center gap-2 overflow-x-auto border-b border-line px-4 py-2 sm:px-6">
          {documents.map((d) => (
            <span
              key={d.name}
              className="flex shrink-0 items-center gap-1.5 rounded-md border border-line bg-surface px-2 py-1 text-xs"
              title={`${d.chunks} chunks indexed`}
            >
              <FileText className="h-3.5 w-3.5 text-accent" />
              <span className="max-w-[16rem] truncate">{d.name}</span>
              <span className="font-mono text-[10px] text-muted">{d.chunks}</span>
            </span>
          ))}
          <span className="ml-auto shrink-0 pl-2 font-mono text-[10px] text-muted">
            {totalChunks} chunks
          </span>
        </div>
      )}

      {/* Messages */}
      <div className="scroll-thin flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl px-4 py-6 sm:px-6">
          {messages.length === 0 && !pending ? (
            <div className="animate-rise pt-[8vh]">
              <div className="mb-4 inline-flex items-center gap-2 rounded-full bg-accent-soft px-3 py-1 text-xs font-medium text-accent">
                <Sparkles className="h-3.5 w-3.5" />
                Hybrid search · reranked · cited
              </div>
              <h2 className="font-serif text-3xl font-semibold tracking-tight sm:text-4xl">
                What would you like to know?
              </h2>
              <p className="mt-3 max-w-xl text-muted">
                Ask anything about the PDFs in <span className="font-medium text-ink">{collection}</span>.
                Every claim in the answer links back to the passage it came from.
              </p>
              <div className="mt-8 grid gap-2 sm:grid-cols-2">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    onClick={() => submit(s)}
                    disabled={busy}
                    className="rounded-xl border border-line bg-surface px-4 py-3 text-left text-sm transition hover:border-accent/50 hover:bg-accent-soft/40 disabled:opacity-50"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="space-y-6">
              {messages.map((m, i) => (
                <Message
                  key={i}
                  message={m}
                  index={i}
                  inEvidence={i === evidenceIndex}
                  onShowSource={onShowSource}
                />
              ))}
              {pending && <Thinking />}
            </div>
          )}
          <div ref={endRef} />
        </div>
      </div>

      {/* Composer */}
      <div className="border-t border-line bg-paper px-4 pb-4 pt-3 sm:px-6">
        <div className="mx-auto max-w-3xl">
          {!llmReady && (
            <p className="mb-2 rounded-lg bg-marker/20 px-3 py-2 text-xs">
              The backend has no <code className="font-mono">DEEPSEEK_API_KEY</code>. Add it to{' '}
              <code className="font-mono">backend/.env</code> and restart the server.
            </p>
          )}
          <form
            onSubmit={(e) => {
              e.preventDefault()
              submit()
            }}
            className="flex items-end gap-2 rounded-2xl border border-line bg-surface p-2 shadow-sm focus-within:border-accent/60 focus-within:ring-4 focus-within:ring-accent/10"
          >
            <textarea
              ref={inputRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  submit()
                }
              }}
              placeholder={`Ask about ${collection}…`}
              className="max-h-44 min-h-[40px] flex-1 resize-none bg-transparent px-2 py-2 text-[15px] placeholder:text-muted/70 focus:outline-none"
            />
            <button
              type="submit"
              disabled={busy || !input.trim()}
              className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-accent text-on-accent transition hover:bg-accent/90 disabled:opacity-40"
              aria-label="Send"
            >
              <ArrowUp className="h-5 w-5" />
            </button>
          </form>
          <div className="mt-2 flex items-center justify-between text-[11px] text-muted">
            <span>Enter to send · Shift+Enter for a new line</span>
            <label className="flex items-center gap-1.5">
              Passages
              <select
                value={topK}
                onChange={(e) => onTopK(Number(e.target.value))}
                className="rounded-md border border-line bg-surface px-1.5 py-0.5 font-mono text-[11px] text-ink focus:outline-none"
              >
                {[3, 5, 8, 10].map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>
      </div>
    </section>
  )
}
