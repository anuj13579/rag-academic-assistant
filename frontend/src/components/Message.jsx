import { useMemo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { AlertTriangle, Check, ChevronDown, Copy, Quote } from 'lucide-react'
import { findSourceIndex, linkCitations, parseCiteHref } from '../lib/citations'
import SourceCard from './SourceCard'

function CopyButton({ text }) {
  const [done, setDone] = useState(false)
  return (
    <button
      className="icon-btn h-7 w-7"
      title="Copy answer"
      aria-label="Copy answer"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text)
          setDone(true)
          setTimeout(() => setDone(false), 1500)
        } catch {}
      }}
    >
      {done ? <Check className="h-3.5 w-3.5 text-accent" /> : <Copy className="h-3.5 w-3.5" />}
    </button>
  )
}

export default function Message({ message, index, inEvidence, onShowSource }) {
  const [showInline, setShowInline] = useState(false)
  const sources = message.sources || []

  const components = useMemo(
    () => ({
      a({ href, children }) {
        const cite = parseCiteHref(href)
        if (!cite) {
          return (
            <a href={href} target="_blank" rel="noreferrer" className="text-accent underline underline-offset-2">
              {children}
            </a>
          )
        }
        const i = findSourceIndex(sources, cite)
        const label = `${cite.doc}, chunk ${cite.chunk}`
        return (
          <button
            type="button"
            title={i >= 0 ? `Source ${i + 1}: ${label}` : label}
            onClick={() => {
              if (i < 0) return
              onShowSource(index, i)
              setShowInline(true)
            }}
            className={`mx-0.5 inline-flex h-[18px] min-w-[18px] -translate-y-px items-center justify-center rounded px-1 align-middle font-mono text-[10px] font-medium leading-none transition ${
              i >= 0
                ? 'bg-accent-soft text-accent hover:bg-accent hover:text-on-accent'
                : 'bg-sunken text-muted'
            }`}
          >
            {i >= 0 ? i + 1 : `c${cite.chunk}`}
          </button>
        )
      },
    }),
    [sources, index, onShowSource]
  )

  if (message.role === 'user') {
    return (
      <div className="flex animate-rise justify-end">
        <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-ink px-4 py-2.5 text-[15px] text-paper">
          {message.content}
        </div>
      </div>
    )
  }

  if (message.error) {
    return (
      <div className="flex animate-rise items-start gap-3 rounded-xl border border-danger/30 bg-danger/5 px-4 py-3 text-sm text-danger">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
        <span>{message.content}</span>
      </div>
    )
  }

  return (
    <article
      className={`animate-rise rounded-2xl border bg-surface px-5 py-4 transition-colors ${
        inEvidence ? 'border-accent/40' : 'border-line'
      }`}
    >
      <div className="mb-2 flex items-center justify-between">
        <span className="eyebrow flex items-center gap-1.5">
          <Quote className="h-3 w-3" />
          Answer
        </span>
        <CopyButton text={message.content} />
      </div>

      <div className="prose-answer">
        <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
          {linkCitations(message.content)}
        </ReactMarkdown>
      </div>

      {sources.length > 0 && (
        <div className="mt-4 border-t border-line pt-3">
          <div className="flex items-center gap-3">
            <button
              onClick={() => onShowSource(index, null)}
              className="hidden text-xs font-medium text-accent hover:underline xl:inline"
            >
              {inEvidence ? `Showing ${sources.length} sources →` : `View ${sources.length} sources →`}
            </button>
            <button
              onClick={() => setShowInline((s) => !s)}
              className="flex items-center gap-1 text-xs font-medium text-accent xl:hidden"
            >
              <ChevronDown className={`h-3.5 w-3.5 transition-transform ${showInline ? 'rotate-180' : ''}`} />
              {sources.length} sources
            </button>
          </div>
          {showInline && (
            <div className="mt-3 space-y-2 xl:hidden">
              {sources.map((s, i) => (
                <SourceCard key={i} source={s} n={i + 1} compact />
              ))}
            </div>
          )}
        </div>
      )}
    </article>
  )
}
