import { forwardRef } from 'react'
import { FileText } from 'lucide-react'

// Cross-encoder scores are unbounded logits; squash to 0–1 for the meter.
const relevance = (score) => 1 / (1 + Math.exp(-score))

const SourceCard = forwardRef(function SourceCard({ source, n, active, onClick, compact }, ref) {
  const pct = Math.round(relevance(source.score) * 100)
  const Tag = onClick ? 'button' : 'div'
  return (
    <Tag
      ref={ref}
      onClick={onClick}
      className={`block w-full rounded-xl border text-left transition ${
        active
          ? 'border-accent bg-accent-soft/50 ring-2 ring-accent/20'
          : 'border-line bg-surface hover:border-accent/40'
      } ${compact ? 'p-3' : 'p-3.5'}`}
    >
      <div className="flex items-center gap-2">
        <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded bg-accent font-mono text-[10px] font-semibold text-on-accent">
          {n}
        </span>
        <FileText className="h-3.5 w-3.5 shrink-0 text-muted" />
        <span className="min-w-0 flex-1 truncate text-xs font-medium" title={source.metadata?.doc_name}>
          {source.metadata?.doc_name}
        </span>
        <span className="shrink-0 font-mono text-[10px] text-muted">#{source.metadata?.chunk_index}</span>
      </div>
      <p className={`mt-2 text-[13px] leading-relaxed text-ink/80 ${active ? '' : 'line-clamp-4'}`}>
        {source.text}
      </p>
      <div className="mt-2.5 flex items-center gap-2" title={`Reranker score ${source.score.toFixed(3)}`}>
        <div className="h-1 flex-1 overflow-hidden rounded-full bg-sunken">
          <div className="h-full rounded-full bg-marker" style={{ width: `${pct}%` }} />
        </div>
        <span className="font-mono text-[10px] text-muted">{source.score.toFixed(2)}</span>
      </div>
    </Tag>
  )
})

export default SourceCard
