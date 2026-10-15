import { useEffect, useRef } from 'react'
import { Layers } from 'lucide-react'
import SourceCard from './SourceCard'

export default function EvidencePanel({ message, messageIndex, activeSource, onSelect }) {
  const refs = useRef([])
  const sources = message?.sources || []

  useEffect(() => {
    if (activeSource != null) refs.current[activeSource]?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }, [activeSource, messageIndex])

  return (
    <aside className="hidden w-[22rem] shrink-0 flex-col border-l border-line bg-sunken/40 xl:flex">
      <div className="border-b border-line px-5 py-4">
        <div className="eyebrow flex items-center gap-1.5">
          <Layers className="h-3.5 w-3.5" />
          Evidence
        </div>
        <p className="mt-1 text-xs text-muted">
          {sources.length
            ? `Top ${sources.length} passages after hybrid search and reranking`
            : 'Passages behind each answer appear here'}
        </p>
      </div>

      <div className="scroll-thin flex-1 space-y-2.5 overflow-y-auto p-4">
        {sources.length === 0 ? (
          <div className="mt-10 px-4 text-center text-sm text-muted">
            <div className="mx-auto mb-3 grid w-24 gap-1.5">
              {[100, 80, 92, 60].map((w, i) => (
                <div key={i} className="h-1.5 rounded-full bg-line" style={{ width: `${w}%` }} />
              ))}
            </div>
            Ask a question to see the source passages it was grounded in.
          </div>
        ) : (
          sources.map((s, i) => (
            <SourceCard
              key={`${messageIndex}-${i}`}
              ref={(el) => (refs.current[i] = el)}
              source={s}
              n={i + 1}
              active={activeSource === i}
              onClick={() => onSelect(messageIndex, activeSource === i ? null : i)}
            />
          ))
        )}
      </div>
    </aside>
  )
}
