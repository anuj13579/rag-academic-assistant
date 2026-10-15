export default function Logo() {
  return (
    <div className="flex items-center gap-2.5">
      <svg viewBox="0 0 32 32" className="h-8 w-8 shrink-0" aria-hidden="true">
        <rect width="32" height="32" rx="8" className="fill-accent" />
        <path d="M9 9h9a5 5 0 0 1 5 5v9H14a5 5 0 0 1-5-5z" className="fill-on-accent" />
        <path d="M13 14h6M13 18h4" className="stroke-accent" strokeWidth="2" strokeLinecap="round" />
      </svg>
      <div className="leading-tight">
        <div className="font-serif text-[17px] font-semibold tracking-tight">Academic Assistant</div>
        <div className="text-[11px] text-muted">Cited answers from your PDFs</div>
      </div>
    </div>
  )
}
