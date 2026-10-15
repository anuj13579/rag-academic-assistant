import { BookOpen, Library, Moon, Plus, RefreshCw, Sun, Trash2, X } from 'lucide-react'
import Logo from './Logo'

function StatusLine({ health }) {
  const { state, llm } = health
  const dot =
    state === 'online' ? (llm ? 'bg-emerald-500' : 'bg-amber-500') : state === 'offline' ? 'bg-danger' : 'bg-muted'
  const label =
    state === 'checking'
      ? 'Connecting…'
      : state === 'offline'
        ? 'Backend offline'
        : llm
          ? 'Online · DeepSeek ready'
          : 'Online · API key missing'
  return (
    <div className="flex items-center gap-2 text-xs text-muted">
      <span className={`h-2 w-2 rounded-full ${dot}`} />
      {label}
    </div>
  )
}

export default function Sidebar({
  open,
  onClose,
  collections,
  selected,
  onSelect,
  onDelete,
  onUpload,
  onRefresh,
  health,
  dark,
  onToggleTheme,
  chats,
}) {
  return (
    <>
      {open && <div className="fixed inset-0 z-30 bg-ink/30 lg:hidden" onClick={onClose} />}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col border-r border-line bg-surface transition-transform lg:static lg:translate-x-0 ${
          open ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between px-5 pb-4 pt-5">
          <Logo />
          <button className="icon-btn lg:hidden" onClick={onClose} aria-label="Close menu">
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="px-4">
          <button className="btn-primary w-full" onClick={onUpload}>
            <Plus className="h-4 w-4" />
            Add a PDF
          </button>
        </div>

        <div className="mt-6 flex items-center justify-between px-5">
          <span className="eyebrow flex items-center gap-1.5">
            <Library className="h-3.5 w-3.5" />
            Collections
          </span>
          <button className="icon-btn h-7 w-7" onClick={onRefresh} title="Refresh" aria-label="Refresh">
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>

        <nav className="scroll-thin mt-2 flex-1 space-y-0.5 overflow-y-auto px-3 pb-4">
          {collections.length === 0 && (
            <p className="px-2 py-3 text-sm text-muted">Nothing here yet. Add a PDF to create your first collection.</p>
          )}
          {collections.map((name) => {
            const active = name === selected
            const count = (chats[name] || []).filter((m) => m.role === 'user').length
            return (
              <div
                key={name}
                className={`group relative flex items-center rounded-lg transition-colors ${
                  active ? 'bg-accent-soft text-ink' : 'text-ink/80 hover:bg-sunken'
                }`}
              >
                {active && <span className="absolute inset-y-2 left-0 w-0.5 rounded-full bg-accent" />}
                <button
                  onClick={() => onSelect(name)}
                  className="flex min-w-0 flex-1 items-center gap-2.5 px-3 py-2 text-left text-sm"
                >
                  <BookOpen className={`h-4 w-4 shrink-0 ${active ? 'text-accent' : 'text-muted'}`} />
                  <span className="truncate font-medium">{name}</span>
                  {count > 0 && (
                    <span className="ml-auto rounded-full bg-sunken px-1.5 font-mono text-[10px] text-muted">
                      {count}
                    </span>
                  )}
                </button>
                <button
                  onClick={() => onDelete(name)}
                  className="mr-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-muted hover:bg-danger/10 hover:text-danger focus-visible:opacity-100 lg:opacity-0 lg:group-hover:opacity-100"
                  title={`Delete ${name}`}
                  aria-label={`Delete ${name}`}
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            )
          })}
        </nav>

        <div className="flex items-center justify-between border-t border-line px-5 py-3">
          <StatusLine health={health} />
          <button className="icon-btn" onClick={onToggleTheme} aria-label="Toggle theme" title="Toggle theme">
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </aside>
    </>
  )
}
