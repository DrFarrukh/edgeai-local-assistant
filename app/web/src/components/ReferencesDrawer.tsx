import { X, Globe, Search, Link2 } from 'lucide-react'
import type { Source } from '../lib/types'

interface Props {
  open: boolean
  onClose: () => void
  sources: Source[]
  steps: string[]
}

/** DeepSeek-style right-hand panel grouping web sources and search steps. */
export function ReferencesDrawer({ open, onClose, sources, steps }: Props) {
  return (
    <>
      {/* Dim only on small screens; desktop keeps the window interactive (no blur/dim lag) */}
      {open && <div className="fixed inset-0 z-30 bg-black/20 lg:hidden" onClick={onClose} />}
      <aside
        className={[
          'fixed bottom-3 right-3 top-3 z-40 flex w-[340px] max-w-[88vw] flex-col overflow-hidden rounded-3xl border border-line bg-surface shadow-2xl shadow-black/25 transition-transform',
          open ? 'translate-x-0' : 'translate-x-[calc(100%+1rem)]',
        ].join(' ')}
      >
        <div className="flex items-center justify-between rounded-t-3xl border-b border-line bg-gradient-to-r from-brand-blue/10 to-transparent px-4 py-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-app">
            <Globe size={15} className="text-brand-blue" />
            References
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-muted hover:bg-surfacehover hover:text-app"
            title="Hide references"
          >
            <X size={16} />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-3 py-3">
          {steps.length > 0 && (
            <section className="mb-4">
              <div className="mb-1.5 flex items-center gap-1.5 px-1 text-[0.8rem] font-semibold uppercase tracking-wide text-faint">
                <Search size={12} /> Search steps
              </div>
              <div className="space-y-0.5">
                {steps.map((s, i) => (
                  <div key={i} className="rounded-lg px-2 py-1 text-[0.85rem] text-soft">
                    {s}
                  </div>
                ))}
              </div>
            </section>
          )}

          <section>
            <div className="mb-1.5 flex items-center gap-1.5 px-1 text-[0.8rem] font-semibold uppercase tracking-wide text-faint">
              <Link2 size={12} /> Sources ({sources.length})
            </div>
            {sources.length === 0 ? (
              <div className="px-2 py-3 text-sm text-muted">No sources yet. Ask a question with web search on.</div>
            ) : (
              <div className="space-y-1.5">
                {sources.map((s, i) => (
                  <a
                    key={`${s.url}-${i}`}
                    href={s.url}
                    target="_blank"
                    rel="noreferrer noopener"
                    className="block rounded-lg border border-line bg-surface2 px-3 py-2 hover:border-brand-blue/40 transition-colors"
                  >
                    <div className="line-clamp-1 text-sm font-medium text-brand-blue/90">
                      {i + 1}. {s.title || s.url}
                    </div>
                    {s.snippet && (
                      <div className="mt-0.5 line-clamp-2 text-[0.78rem] text-muted">{s.snippet}</div>
                    )}
                    <div className="mt-0.5 line-clamp-1 text-[0.72rem] text-faint">{s.url}</div>
                  </a>
                ))}
              </div>
            )}
          </section>
        </div>
      </aside>
    </>
  )
}
