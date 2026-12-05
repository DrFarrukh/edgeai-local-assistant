import { useEffect, useRef, useState } from 'react'
import { ChevronDown, Sparkles } from 'lucide-react'
import { Markdown } from './Markdown'
import { SearchLine } from './SearchLine'
import { cn } from '../lib/utils'

interface ThinkingPanelProps {
  steps: string[]
  thinking: string
  active: boolean
  seconds?: number
  defaultOpen?: boolean
}

/** ChatGPT-style status: a single bold label that updates, plus a live timer.
 *  Collapses to "Worked for Ns" when done. */
export function ThinkingPanel({ steps, thinking, active, seconds, defaultOpen = false }: ThinkingPanelProps) {
  const [open, setOpen] = useState(defaultOpen)
  const [elapsed, setElapsed] = useState(0)
  const previewRef = useRef<HTMLDivElement>(null)

  // Auto-scroll the 3-line preview to the newest line as text streams in.
  useEffect(() => {
    const el = previewRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [thinking, steps])

  // Live timer while active; freeze at the final value when done.
  useEffect(() => {
    if (!active) return
    setElapsed(0)
    const start = Date.now()
    const t = window.setInterval(() => setElapsed(Math.floor((Date.now() - start) / 1000)), 500)
    return () => window.clearInterval(t)
  }, [active])

  const hasContent = steps.length > 0 || thinking.trim().length > 0
  if (!hasContent && !active) return null

  // Current phase label = last status step (fallback "Thinking").
  const current = steps.length ? steps[steps.length - 1] : 'Thinking'
  const shownSeconds = active ? elapsed : (seconds ?? elapsed)

  return (
    <div className="mb-2">
      <div className="flex items-center gap-2 py-0.5">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          className="group inline-flex items-center gap-1.5 rounded-lg text-[0.85rem] font-medium text-muted hover:text-soft transition-colors"
        >
          <Sparkles size={13} className={active ? 'text-brand-purple' : 'text-brand-purple/80'} />
          {active ? (
            <span className="font-semibold text-app search-shimmer">{current}</span>
          ) : (
            <span>{typeof shownSeconds === 'number' && shownSeconds > 0 ? `Worked for ${shownSeconds}s` : 'Worked'}</span>
          )}
          {hasContent && <ChevronDown size={14} className={cn('transition-transform', open && 'rotate-180')} />}
        </button>
        {active && (
          <span className="text-[0.78rem] tabular-nums text-faint">{shownSeconds}s</span>
        )}
      </div>

      {/* DeepSeek-style: fixed 3-row window that auto-scrolls to the newest text. */}
      {active && !open && (() => {
        const text = (thinking.trim() || steps.join('\n')).trim()
        return text ? (
          <div
            ref={previewRef}
            className="mt-1 ml-1 h-[3.9rem] overflow-y-auto border-l-2 border-line pl-3 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
          >
            <div className="whitespace-pre-wrap break-words text-[0.82rem] leading-[1.3rem] text-muted">{text}</div>
          </div>
        ) : null
      })()}

      {open && (
        <div className="mt-2 ml-1 animate-fade-up border-l-2 border-line pl-3">
          {steps.length > 0 && (
            <div className="mb-1 space-y-0.5">
              {steps.map((step, i) => (
                <SearchLine key={`${i}-${step}`} text={step} active={active && i === steps.length - 1} />
              ))}
            </div>
          )}
          {thinking.trim() && (
            <div className="mt-1 max-h-[45vh] overflow-y-auto text-sm text-soft">
              <Markdown>{thinking}</Markdown>
            </div>
          )}
        </div>
      )}
    </div>
  )
}