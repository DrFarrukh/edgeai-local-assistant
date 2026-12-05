import { useState } from 'react'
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

export function ThinkingPanel({ steps, thinking, active, seconds, defaultOpen = false }: ThinkingPanelProps) {
  const [open, setOpen] = useState(defaultOpen)
  const hasContent = steps.length > 0 || thinking.trim().length > 0
  if (!hasContent) return null

  // DeepSeek-style summary line: "Thought for Ns" / "Researching…"
  const label = active
    ? 'Thinking'
    : typeof seconds === 'number' && seconds > 0
      ? `Thought for ${seconds} second${seconds === 1 ? '' : 's'}`
      : 'Thought process'

  // While collapsed and still thinking, show only the last few lines (fast,
  // auto-scrolling preview). Expanding shows the full trace.
  const fullText = [steps.join('\n'), thinking].filter(Boolean).join('\n\n').trim()
  const previewLines = fullText.split('\n').filter((l) => l.trim())
  const tail = previewLines.slice(-3).join('\n')

  return (
    <div className="mb-2">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="group inline-flex items-center gap-1.5 rounded-lg py-0.5 text-[0.85rem] font-medium text-muted hover:text-soft transition-colors"
      >
        {active ? (
          <Sparkles size={13} className="text-brand-purple" />
        ) : (
          <Sparkles size={13} className="text-brand-purple/80" />
        )}
        {active ? <span className="search-shimmer">{label}…</span> : <span>{label}</span>}
        <ChevronDown size={14} className={cn('transition-transform', open && 'rotate-180')} />
      </button>

      {/* Collapsed + active: show just the latest 3 lines, scrolling fast. */}
      {active && !open && (
        <div className="mt-1 ml-1 max-h-[4.6rem] overflow-hidden border-l-2 border-line pl-3">
          <div className="whitespace-pre-wrap break-words text-[0.82rem] leading-snug text-muted">
            {tail || 'Working…'}
          </div>
        </div>
      )}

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
