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

      {/* Live current activity, shown even when collapsed. */}
      {active && !open && steps.length > 0 && (
        <div className="ml-1 mt-1 border-l-2 border-line pl-3">
          <SearchLine text={steps[steps.length - 1]} active />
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
            <div className="mt-1 text-sm text-soft">
              <Markdown>{thinking}</Markdown>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
