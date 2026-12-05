import { useState } from 'react'
import { ChevronRight, Sparkles } from 'lucide-react'
import { Markdown } from './Markdown'
import { SearchLine } from './SearchLine'
import { cn } from '../lib/utils'

interface ThinkingPanelProps {
  steps: string[]
  thinking: string
  active: boolean
  defaultOpen?: boolean
  completeLabel?: string
}

export function ThinkingPanel({
  steps,
  thinking,
  active,
  defaultOpen = true,
  completeLabel,
}: ThinkingPanelProps) {
  const [open, setOpen] = useState(defaultOpen)
  const hasContent = steps.length > 0 || thinking.trim().length > 0
  if (!hasContent) return null

  const label = active
    ? 'Researching'
    : completeLabel ?? (thinking ? 'Thought process' : 'Sources gathered')

  return (
    <div className="mb-2">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="group flex items-center gap-1.5 text-xs font-medium text-white/55 hover:text-white/80 transition-colors"
      >
        <ChevronRight
          size={14}
          className={cn('transition-transform', open && 'rotate-90')}
        />
        {active ? (
          <span className="search-shimmer text-xs">{label}…</span>
        ) : (
          <span className="flex items-center gap-1.5">
            <Sparkles size={12} className="text-brand-purple" />
            {label}
          </span>
        )}
      </button>
      {open && (
        <div className="mt-2 ml-1 animate-fade-up rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2.5">
          {steps.length > 0 && (
            <div className="mb-1 space-y-0.5">
              {steps.map((step, i) => (
                <SearchLine
                  key={`${i}-${step}`}
                  text={step}
                  active={active && i === steps.length - 1}
                />
              ))}
            </div>
          )}
          {thinking.trim() && (
            <div className="mt-1 text-sm text-white/70">
              <Markdown>{thinking}</Markdown>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
