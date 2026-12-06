import { useEffect, useRef, useState } from 'react'
import { ChevronDown, Sparkles } from 'lucide-react'
import { Markdown } from './Markdown'
import { SearchLine } from './SearchLine'
import { cn } from '../lib/utils'

export type TraceItem =
  | { kind: 'step'; text: string }
  | { kind: 'thought'; text: string }

interface ThinkingPanelProps {
  trace?: TraceItem[]
  steps: string[]
  thinking: string
  active: boolean
  contentStarted?: boolean
  seconds?: number
  defaultOpen?: boolean
}

/** A single thinking block inside the timeline; auto-collapses once a later step arrives. */
function ThoughtBlock({ text, hasLaterItem }: { text: string; hasLaterItem: boolean }) {
  const [expanded, setExpanded] = useState(!hasLaterItem)

  useEffect(() => {
    if (hasLaterItem) setExpanded(false)
  }, [hasLaterItem])

  const firstLine = text.trim().split('\n')[0]?.replace(/^[#*\-\s]+/, '').trim() || 'Thought'

  return (
    <div className="my-0.5">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="inline-flex max-w-full items-center gap-1.5 rounded py-0.5 text-[0.76rem] text-faint hover:text-muted transition-colors"
      >
        <ChevronDown
          size={12}
          className={cn('shrink-0 transition-transform', !expanded && '-rotate-90')}
        />
        <span className="font-medium shrink-0">Thought</span>
        {!expanded && (
          <span className="truncate text-faint/80">— {firstLine}</span>
        )}
      </button>
      {expanded && (
        <div className="mt-1 pl-4 text-[0.8rem] leading-relaxed text-muted">
          <Markdown>{text}</Markdown>
        </div>
      )}
    </div>
  )
}

/** ChatGPT-style status: a single live shimmer header with timer, collapsing to "Worked for Ns" when done.
 *  Expands into a single-rail chronological timeline of interleaved steps and thoughts. */
export function ThinkingPanel({
  trace,
  steps,
  thinking,
  active,
  contentStarted = false,
  seconds,
  defaultOpen = false,
}: ThinkingPanelProps) {
  const [open, setOpen] = useState(defaultOpen)
  const [elapsed, setElapsed] = useState(0)
  const previewRef = useRef<HTMLDivElement>(null)
  const expandedRef = useRef<HTMLDivElement>(null)

  const rawItems: TraceItem[] =
    trace && trace.length > 0
      ? trace
      : [
          ...steps.map((text): TraceItem => ({ kind: 'step', text })),
          ...(thinking.trim() ? [{ kind: 'thought' as const, text: thinking }] : []),
        ]
  const items = rawItems.filter((item) => item.text.trim().length > 0)

  // Latest thought text for the collapsed 3-line streaming preview (never falls back to steps).
  let previewThought = ''
  if (trace && trace.length > 0) {
    for (let i = trace.length - 1; i >= 0; i--) {
      if (trace[i].kind === 'thought' && trace[i].text.trim()) {
        previewThought = trace[i].text.trim()
        break
      }
    }
  } else {
    previewThought = thinking.trim()
  }

  // Auto-scroll the 3-line preview to the newest line as thought text streams in.
  useEffect(() => {
    const el = previewRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [previewThought])

  // Auto-scroll the expanded timeline while active & open so the newest step stays visible.
  useEffect(() => {
    if (!active || !open) return
    const el = expandedRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [active, open, items.length, thinking])

  // Auto-collapse once thinking/reading finishes or final answer starts streaming.
  useEffect(() => {
    if (!active || contentStarted) setOpen(false)
  }, [active, contentStarted])

  // Live timer while active; freeze at the final value when done.
  useEffect(() => {
    if (!active) return
    setElapsed(0)
    const start = Date.now()
    const t = window.setInterval(() => setElapsed(Math.floor((Date.now() - start) / 1000)), 500)
    return () => window.clearInterval(t)
  }, [active])

  const hasContent = items.length > 0
  if (!hasContent && !active) return null

  // Last step index in the chronological timeline.
  let lastStepIdx = -1
  for (let i = items.length - 1; i >= 0; i--) {
    if (items[i].kind === 'step') {
      lastStepIdx = i
      break
    }
  }

  // Current phase label = last step in trace (or legacy steps), fallback "Thinking".
  const current =
    lastStepIdx >= 0
      ? items[lastStepIdx].text
      : steps.length > 0
        ? steps[steps.length - 1]
        : 'Thinking'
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

      {/* Collapsed 3-line preview: shown ONLY when actual thought text is streaming. */}
      {active && !open && previewThought && (
        <div
          ref={previewRef}
          className="mt-1 ml-1 h-[3.9rem] overflow-y-auto border-l-2 border-line pl-3 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
        >
          <div className="whitespace-pre-wrap break-words text-[0.82rem] leading-[1.3rem] text-muted">
            {previewThought}
          </div>
        </div>
      )}

      {open && hasContent && (
        <div
          ref={expandedRef}
          className="mt-2 ml-1 max-h-[34vh] overflow-y-auto animate-fade-up border-l-2 border-line pl-3 space-y-0.5 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
        >
          {items.map((item, i) => (
            <div key={`${item.kind}-${i}`}>
              {item.kind === 'step' ? (
                <SearchLine
                  text={item.text}
                  active={active && i === lastStepIdx}
                />
              ) : (
                <ThoughtBlock
                  text={item.text}
                  hasLaterItem={i < items.length - 1}
                />
              )}
              {i < items.length - 1 && (
                <div
                  className="flex w-1.5 flex-col items-center gap-[2.5px] py-0.5"
                  aria-hidden
                >
                  <span className="h-[2px] w-[2px] rounded-full bg-[var(--fg-faint)]/50" />
                  <span className="h-[2px] w-[2px] rounded-full bg-[var(--fg-faint)]/50" />
                  <span className="h-[2px] w-[2px] rounded-full bg-[var(--fg-faint)]/50" />
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}