import { cn } from '../lib/utils'

interface SearchLineProps {
  text: string
  active?: boolean
  className?: string
}

/** The Gemini-style animated gradient line used while the assistant searches. */
export function SearchLine({ text, active = false, className }: SearchLineProps) {
  if (!active) {
    return (
      <div className={cn('border-l-2 border-brand-purple/30 pl-2.5 py-0.5 text-sm text-white/60', className)}>
        {text}
      </div>
    )
  }
  return (
    <div className={cn('flex items-center gap-2 py-0.5', className)}>
      <span className="search-spark" aria-hidden />
      <span className="search-shimmer text-sm">{text}</span>
      <span className="inline-flex gap-0.5" aria-hidden>
        <span className="search-dot" />
        <span className="search-dot" />
        <span className="search-dot" />
      </span>
    </div>
  )
}
