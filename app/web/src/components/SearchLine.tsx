import { cn } from '../lib/utils'

interface SearchLineProps {
  text: string
  active?: boolean
  className?: string
}

/** Single timeline step row inside ThinkingPanel (no extra border or duplicate shimmer). */
export function SearchLine({ text, active = false, className }: SearchLineProps) {
  return (
    <div className={cn('flex items-center gap-2 py-0.5', className)}>
      <span
        className={cn(
          'h-1.5 w-1.5 shrink-0 rounded-full',
          active ? 'bg-brand-purple animate-pulse' : 'bg-[var(--fg-faint)] opacity-60',
        )}
        aria-hidden
      />
      <span
        className={cn(
          active ? 'text-[0.83rem] font-medium text-app' : 'text-[0.82rem] text-muted',
        )}
      >
        {text}
      </span>
    </div>
  )
}
