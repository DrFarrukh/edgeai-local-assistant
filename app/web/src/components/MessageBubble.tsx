import { useState } from 'react'
import { Globe, Volume2, ImageIcon, AudioLines } from 'lucide-react'
import { Markdown } from './Markdown'
import { ThinkingPanel } from './ThinkingPanel'
import { base64ToDataUrl, formatStats } from '../lib/utils'
import { cn } from '../lib/utils'
import type { GenerationStats, Source } from '../lib/types'

export interface UIMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  // User-only media (for replay)
  media?: { kind: 'image' | 'audio'; name: string; data: string }[]
  // Assistant-only
  thinking?: string
  steps?: string[]
  sources?: Source[]
  stats?: GenerationStats
}

interface MessageBubbleProps {
  message: UIMessage
  contextWindow: number
  streaming?: boolean
  activeSteps?: string[]
  onSpeak?: (text: string) => void
}

export function MessageBubble({
  message,
  contextWindow,
  streaming,
  activeSteps,
  onSpeak,
}: MessageBubbleProps) {
  const [sourcesOpen, setSourcesOpen] = useState(false)
  const isUser = message.role === 'user'

  if (isUser) {
    return (
      <div className="flex justify-end animate-fade-up">
        <div className="max-w-[78%] rounded-2xl rounded-br-md bg-brand-blue/15 border border-brand-blue/20 px-4 py-2.5">
          {message.content ? (
            <div className="whitespace-pre-wrap break-words text-[0.95rem] leading-relaxed">
              {message.content}
            </div>
          ) : (
            <div className="text-sm italic text-white/50">(attachment only)</div>
          )}
          {message.media && message.media.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-2">
              {message.media.map((m, i) =>
                m.kind === 'audio' ? (
                  <div key={i} className="flex items-center gap-2 rounded-lg bg-white/5 px-2 py-1.5">
                    <AudioLines size={14} className="text-brand-purple" />
                    <audio controls src={base64ToDataUrl(m.data)} className="h-8 max-w-[260px]" />
                  </div>
                ) : (
                  <figure key={i} className="overflow-hidden rounded-lg">
                    <img
                      src={base64ToDataUrl(m.data, 'image/png')}
                      alt={m.name}
                      className="max-h-56 max-w-[260px] object-contain"
                    />
                    <figcaption className="mt-0.5 flex items-center gap-1 text-[0.7rem] text-white/40">
                      <ImageIcon size={10} />
                      {m.name}
                    </figcaption>
                  </figure>
                ),
              )}
            </div>
          )}
        </div>
      </div>
    )
  }

  const steps = activeSteps ?? message.steps ?? []

  return (
    <div className="flex justify-start animate-fade-up">
      <div className="max-w-[88%] w-full">
        {(steps.length > 0 || message.thinking) && (
          <ThinkingPanel
            steps={steps}
            thinking={message.thinking ?? ''}
            active={!!streaming}
          />
        )}
        {message.content ? (
          <Markdown streaming={streaming}>{message.content}</Markdown>
        ) : streaming ? (
          <div className="flex items-center gap-2 text-sm text-white/50">
            <span className="search-spark" />
            <span>Thinking…</span>
          </div>
        ) : (
          <div className="text-sm italic text-white/40">(No response received.)</div>
        )}

        {message.sources && message.sources.length > 0 && (
          <div className="mt-3">
            <button
              type="button"
              onClick={() => setSourcesOpen((v) => !v)}
              className="flex items-center gap-1.5 text-xs font-medium text-white/55 hover:text-white/85 transition-colors"
            >
              <Globe size={13} className="text-brand-blue" />
              Web sources ({message.sources.length})
            </button>
            {sourcesOpen && (
              <div className="mt-2 grid gap-2 sm:grid-cols-2">
                {message.sources.map((s, i) => (
                  <a
                    key={`${s.url}-${i}`}
                    href={s.url}
                    target="_blank"
                    rel="noreferrer noopener"
                    className="group rounded-lg border border-white/10 bg-white/[0.03] px-3 py-2 hover:border-brand-blue/40 hover:bg-white/[0.06] transition-colors"
                  >
                    <div className="line-clamp-1 text-sm font-medium text-brand-blue/90 group-hover:text-brand-blue">
                      {s.title || s.url}
                    </div>
                    <div className="mt-0.5 line-clamp-2 text-[0.75rem] text-white/45">
                      {s.snippet}
                    </div>
                  </a>
                ))}
              </div>
            )}
          </div>
        )}

        <div className="mt-2 flex items-center gap-3">
          {message.stats && (
            <span className="text-[0.7rem] text-white/35">
              {formatStats(message.stats, contextWindow)}
            </span>
          )}
          {message.content && onSpeak && !streaming && (
            <button
              type="button"
              onClick={() => onSpeak(message.content)}
              className={cn(
                'flex items-center gap-1 text-[0.72rem] text-white/45 hover:text-white/80 transition-colors',
              )}
              title="Speak this reply"
            >
              <Volume2 size={12} />
              Speak
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
