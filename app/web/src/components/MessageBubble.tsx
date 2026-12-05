import { useState } from 'react'
import { Globe, Volume2, Loader2, ImageIcon, AudioLines } from 'lucide-react'
import { Markdown } from './Markdown'
import { ThinkingPanel } from './ThinkingPanel'
import { base64ToDataUrl, formatStats } from '../lib/utils'
import type { GenerationStats, ImageResult, Source } from '../lib/types'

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
  images?: ImageResult[]
  stats?: GenerationStats
  // TTS audio (blob URL) generated on demand
  audioUrl?: string
  speaking?: boolean
  audioError?: boolean
}

interface MessageBubbleProps {
  message: UIMessage
  contextWindow: number
  streaming?: boolean
  activeSteps?: string[]
  onSpeak?: (messageId: string, text: string) => void
}

function WebImageGallery({ images }: { images: ImageResult[] }) {
  const [failed, setFailed] = useState<Set<string>>(new Set())
  const visible = images.filter((img) => !failed.has(img.url)).slice(0, 6)
  if (visible.length === 0) return null
  return (
    <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
      {visible.map((img, i) => (
        <a
          key={`${img.url}-${i}`}
          href={img.source || img.url}
          target="_blank"
          rel="noreferrer noopener"
          className="group relative overflow-hidden rounded-xl border border-line bg-surface2"
          title={img.alt || img.url}
        >
          <img
            src={img.url}
            alt={img.alt || ''}
            loading="lazy"
            referrerPolicy="no-referrer"
            className="h-32 w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
            onError={() => setFailed((prev) => new Set(prev).add(img.url))}
          />
          {img.alt && (
            <div className="absolute inset-x-0 bottom-0 line-clamp-2 bg-gradient-to-t from-black/70 to-transparent px-2 py-1 text-[0.8rem] text-white/90">
              {img.alt}
            </div>
          )}
        </a>
      ))}
    </div>
  )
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
        <div className="max-w-[80%] rounded-3xl rounded-tr-lg bg-surfacehover px-4 py-2.5">
          {message.content ? (
            <div className="whitespace-pre-wrap break-words text-[1rem] leading-relaxed text-app">
              {message.content}
            </div>
          ) : (
            <div className="text-sm italic text-muted">(attachment only)</div>
          )}
          {message.media && message.media.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-2">
              {message.media.map((m, i) =>
                m.kind === 'audio' ? (
                  <div key={i} className="flex items-center gap-2 rounded-lg bg-surface2 px-2 py-1.5">
                    <AudioLines size={14} className="text-brand-purple" />
                    <audio controls src={base64ToDataUrl(m.data)} className="h-8 max-w-[240px]" />
                  </div>
                ) : (
                  <figure key={i} className="overflow-hidden rounded-xl">
                    <img
                      src={base64ToDataUrl(m.data, 'image/png')}
                      alt={m.name}
                      className="max-h-56 max-w-[260px] object-contain"
                    />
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
    <div className="animate-fade-up">
      {(steps.length > 0 || message.thinking) && (
        <ThinkingPanel steps={steps} thinking={message.thinking ?? ''} active={!!streaming} />
      )}

      {message.content ? (
        <Markdown streaming={streaming}>{message.content}</Markdown>
      ) : streaming ? (
        <div className="flex items-center gap-2 py-1 text-sm text-muted">
          <span className="search-spark" />
          <span>Thinking…</span>
        </div>
      ) : (
        <div className="text-sm italic text-muted">(No response received.)</div>
      )}

      {message.images && message.images.length > 0 && <WebImageGallery images={message.images} />}

      {/* Streamlit-style audio player bar, shown once speech is generated */}
      {message.audioUrl && (
        <div className="mt-3 flex items-center gap-2 rounded-xl border border-line bg-surface2 px-2.5 py-2">
          <AudioLines size={16} className="shrink-0 text-brand-purple" />
          <audio controls src={message.audioUrl} className="h-9 w-full max-w-md" />
        </div>
      )}

      {/* Action row (Gemini-style): speak, sources */}
      {!streaming && (message.content || message.sources?.length) && (
        <div className="mt-2 flex flex-wrap items-center gap-3">
          {message.content && onSpeak && !message.audioUrl && (
            <button
              type="button"
              onClick={() => onSpeak(message.id, message.content)}
              disabled={message.speaking}
              className="flex items-center gap-1.5 rounded-full px-2 py-1 text-[0.86rem] font-medium text-muted hover:bg-surfacehover hover:text-soft transition-colors disabled:opacity-60"
              title="Listen to this reply"
            >
              {message.speaking ? (
                <Loader2 size={13} className="animate-spin" />
              ) : (
                <Volume2 size={13} />
              )}
              Listen
            </button>
          )}
          {message.audioError && (
            <span className="text-[0.86rem] text-red-400/80">Voice unavailable for this reply</span>
          )}
          {message.sources && message.sources.length > 0 && (
            <button
              type="button"
              onClick={() => setSourcesOpen((v) => !v)}
              className="flex items-center gap-1.5 rounded-full px-2 py-1 text-[0.86rem] font-medium text-muted hover:bg-surfacehover hover:text-soft transition-colors"
            >
              <Globe size={13} className="text-brand-blue" />
              Sources ({message.sources.length})
            </button>
          )}
          {message.stats && (
            <span className="text-[0.82rem] text-faint">{formatStats(message.stats, contextWindow)}</span>
          )}
        </div>
      )}

      {sourcesOpen && message.sources && message.sources.length > 0 && (
        <div className="mt-2 grid gap-2 sm:grid-cols-2">
          {message.sources.map((s, i) => (
            <a
              key={`${s.url}-${i}`}
              href={s.url}
              target="_blank"
              rel="noreferrer noopener"
              className="group flex items-start gap-2 rounded-lg border border-line bg-surface2 px-3 py-2 hover:border-brand-blue/40 transition-colors"
            >
              <ImageIcon size={12} className="mt-1 shrink-0 text-muted" />
              <div className="min-w-0">
                <div className="line-clamp-1 text-sm font-medium text-brand-blue/90 group-hover:text-brand-blue">
                  {s.title || s.url}
                </div>
                <div className="mt-0.5 line-clamp-2 text-[0.86rem] text-muted">{s.snippet}</div>
              </div>
            </a>
          ))}
        </div>
      )}
    </div>
  )
}
