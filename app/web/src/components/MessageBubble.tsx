import { Volume2, Loader2, AudioLines, Globe } from 'lucide-react'
import { Markdown } from './Markdown'
import { ThinkingPanel } from './ThinkingPanel'
import { WeatherCard } from './WeatherCard'
import { PlotCard, type PlotFigure } from './PlotCard'
import { base64ToDataUrl, formatStats } from '../lib/utils'
import type { GenerationStats, ImageResult, Source, WeatherData, MathResult } from '../lib/types'

export interface UIMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  // User-only media (for replay)
  media?: { kind: 'image' | 'audio'; name: string; data: string }[]
  // Assistant-only
  thinking?: string
  thinkingSeconds?: number
  steps?: string[]
  sources?: Source[]
  images?: ImageResult[]
  weather?: WeatherData
  plot?: PlotFigure
  math?: MathResult
  plotCheck?: string
  plan?: string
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
  voices?: { value: string; label: string }[]
  currentVoice?: string
  onRespeak?: (messageId: string, text: string, voice: string) => void
  onShowSources?: () => void
}

export function MessageBubble({
  message,
  contextWindow,
  streaming,
  activeSteps,
  onSpeak,
  voices,
  currentVoice,
  onRespeak,
  onShowSources,
}: MessageBubbleProps) {
  const isUser = message.role === 'user'

  if (isUser) {
    return (
      <div className="flex justify-end animate-fade-up">
        <div className="max-w-[80%] rounded-[1.4rem] rounded-tr-md bg-surfacehover px-5 py-3">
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
      {message.plan && (
        <div className="mb-2 rounded-xl border border-line bg-surface2/60 px-3 py-2 text-[0.86rem] text-soft">
          <span className="mr-1 font-semibold text-app">Plan:</span>
          {message.plan}
        </div>
      )}
      {(message.thinking || (streaming && steps.length > 0)) && (
        <ThinkingPanel
          steps={steps}
          thinking={message.thinking ?? ''}
          active={!!streaming}
          seconds={message.thinkingSeconds}
        />
      )}

      {message.weather && <WeatherCard data={message.weather} />}
      {message.plot && <PlotCard figure={message.plot} />}
      {message.plot && message.plotCheck && (
        <div
          className={
            'mt-1 mb-2 text-[0.78rem] ' +
            (/^issue/i.test(message.plotCheck.trim()) ? 'text-amber-500/90' : 'text-muted')
          }
        >
          <span className="text-faint">Figure review: </span>
          {message.plotCheck}
        </div>
      )}
      {message.math && message.math.latex.length > 0 && (
        <div className="my-3 rounded-2xl border border-line bg-surface2 px-4 py-3">
          <div className="mb-1 text-[0.75rem] font-semibold uppercase tracking-wide text-faint">Result</div>
          <Markdown>{message.math.latex.map((l) => `$$${l}$$`).join('\n\n')}</Markdown>
        </div>
      )}

      {message.content ? (
        <Markdown streaming={streaming} images={message.images}>
          {message.content}
        </Markdown>
      ) : streaming ? (
        message.thinking || steps.length > 0 ? null : (
          <div className="flex items-center gap-2 py-1 text-sm text-muted">
            <span className="search-spark" />
            <span>Thinking…</span>
          </div>
        )
      ) : (
        <div className="text-sm italic text-muted">(No response received.)</div>
      )}

      {/* Audio overview player with a quick voice switcher */}
      {message.audioUrl && (
        <div className="mt-3 flex flex-wrap items-center gap-2 rounded-xl border border-line bg-surface2 px-2.5 py-2">
          <AudioLines size={16} className="shrink-0 text-brand-purple" />
          <audio controls src={message.audioUrl} className="h-9 w-full max-w-md" />
          {voices && voices.length > 1 && onRespeak && (
            <select
              value={currentVoice}
              onChange={(e) => onRespeak(message.id, message.content, e.target.value)}
              disabled={message.speaking}
              className="ml-auto rounded-lg border border-line bg-surface px-2 py-1 text-[0.82rem] text-soft outline-none disabled:opacity-60"
              title="Switch voice and regenerate"
            >
              {voices.map((v) => (
                <option key={v.value} value={v.value} className="bg-surface text-app">
                  {v.label}
                </option>
              ))}
            </select>
          )}
        </div>
      )}

      {/* Action row (Gemini-style): listen, stats (sources live in the right panel) */}
      {!streaming && message.content && (
        <div className="mt-2 flex flex-wrap items-center gap-3">
          {onSpeak && !message.audioUrl && (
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
          {onShowSources && message.sources && message.sources.length > 0 && (
            <button
              type="button"
              onClick={onShowSources}
              className="flex items-center gap-1.5 rounded-full px-2 py-1 text-[0.86rem] font-medium text-muted hover:bg-surfacehover hover:text-soft transition-colors"
              title="Show sources for this reply"
            >
              <Globe size={13} />
              Sources
              <span className="rounded-full bg-surface2 px-1.5 text-[0.72rem] text-faint">
                {message.sources.length}
              </span>
            </button>
          )}
          {message.audioError && (
            <span className="text-[0.86rem] text-red-400/80">Voice unavailable for this reply</span>
          )}
          {message.stats && (
            <span className="text-[0.82rem] text-faint">{formatStats(message.stats, contextWindow)}</span>
          )}
        </div>
      )}
    </div>
  )
}
