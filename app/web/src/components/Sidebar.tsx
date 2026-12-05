import { useEffect, useRef, useState } from 'react'
import {
  Settings as SettingsIcon,
  Plus,
  Power,
  Loader2,
  ChevronDown,
  Check,
  Play,
  X,
} from 'lucide-react'
import {
  CTX_OPTIONS,
  KOKORO_VOICES,
  SEARCH_PROVIDER_LABELS,
  VERTEX_VOICES,
  isCloudModel,
} from '../lib/settings'
import type { Settings } from '../lib/settings'
import type { SearchProvider } from '../lib/types'
import { cn } from '../lib/utils'

interface SidebarProps {
  settings: Settings
  update: <K extends keyof Settings>(key: K, value: Settings[K]) => void
  models: string[]
  modelsLoading: boolean
  modelsError: string | null
  thinkLevels: string[]
  thinkingSupported: boolean
  capabilities: string[]
  lastCtxUsed: number
  onNewChat: () => void
  onUnloadAll: () => Promise<void>
  onTestVoice?: (voice: string) => void
  testingVoice?: string | null
  open: boolean
  onClose: () => void
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="space-y-3">
      <div className="text-[0.8rem] font-semibold uppercase tracking-wider text-faint">{title}</div>
      {children}
    </div>
  )
}

function Toggle({
  label,
  checked,
  onChange,
  help,
  disabled,
}: {
  label: string
  checked: boolean
  onChange: (v: boolean) => void
  help?: string
  disabled?: boolean
}) {
  return (
    <label
      className={cn(
        'flex items-center justify-between gap-3 cursor-pointer select-none',
        disabled && 'opacity-40 cursor-not-allowed',
      )}
      title={help}
    >
      <span className="text-sm text-soft">{label}</span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        onClick={() => !disabled && onChange(!checked)}
        className={cn(
          'relative inline-flex h-[22px] w-[38px] shrink-0 items-center rounded-full p-0 transition-colors',
          checked ? 'bg-brand-blue' : 'bg-knoboff',
          disabled && 'cursor-not-allowed',
        )}
      >
        <span
          className={cn(
            'block h-[16px] w-[16px] rounded-full bg-white shadow-sm transition-transform duration-200',
            checked ? 'translate-x-[19px]' : 'translate-x-[3px]',
          )}
        />
      </button>
    </label>
  )
}

function Select({
  label,
  value,
  options,
  onChange,
  disabled,
  onTest,
  testingValue,
}: {
  label?: string
  value: string
  options: { value: string; label: string }[]
  onChange: (v: string) => void
  disabled?: boolean
  onTest?: (v: string) => void
  testingValue?: string | null
}) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const onDocClick = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onDocClick)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDocClick)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const selected = options.find((o) => o.value === value)

  return (
    <div className="space-y-1">
      {label && <div className="text-sm text-soft">{label}</div>}
      <div className="relative" ref={ref}>
        <button
          type="button"
          disabled={disabled}
          onClick={() => !disabled && setOpen((v) => !v)}
          className={cn(
            'flex w-full items-center justify-between gap-2 rounded-lg border border-linestrong bg-surface2 px-3 py-2 text-left text-sm text-soft outline-none transition-colors',
            open && 'border-brand-blue/60 ring-1 ring-brand-blue/30',
            disabled ? 'opacity-40 cursor-not-allowed' : 'hover:bg-surface2',
          )}
        >
          <span className="truncate">{selected?.label ?? value}</span>
          <ChevronDown
            size={15}
            className={cn('shrink-0 text-muted transition-transform', open && 'rotate-180')}
          />
        </button>
        {open && (
          <div className="absolute z-50 mt-1 max-h-64 w-full overflow-y-auto rounded-lg border border-linestrong bg-surface p-1 shadow-xl shadow-black/50 animate-fade-up">
            {options.map((o) => {
              const isTesting = testingValue === o.value
              return (
                <div
                  key={o.value}
                  className={cn(
                    'group flex w-full items-center gap-1 rounded-md pl-2.5 pr-1 text-left text-sm transition-colors',
                    o.value === value
                      ? 'bg-brand-blue/20 text-app'
                      : 'text-soft hover:bg-surfacehover',
                  )}
                >
                  <button
                    type="button"
                    onClick={() => {
                      onChange(o.value)
                      setOpen(false)
                    }}
                    className="flex flex-1 items-center justify-between gap-2 py-1.5 text-left"
                  >
                    <span className="truncate">{o.label}</span>
                    {o.value === value && <Check size={14} className="shrink-0 text-brand-blue" />}
                  </button>
                  {onTest && (
                    <button
                      type="button"
                      title={`Test ${o.label}`}
                      onClick={(e) => {
                        e.stopPropagation()
                        onTest(o.value)
                      }}
                      className="shrink-0 rounded-md p-1 text-muted hover:bg-surfacehover hover:text-brand-blue transition-colors"
                    >
                      {isTesting ? (
                        <Loader2 size={14} className="animate-spin text-brand-blue" />
                      ) : (
                        <Play size={13} />
                      )}
                    </button>
                  )}
                </div>
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}

export function Sidebar({
  settings,
  update,
  models,
  modelsLoading,
  modelsError,
  thinkLevels,
  thinkingSupported,
  capabilities,
  lastCtxUsed,
  onNewChat,
  onUnloadAll,
  onTestVoice,
  testingVoice,
  open,
  onClose,
}: SidebarProps) {
  const [tab, setTab] = useState<'general' | 'advanced'>('general')
  const [unloadBusy, setUnloadBusy] = useState(false)
  const [unloadMsg, setUnloadMsg] = useState<string | null>(null)

  useEffect(() => {
    if (!thinkingSupported && settings.thinkingEnabled) update('thinkingEnabled', false)
  }, [thinkingSupported]) // eslint-disable-line react-hooks/exhaustive-deps

  const providerOptions: { value: SearchProvider; label: string }[] = [
    { value: 'ddg', label: SEARCH_PROVIDER_LABELS.ddg },
  ]
  if (settings.enableTavily) providerOptions.push({ value: 'tavily', label: SEARCH_PROVIDER_LABELS.tavily })
  if (settings.enableVertex) providerOptions.push({ value: 'vertex', label: SEARCH_PROVIDER_LABELS.vertex })

  const voices: Record<string, string> = { ...KOKORO_VOICES }
  if (settings.enableVertex) Object.assign(voices, VERTEX_VOICES)

  const ctxPct = settings.contextWindow ? (lastCtxUsed / settings.contextWindow) * 100 : 0

  const handleUnloadAll = async () => {
    setUnloadBusy(true)
    setUnloadMsg(null)
    try {
      await onUnloadAll()
      setUnloadMsg('All models offloaded.')
    } catch (e) {
      setUnloadMsg(e instanceof Error ? e.message : 'Failed to offload models.')
    } finally {
      setUnloadBusy(false)
      setTimeout(() => setUnloadMsg(null), 4000)
    }
  }

  return (
    <>
      {open && <div className="fixed inset-0 z-30 bg-black/30 backdrop-blur-[1px]" onClick={onClose} />}

      <aside
        className={cn(
          'fixed bottom-3 right-3 top-3 z-40 flex w-[330px] max-w-[88vw] flex-col overflow-y-auto rounded-3xl',
          'border border-line bg-surface/95 shadow-2xl shadow-black/25 backdrop-blur-xl transition-transform',
          open ? 'translate-x-0' : 'translate-x-[calc(100%+1rem)]',
        )}
      >
        <div className="flex items-center justify-between rounded-t-3xl border-b border-line bg-gradient-to-r from-brand-purple/10 to-transparent px-4 pt-4 pb-3">
          <div className="flex items-center gap-2">
            <SettingsIcon size={16} className="text-brand-purple" />
            <span className="text-sm font-semibold text-app">Settings</span>
          </div>
          <div className="flex items-center gap-1">
            <button
              onClick={onNewChat}
              className="flex items-center gap-1 rounded-lg bg-brand-blue/15 border border-brand-blue/25 px-2.5 py-1 text-xs font-medium text-brand-blue hover:bg-brand-blue/25 transition-colors"
            >
              <Plus size={13} />
              New
            </button>
            <button
              onClick={onClose}
              className="rounded-lg p-1.5 text-muted hover:bg-surfacehover hover:text-app"
              title="Close settings"
            >
              <X size={16} />
            </button>
          </div>
        </div>

        <div className="flex gap-1 px-3 pb-3">
          {(['general', 'advanced'] as const).map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className={cn(
                'flex-1 rounded-lg py-1.5 text-xs font-medium capitalize transition-colors',
                tab === t
                  ? 'bg-brand-blue/15 text-brand-blue font-semibold ring-1 ring-brand-blue/30'
                  : 'text-muted hover:text-soft hover:bg-surfacehover',
              )}
            >
              {t}
            </button>
          ))}
        </div>

        <div className="space-y-5 px-4 pb-8">
          {tab === 'general' ? (
            <>
              <Section title="Model">
                {modelsLoading ? (
                  <div className="flex items-center gap-2 text-sm text-muted">
                    <Loader2 size={14} className="animate-spin" /> Loading models…
                  </div>
                ) : modelsError ? (
                  <div className="rounded-lg bg-red-500/10 border border-red-500/25 px-3 py-2 text-xs text-red-300">
                    {modelsError}
                  </div>
                ) : models.length === 0 ? (
                  <div className="rounded-lg bg-amber-500/10 border border-amber-500/25 px-3 py-2 text-xs text-amber-300">
                    No models found. Pull one with <code>ollama pull &lt;model&gt;</code>.
                  </div>
                ) : (
                  <Select
                    value={settings.model}
                    options={models.map((m) => ({ value: m, label: m }))}
                    onChange={(v) => update('model', v)}
                  />
                )}
                {isCloudModel(settings.model) && (
                  <div className="text-[0.82rem] text-faint">Cloud model · no local capabilities</div>
                )}

                <Toggle
                  label="Thinking"
                  checked={settings.thinkingEnabled}
                  onChange={(v) => update('thinkingEnabled', v)}
                  disabled={!thinkingSupported}
                  help="Let the model show its reasoning (thinking) step by step."
                />
                {!thinkingSupported && (
                  <div className="text-[0.82rem] text-faint">Thinking is not supported by this model.</div>
                )}
                {settings.thinkingEnabled && thinkLevels.length > 0 && (
                  <Select
                    label="Thinking level"
                    value={settings.thinkLevel}
                    options={thinkLevels.map((v) => ({ value: v, label: v }))}
                    onChange={(v) => update('thinkLevel', v)}
                  />
                )}

                <Select
                  label="Context window"
                  value={String(settings.contextWindow)}
                  options={CTX_OPTIONS.map((t) => ({ value: String(t), label: `${t / 1024}K tokens` }))}
                  onChange={(v) => update('contextWindow', Number(v) as Settings['contextWindow'])}
                />
                <div className="text-[0.84rem] text-muted">
                  Used: <span className="text-soft">{lastCtxUsed.toLocaleString()} / {settings.contextWindow.toLocaleString()}</span>{' '}
                  tokens ({ctxPct.toFixed(1)}%)
                </div>
              </Section>

              <div className="h-px bg-surfacehover" />

              <Section title="Search">
                <Toggle
                  label="Web search"
                  checked={settings.webSearch}
                  onChange={(v) => update('webSearch', v)}
                  help="Search the web for this question and provide results to the model."
                />
                <Toggle
                  label="Deep research"
                  checked={settings.deepResearch}
                  onChange={(v) => update('deepResearch', v)}
                  help="Multi-step research: searches, opens webpages, and searches inside pages."
                />
                <Toggle
                  label="Auto-speak replies"
                  checked={settings.ttsEnabled}
                  onChange={(v) => update('ttsEnabled', v)}
                  help="Automatically read new assistant replies aloud using the selected voice."
                />
                {providerOptions.length > 1 && (
                  <Select
                    label="Search provider"
                    value={settings.searchProvider}
                    options={providerOptions}
                    disabled={!settings.webSearch}
                    onChange={(v) => update('searchProvider', v as SearchProvider)}
                  />
                )}
              </Section>
            </>
          ) : (
            <>
              <Section title="Voice">
                <Select
                  label="Voice"
                  value={voices[settings.ttsVoice] ? settings.ttsVoice : 'af_bella'}
                  options={Object.entries(voices).map(([value, label]) => ({ value, label }))}
                  onChange={(v) => update('ttsVoice', v)}
                  onTest={onTestVoice}
                  testingValue={testingVoice ?? null}
                />
                {onTestVoice && (
                  <div className="text-[0.84rem] text-faint">
                    Open the menu and press ▶ next to any voice to hear a sample.
                  </div>
                )}
                {capabilities.length > 0 && (
                  <div className="text-[0.84rem] text-faint">
                    Attachments: {capabilities.includes('vision') ? 'images' : ''}
                    {capabilities.includes('vision') && capabilities.includes('audio') ? ', ' : ''}
                    {capabilities.includes('audio') ? 'audio' : ''}
                    {!capabilities.includes('vision') && !capabilities.includes('audio') ? 'none' : ''}
                  </div>
                )}
              </Section>

              <div className="h-px bg-surfacehover" />

              <Section title="Display">
                <Toggle
                  label="Show all models"
                  checked={settings.showAllModels}
                  onChange={(v) => update('showAllModels', v)}
                  help="By default only base models are listed. Toggle on to see all custom context tags."
                />
                <Select
                  label="Chat width"
                  value={settings.chatLayout}
                  options={[
                    { value: 'wide', label: 'Wide' },
                    { value: 'compact', label: 'Small / Centered (Gemini)' },
                  ]}
                  onChange={(v) => update('chatLayout', v as Settings['chatLayout'])}
                />
              </Section>

              <div className="space-y-1.5">
                <div className="text-sm text-soft">Temperature</div>
                <input
                  type="range"
                  min={0}
                  max={2}
                  step={0.1}
                  value={settings.temperature}
                  onChange={(e) => update('temperature', Number(e.target.value))}
                  className="w-full accent-brand-blue"
                />
                <div className="text-right text-[0.84rem] text-muted">{settings.temperature.toFixed(1)}</div>
              </div>

              <div className="space-y-1.5">
                <div className="text-sm text-soft">System prompt</div>
                <textarea
                  value={settings.systemPrompt}
                  onChange={(e) => update('systemPrompt', e.target.value)}
                  rows={4}
                  className="w-full resize-y rounded-lg border border-linestrong bg-surface2 px-3 py-2 text-sm text-soft outline-none focus:border-brand-blue/60 focus:ring-1 focus:ring-brand-blue/30"
                />
              </div>

              <div className="h-px bg-surfacehover" />

              <Section title="Cloud providers">
                <p className="text-[0.82rem] text-faint">
                  Optional cloud providers (disabled by default for 100% local operation).
                </p>
                <Toggle
                  label="Enable Tavily search"
                  checked={settings.enableTavily}
                  onChange={(v) => update('enableTavily', v)}
                  help="Allow selecting Tavily web search (uses TAVILY_API_KEY, falls back to DuckDuckGo)."
                />
                {settings.enableTavily && (
                  <div className="space-y-1">
                    <div className="text-sm text-soft">Tavily API key</div>
                    <input
                      type="password"
                      value={settings.tavilyApiKey}
                      onChange={(e) => update('tavilyApiKey', e.target.value)}
                      placeholder="tvly-…"
                      className="w-full rounded-lg border border-linestrong bg-surface2 px-3 py-2 text-sm text-soft outline-none focus:border-brand-blue/60 focus:ring-1 focus:ring-brand-blue/30"
                    />
                    <div className="text-[0.8rem] text-faint">
                      Optional. Used for this session; blank falls back to backend TAVILY_API_KEY, then DuckDuckGo.
                    </div>
                  </div>
                )}
                <Toggle
                  label="Enable Google Vertex AI"
                  checked={settings.enableVertex}
                  onChange={(v) => update('enableVertex', v)}
                  help="Allow selecting Vertex AI Google Search grounding and Gemini TTS voices."
                />
                <Toggle
                  label="Enable Cloud Models"
                  checked={settings.enableCloudModels}
                  onChange={(v) => update('enableCloudModels', v)}
                  help="Add Vertex MaaS (DeepSeek, Llama, Qwen) and Google AI Studio (Gemini Flash-Lite) models."
                />
              </Section>

              <div className="h-px bg-surfacehover" />

              <button
                type="button"
                onClick={handleUnloadAll}
                disabled={unloadBusy}
                className="flex w-full items-center justify-center gap-2 rounded-lg border border-linestrong bg-surface2 px-3 py-2 text-sm text-soft hover:bg-surfacehover transition-colors disabled:opacity-50"
              >
                {unloadBusy ? <Loader2 size={14} className="animate-spin" /> : <Power size={14} />}
                Offload all Ollama models
              </button>
              {unloadMsg && <div className="text-[0.84rem] text-muted">{unloadMsg}</div>}
            </>
          )}
        </div>
      </aside>
    </>
  )
}
