import { useEffect, useState } from 'react'
import { Settings as SettingsIcon, Plus, Power, Loader2, ChevronDown } from 'lucide-react'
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
  open: boolean
  onClose: () => void
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="space-y-3">
      <div className="text-[0.68rem] font-semibold uppercase tracking-wider text-white/35">{title}</div>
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
      <span className="text-sm text-white/80">{label}</span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        onClick={() => !disabled && onChange(!checked)}
        className={cn(
          'relative h-5 w-9 shrink-0 rounded-full transition-colors',
          checked ? 'bg-brand-blue' : 'bg-white/15',
          disabled && 'cursor-not-allowed',
        )}
      >
        <span
          className={cn(
            'absolute top-0.5 h-4 w-4 rounded-full bg-white transition-transform',
            checked ? 'translate-x-[1.15rem]' : 'translate-x-0.5',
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
}: {
  label?: string
  value: string
  options: { value: string; label: string }[]
  onChange: (v: string) => void
  disabled?: boolean
}) {
  return (
    <div className="space-y-1">
      {label && <div className="text-sm text-white/80">{label}</div>}
      <div className="relative">
        <select
          value={value}
          disabled={disabled}
          onChange={(e) => onChange(e.target.value)}
          className={cn(
            'w-full appearance-none rounded-lg border border-white/12 bg-white/[0.04] px-3 py-2 pr-8 text-sm text-white/90 outline-none transition-colors',
            'focus:border-brand-blue/60 focus:ring-1 focus:ring-brand-blue/30',
            disabled && 'opacity-40 cursor-not-allowed',
          )}
        >
          {options.map((o) => (
            <option key={o.value} value={o.value} className="bg-[#12151c] text-white">
              {o.label}
            </option>
          ))}
        </select>
        <ChevronDown
          size={15}
          className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-white/40"
        />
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
      {open && <div className="fixed inset-0 z-30 bg-black/50 md:hidden" onClick={onClose} />}
      <aside
        className={cn(
          'fixed md:sticky top-0 z-40 h-screen w-[300px] shrink-0 overflow-y-auto',
          'border-r border-white/8 bg-[#0d1017]/95 backdrop-blur-xl transition-transform',
          open ? 'translate-x-0' : '-translate-x-full md:translate-x-0',
        )}
      >
        <div className="flex items-center justify-between px-4 pt-4 pb-3">
          <div className="flex items-center gap-2">
            <SettingsIcon size={16} className="text-brand-purple" />
            <span className="text-sm font-semibold text-white/90">Settings</span>
          </div>
          <button
            onClick={onNewChat}
            className="flex items-center gap-1 rounded-lg bg-brand-blue/15 border border-brand-blue/25 px-2.5 py-1 text-xs font-medium text-brand-blue hover:bg-brand-blue/25 transition-colors"
          >
            <Plus size={13} />
            New
          </button>
        </div>

        <div className="flex gap-1 px-3 pb-3">
          {(['general', 'advanced'] as const).map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className={cn(
                'flex-1 rounded-lg py-1.5 text-xs font-medium capitalize transition-colors',
                tab === t ? 'bg-white/10 text-white' : 'text-white/45 hover:text-white/70',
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
                  <div className="flex items-center gap-2 text-sm text-white/50">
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
                  <div className="text-[0.7rem] text-white/35">Cloud model · no local capabilities</div>
                )}

                <Toggle
                  label="Thinking"
                  checked={settings.thinkingEnabled}
                  onChange={(v) => update('thinkingEnabled', v)}
                  disabled={!thinkingSupported}
                  help="Let the model show its reasoning (thinking) step by step."
                />
                {!thinkingSupported && (
                  <div className="text-[0.7rem] text-white/35">Thinking is not supported by this model.</div>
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
                <div className="text-[0.72rem] text-white/40">
                  Used: <span className="text-white/70">{lastCtxUsed.toLocaleString()} / {settings.contextWindow.toLocaleString()}</span>{' '}
                  tokens ({ctxPct.toFixed(1)}%)
                </div>
              </Section>

              <div className="h-px bg-white/8" />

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

              <div className="h-px bg-white/8" />

              <Section title="Voice">
                <Toggle
                  label="Auto-speak replies"
                  checked={settings.ttsEnabled}
                  onChange={(v) => update('ttsEnabled', v)}
                  help="Automatically read new assistant replies aloud using the selected voice."
                />
                <Select
                  label="Voice"
                  value={voices[settings.ttsVoice] ? settings.ttsVoice : 'af_heart'}
                  options={Object.entries(voices).map(([value, label]) => ({ value, label }))}
                  onChange={(v) => update('ttsVoice', v)}
                />
                {capabilities.length > 0 && (
                  <div className="text-[0.7rem] text-white/35">
                    Attachments: {capabilities.includes('vision') ? 'images' : ''}
                    {capabilities.includes('vision') && capabilities.includes('audio') ? ', ' : ''}
                    {capabilities.includes('audio') ? 'audio' : ''}
                    {!capabilities.includes('vision') && !capabilities.includes('audio') ? 'none' : ''}
                  </div>
                )}
              </Section>
            </>
          ) : (
            <>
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
                <div className="text-sm text-white/80">Temperature</div>
                <input
                  type="range"
                  min={0}
                  max={2}
                  step={0.1}
                  value={settings.temperature}
                  onChange={(e) => update('temperature', Number(e.target.value))}
                  className="w-full accent-brand-blue"
                />
                <div className="text-right text-[0.72rem] text-white/40">{settings.temperature.toFixed(1)}</div>
              </div>

              <div className="space-y-1.5">
                <div className="text-sm text-white/80">System prompt</div>
                <textarea
                  value={settings.systemPrompt}
                  onChange={(e) => update('systemPrompt', e.target.value)}
                  rows={4}
                  className="w-full resize-y rounded-lg border border-white/12 bg-white/[0.04] px-3 py-2 text-sm text-white/90 outline-none focus:border-brand-blue/60 focus:ring-1 focus:ring-brand-blue/30"
                />
              </div>

              <div className="h-px bg-white/8" />

              <Section title="Cloud providers">
                <p className="text-[0.7rem] text-white/35">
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
                    <div className="text-sm text-white/80">Tavily API key</div>
                    <input
                      type="password"
                      value={settings.tavilyApiKey}
                      onChange={(e) => update('tavilyApiKey', e.target.value)}
                      placeholder="tvly-…"
                      className="w-full rounded-lg border border-white/12 bg-white/[0.04] px-3 py-2 text-sm text-white/90 outline-none focus:border-brand-blue/60 focus:ring-1 focus:ring-brand-blue/30"
                    />
                    <div className="text-[0.68rem] text-white/35">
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

              <div className="h-px bg-white/8" />

              <button
                type="button"
                onClick={handleUnloadAll}
                disabled={unloadBusy}
                className="flex w-full items-center justify-center gap-2 rounded-lg border border-white/12 bg-white/[0.04] px-3 py-2 text-sm text-white/80 hover:bg-white/[0.08] transition-colors disabled:opacity-50"
              >
                {unloadBusy ? <Loader2 size={14} className="animate-spin" /> : <Power size={14} />}
                Offload all Ollama models
              </button>
              {unloadMsg && <div className="text-[0.72rem] text-white/45">{unloadMsg}</div>}
            </>
          )}
        </div>
      </aside>
    </>
  )
}
