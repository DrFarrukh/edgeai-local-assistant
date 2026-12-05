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
  KOKORO_VOICES,
  RECOMMENDED_SYSTEM_PROMPT,
  VERTEX_VOICES,
} from '../lib/settings'
import type { Settings } from '../lib/settings'
import type { SearchProvider } from '../lib/types'
import { cn } from '../lib/utils'
import { fetchRagDocuments, uploadRagDocument, deleteRagDocument, type RagDocument } from '../lib/api'

interface SidebarProps {
  settings: Settings
  update: <K extends keyof Settings>(key: K, value: Settings[K]) => void
  thinkingSupported: boolean
  capabilities: string[]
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
  thinkingSupported,
  capabilities,
  onNewChat,
  onUnloadAll,
  onTestVoice,
  testingVoice,
  open,
  onClose,
}: SidebarProps) {
  const [unloadBusy, setUnloadBusy] = useState(false)
  const [unloadMsg, setUnloadMsg] = useState<string | null>(null)

  useEffect(() => {
    if (!thinkingSupported && settings.thinkingEnabled) update('thinkingEnabled', false)
  }, [thinkingSupported]) // eslint-disable-line react-hooks/exhaustive-deps

  const voices: Record<string, string> = { ...KOKORO_VOICES }
  if (settings.enableVertex) Object.assign(voices, VERTEX_VOICES)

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
      {open && <div className="fixed inset-0 z-40 bg-black/40" onClick={onClose} />}

      {open && (
      <div className="fixed inset-0 z-50 flex items-center justify-center p-4 pointer-events-none">
      <div
        className="pointer-events-auto flex max-h-[85vh] w-[420px] max-w-[92vw] flex-col overflow-hidden rounded-3xl border border-line bg-surface shadow-2xl shadow-black/40 animate-fade-up"
        role="dialog"
        aria-modal="true"
      >
        <div className="flex items-center justify-between border-b border-line bg-gradient-to-r from-brand-purple/10 to-transparent px-4 pt-4 pb-3">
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

        <div className="space-y-5 overflow-y-auto px-4 pb-8 pt-4">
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

              <DocumentsSection />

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
                <div className="flex items-center justify-between">
                  <div className="text-sm text-soft">System prompt</div>
                  <button
                    type="button"
                    onClick={() => update('systemPrompt', RECOMMENDED_SYSTEM_PROMPT)}
                    className="rounded-md px-2 py-0.5 text-[0.75rem] font-medium text-brand-blue hover:bg-brand-blue/10 transition-colors"
                    title="Replace with the recommended prompt"
                  >
                    Reset to recommended
                  </button>
                </div>
                <textarea
                  value={settings.systemPrompt}
                  onChange={(e) => update('systemPrompt', e.target.value)}
                  rows={10}
                  className="w-full resize-y rounded-lg border border-linestrong bg-surface2 px-3 py-2 text-sm text-soft outline-none focus:border-brand-blue/60 focus:ring-1 focus:ring-brand-blue/30"
                />
              </div>

              <div className="h-px bg-surfacehover" />

              <Section title="Cloud providers">
                <p className="text-[0.82rem] text-faint">
                  Optional cloud providers (disabled by default for 100% local operation).
                </p>
                <Select
                  label="Search engine"
                  value={
                    settings.searchProvider === 'tavily' && !settings.enableTavily
                      ? 'ddg'
                      : settings.searchProvider === 'vertex' && !settings.enableVertex
                        ? 'ddg'
                        : settings.searchProvider
                  }
                  options={[
                    { value: 'ddg', label: 'DuckDuckGo (free, no key)' },
                    ...(settings.enableTavily ? [{ value: 'tavily', label: 'Tavily' }] : []),
                    ...(settings.enableVertex ? [{ value: 'vertex', label: 'Google Vertex AI' }] : []),
                  ]}
                  onChange={(v) => update('searchProvider', v as SearchProvider)}
                />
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
        </div>
      </div>
      </div>
      )}
    </>
  )
}

/** Upload PDFs/text and manage documents for grounded (RAG) answers. */
function DocumentsSection() {
  const [docs, setDocs] = useState<RagDocument[]>([])
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  const refresh = () => {
    fetchRagDocuments().then(setDocs).catch(() => {})
  }
  useEffect(() => {
    refresh()
  }, [])

  const onUpload = async (files: FileList | null) => {
    if (!files || !files.length) return
    setBusy(true)
    setMsg(null)
    try {
      for (const f of Array.from(files)) {
        await uploadRagDocument(f)
      }
      refresh()
    } catch (e) {
      setMsg(e instanceof Error ? e.message : 'Upload failed')
    } finally {
      setBusy(false)
    }
  }

  const onDelete = async (id: string) => {
    await deleteRagDocument(id).catch(() => {})
    refresh()
  }

  return (
    <Section title="Documents (RAG)">
      <p className="text-[0.82rem] text-faint">
        Upload PDFs or notes; answers are then grounded in them with [D1] citations.
      </p>
      <input
        ref={fileRef}
        type="file"
        accept=".pdf,.txt,.md,.csv,application/pdf,text/plain"
        multiple
        hidden
        onChange={(e) => {
          onUpload(e.target.files)
          e.target.value = ''
        }}
      />
      <button
        type="button"
        onClick={() => fileRef.current?.click()}
        disabled={busy}
        className="flex w-full items-center justify-center gap-2 rounded-lg border border-line bg-surface2 px-3 py-2 text-sm text-soft hover:bg-surfacehover transition-colors disabled:opacity-50"
      >
        {busy ? <Loader2 size={14} className="animate-spin" /> : <Plus size={14} />}
        {busy ? 'Uploading…' : 'Upload document'}
      </button>
      {msg && <div className="text-[0.8rem] text-red-400">{msg}</div>}
      {docs.length > 0 && (
        <div className="space-y-1">
          {docs.map((d) => (
            <div
              key={d.id}
              className="flex items-center justify-between gap-2 rounded-lg bg-surface2 px-2.5 py-1.5 text-[0.82rem] text-soft"
            >
              <span className="truncate" title={d.name}>
                {d.name}
                <span className="text-faint"> · {d.chunks ?? '?'} chunks</span>
              </span>
              <button
                onClick={() => onDelete(d.id)}
                className="shrink-0 rounded p-1 text-muted hover:bg-surfacehover hover:text-red-400"
                title="Remove"
              >
                <X size={13} />
              </button>
            </div>
          ))}
        </div>
      )}
    </Section>
  )
}
