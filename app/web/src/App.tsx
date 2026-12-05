import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Menu, Sparkles, WifiOff, Sun, Moon, Pause, Play, Square } from 'lucide-react'
import { Sidebar } from './components/Sidebar'
import { Composer, type PendingAttachment } from './components/Composer'
import { MessageBubble, type UIMessage } from './components/MessageBubble'
import {
  API_BASE,
  createSpeechStream,
  fetchCapabilities,
  fetchCloudModels,
  fetchModels,
  fetchThinkingOptions,
  streamChat,
  transcribeAudio,
  unloadAllModels,
} from './lib/api'
import {
  DEFAULT_SETTINGS,
  isCloudModel,
  pickDefaultModel,
  visibleModels,
  type Settings,
} from './lib/settings'
import type {
  ChatMessage,
  ChatRequest,
  GenerationStats,
  ImageResult,
  SearchProvider,
  Source,
} from './lib/types'
import {
  fileToBase64,
  popCompleteSentences,
  stripMarkdownForSpeech,
  uid,
  voiceToProvider,
} from './lib/utils'
import { TtsPlayer } from './lib/ttsPlayer'

function SettingsStore() {
  const [settings, setSettings] = useState<Settings>(() => {
    try {
      const raw = localStorage.getItem('local-llm-settings')
      if (raw) return { ...DEFAULT_SETTINGS, ...JSON.parse(raw) }
    } catch {
      /* ignore */
    }
    return DEFAULT_SETTINGS
  })
  const update = useCallback(<K extends keyof Settings>(key: K, value: Settings[K]) => {
    setSettings((prev) => {
      const next = { ...prev, [key]: value }
      try {
        localStorage.setItem('local-llm-settings', JSON.stringify(next))
      } catch {
        /* ignore */
      }
      return next
    })
  }, [])
  return { settings, update }
}

export default function App() {
  const { settings, update } = SettingsStore()

  // ---- Theme (light/dark) ----
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    const saved = localStorage.getItem('local-llm-theme')
    if (saved === 'light' || saved === 'dark') return saved
    return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'
  })
  useEffect(() => {
    const root = document.documentElement
    root.classList.toggle('light', theme === 'light')
    localStorage.setItem('local-llm-theme', theme)
  }, [theme])
  const toggleTheme = useCallback(() => setTheme((t) => (t === 'dark' ? 'light' : 'dark')), [])

  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [allModels, setAllModels] = useState<string[]>([])
  const [modelsLoading, setModelsLoading] = useState(true)
  const [modelsError, setModelsError] = useState<string | null>(null)
  const [capabilities, setCapabilities] = useState<string[]>([])
  const [thinkLevels, setThinkLevels] = useState<string[]>([])
  const [thinkingSupported, setThinkingSupported] = useState(true)
  const [backendDown, setBackendDown] = useState(false)

  const [messages, setMessages] = useState<UIMessage[]>([])
  const [streaming, setStreaming] = useState(false)
  const [liveSteps, setLiveSteps] = useState<string[]>([])
  const [liveThinking, setLiveThinking] = useState('')
  const [liveContent, setLiveContent] = useState('')
  const [lastCtxUsed, setLastCtxUsed] = useState(0)

  const abortRef = useRef<AbortController | null>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const ttsStream = useRef<ReturnType<typeof createSpeechStream> | null>(null)

  // ---- Load models ----
  const loadModels = useCallback(async () => {
    setModelsLoading(true)
    setModelsError(null)
    try {
      const res = await fetchModels()
      let list = res.models ?? []
      if (settings.enableCloudModels) {
        try {
          const cloud = await fetchCloudModels()
          list = [...list, ...(cloud.vertex ?? []), ...(cloud.aistudio ?? [])]
        } catch {
          /* ignore */
        }
      }
      setAllModels(list)
      setBackendDown(false)
      const shown = visibleModels(list, settings.showAllModels)
      if (!shown.includes(settings.model)) {
        const pick = pickDefaultModel(shown)
        if (pick) update('model', pick)
      }
    } catch (e) {
      setModelsError(e instanceof Error ? e.message : 'Could not fetch models from backend.')
      setBackendDown(true)
    } finally {
      setModelsLoading(false)
    }
  }, [settings.enableCloudModels, settings.showAllModels, settings.model, update])

  useEffect(() => {
    void loadModels()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings.enableCloudModels])

  // Re-evaluate default model when the filtered list changes.
  const displayedModels = useMemo(
    () => visibleModels(allModels, settings.showAllModels),
    [allModels, settings.showAllModels],
  )
  useEffect(() => {
    if (displayedModels.length && !displayedModels.includes(settings.model)) {
      update('model', pickDefaultModel(displayedModels))
    }
  }, [displayedModels, settings.model, update])

  // ---- Capabilities + thinking options per model ----
  useEffect(() => {
    const model = settings.model
    if (!model) return
    if (isCloudModel(model)) {
      setCapabilities([])
      setThinkLevels([])
      setThinkingSupported(false)
      return
    }
    let cancelled = false
    ;(async () => {
      try {
        const caps = await fetchCapabilities(model)
        if (!cancelled) setCapabilities(caps.capabilities ?? [])
      } catch {
        if (!cancelled) setCapabilities([])
      }
      try {
        const opts = await fetchThinkingOptions(model)
        if (cancelled) return
        const levels = (opts.values ?? []).filter((v): v is string => typeof v === 'string')
        const supported = (opts.values ?? []).some((v) => v === true || typeof v === 'string')
        setThinkLevels(levels)
        setThinkingSupported(supported)
        if (levels.length && !levels.includes(settings.thinkLevel)) {
          update('thinkLevel', levels[0])
        }
      } catch {
        if (!cancelled) {
          setThinkLevels([])
          setThinkingSupported(false)
        }
      }
    })()
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings.model])

  // ---- Auto-scroll ----
  useEffect(() => {
    const el = scrollRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [messages, liveContent, liveThinking, liveSteps])


  // Gapless streaming TTS via a single shared Web Audio player.
  const ttsPlayerRef = useRef<TtsPlayer | null>(null)
  if (!ttsPlayerRef.current) ttsPlayerRef.current = new TtsPlayer()

  // Unified "something is speaking" state for the floating play/stop control.
  // source: 'auto' (streaming auto-speak) or 'listen' (one-shot player).
  const [speaking, setSpeaking] = useState<null | { source: 'auto' | 'listen' }>(null)
  const listenAudioRef = useRef<HTMLAudioElement | null>(null)
  // Track the message whose Listen audio is currently showing, so we can clear
  // its "speaking" spinner if the user stops via the floating control.
  const listenMsgRef = useRef<string | null>(null)

  const playTtsChunk = useCallback((b64: string) => {
    // Add a short pause after each chunk so sentences/table rows have a
    // natural gap instead of running together.
    void ttsPlayerRef.current?.enqueue(b64, 0.45)
  }, [])

  // When auto-speak finishes naturally, clear the floating control.
  useEffect(() => {
    ttsPlayerRef.current?.onEnded(() => {
      setSpeaking((s) => (s?.source === 'auto' ? null : s))
    })
    return () => ttsPlayerRef.current?.onEnded(null)
  }, [])

  // Stop whatever is currently speaking (floating control / Stop button).
  const stopSpeaking = useCallback(() => {
    ttsPlayerRef.current?.stop()
    if (listenAudioRef.current) {
      listenAudioRef.current.pause()
      listenAudioRef.current.currentTime = 0
    }
    const msgId = listenMsgRef.current
    if (msgId) {
      setMessages((prev) => prev.map((m) => (m.id === msgId ? { ...m, speaking: false } : m)))
      listenMsgRef.current = null
    }
    setSpeaking(null)
    setTtsPaused(false)
  }, [])

  const [ttsPaused, setTtsPaused] = useState(false)
  const togglePause = useCallback(() => {
    const player = ttsPlayerRef.current
    if (!player) return
    if (ttsPaused) {
      player.resume()
      listenAudioRef.current?.play().catch(() => {})
      setTtsPaused(false)
    } else {
      player.pause()
      listenAudioRef.current?.pause()
      setTtsPaused(true)
    }
  }, [ttsPaused])

  // ---- Build wire messages ----
  // Historical images are still sent so the backend can keep their extracted
  // description in context. The backend caches extractions by image hash, so an
  // image is analysed by the vision model only once (not on every turn).
  const toWireMessages = (msgs: UIMessage[]): ChatMessage[] =>
    msgs.map((m) => {
      const images: string[] = []
      if (m.role === 'user' && m.media) {
        for (const md of m.media) if (md.kind === 'image') images.push(md.data)
      }
      return { role: m.role, content: m.content, images }
    })

  const handleSend = useCallback(
    async (text: string, attachments: PendingAttachment[]) => {
      if (!settings.model) return

      let prompt = text
      const media: UIMessage['media'] = []
      const imageB64: string[] = []
      let hasAudio = false
      let firstAudioB64 = ''
      let hasImage = false

      for (const att of attachments) {
        const b64 = await fileToBase64(att.file)
        media.push({ kind: att.isAudio ? 'audio' : 'image', name: att.file.name, data: b64 })
        if (att.isAudio) {
          hasAudio = true
          if (!firstAudioB64) firstAudioB64 = b64
        } else {
          hasImage = true
          imageB64.push(b64)
        }
      }

      // Capability guard (refresh live if attachments present).
      let caps = capabilities
      if (attachments.length) {
        try {
          caps = (await fetchCapabilities(settings.model)).capabilities ?? caps
          setCapabilities(caps)
        } catch {
          /* keep cached */
        }
      }

      // Auto-transcribe audio when no text given.
      if (hasAudio && !prompt.trim() && firstAudioB64) {
        try {
          const t = await transcribeAudio(firstAudioB64)
          if (t.trim()) prompt = t.trim()
        } catch {
          /* ignore */
        }
      }

      const needs: string[] = []
      if (hasImage && isCloudModel(settings.model) && !caps.includes('vision')) needs.push('vision')
      let forwardImages = imageB64
      if (hasAudio && !caps.includes('audio')) {
        if (prompt.trim()) {
          forwardImages = imageB64 // drop audio from wire, keep images
        } else {
          needs.push('audio')
        }
      }
      if (needs.length) {
        alert(
          `Model ${settings.model} cannot process ${needs.join(' and ')} input. Pick a capable model (e.g. gemma4:e4b for images, lfm3-omni for audio).`,
        )
        return
      }

      const userMsg: UIMessage = {
        id: uid(),
        role: 'user',
        content: prompt,
        media: media.length ? media : undefined,
      }
      // Attach base64 images for wire (stored separately via media already)
      const wireUser: ChatMessage = { role: 'user', content: prompt, images: forwardImages }
      const history = [...messages, userMsg]
      setMessages(history)

      // Prepare request
      const thinkValue = settings.thinkingEnabled
        ? thinkLevels.length
          ? settings.thinkLevel
          : true
        : false
      const provider = (settings.searchProvider ?? 'ddg') as SearchProvider

      const request: ChatRequest = {
        model: settings.model,
        messages: [
          ...toWireMessages(messages),
          wireUser,
        ],
        temperature: settings.temperature,
        context_window: settings.contextWindow,
        think: thinkValue,
        web_search: settings.webSearch,
        deep_research: settings.deepResearch,
        search_provider: provider,
        tavily_api_key: settings.tavilyApiKey || null,
        system_prompt: settings.systemPrompt || null,
      }

      setStreaming(true)
      setLiveSteps([])
      setLiveThinking('')
      setLiveContent('')
      setSidebarOpen(false)

      // Start streaming TTS if enabled.
      if (settings.ttsEnabled) {
        // Stop any playback from a previous reply so streams never overlap.
        ttsPlayerRef.current?.stop()
        // Stop any lingering Listen one-shot too.
        if (listenAudioRef.current) {
          listenAudioRef.current.pause()
          listenAudioRef.current.currentTime = 0
        }
        const id = uid()
        ttsStream.current = createSpeechStream(id, {
          onAudio: playTtsChunk,
          onError: (m) => console.warn('TTS error:', m),
        })
      } else {
        ttsStream.current = null
      }

      const controller = new AbortController()
      abortRef.current = controller

      let accumulator = ''
      let thinkingAcc = ''
      let steps: string[] = []
      let sources: Source[] = []
      let images: ImageResult[] = []
      let stats: GenerationStats | undefined

      try {
        await streamChat(
          request,
          (chunk) => {
            if ('search_status' in chunk) {
              steps = [...steps, chunk.search_status]
              setLiveSteps(steps)
            } else if ('search_results' in chunk) {
              const seen = new Set(sources.map((s) => s.url))
              for (const s of chunk.search_results) {
                if (s.url && !seen.has(s.url)) {
                  seen.add(s.url)
                  sources.push(s)
                }
              }
            } else if ('search_images' in chunk) {
              const seen = new Set(images.map((i) => i.url))
              for (const img of chunk.search_images) {
                if (img.url && !seen.has(img.url)) {
                  seen.add(img.url)
                  images.push(img)
                }
              }
            } else if ('search_error' in chunk) {
              steps = [...steps, `⚠️ ${chunk.search_error}`]
              setLiveSteps(steps)
            } else if ('error' in chunk) {
              steps = [...steps, `⚠️ ${chunk.error}`]
              setLiveSteps(steps)
            } else if ('message' in chunk) {
              const msg = chunk.message
              if (msg.thinking) {
                thinkingAcc += msg.thinking
                setLiveThinking(thinkingAcc)
              }
              if (msg.content) {
                accumulator += msg.content
                setLiveContent(accumulator)
              }
            }
            if ('done' in chunk && chunk.done) {
              const totalDur = (chunk.total_duration ?? 0) / 1e9
              const evalCount = chunk.eval_count ?? 0
              const evalDur = (chunk.eval_duration ?? 0) / 1e9
              const tps = evalCount && evalDur > 0 ? evalCount / evalDur : 0
              const ctxUsed = (chunk.prompt_eval_count ?? 0) + evalCount
              if (ctxUsed) setLastCtxUsed(ctxUsed)
              stats = {
                totalDurationSec: totalDur || 0,
                evalCount,
                tokensPerSec: tps,
                contextUsed: ctxUsed,
              }
            }
          },
          controller.signal,
        )
      } catch (e) {
        if (!(e instanceof DOMException && e.name === 'AbortError')) {
          steps = [...steps, `⚠️ ${e instanceof Error ? e.message : 'Connection error'}`]
          setLiveSteps(steps)
        }
      } finally {
        if (ttsStream.current) {
          // Speak the completed reply once, sentence by sentence, strictly in
          // order (each enqueue is awaited so audio never plays out of order).
          const stream = ttsStream.current
          ttsStream.current = null
          const spoken = stripMarkdownForSpeech(accumulator)
          const { ready } = popCompleteSentences(spoken + '\n')
          const sentences = (ready.length ? ready : spoken ? [spoken] : []).filter(
            (s) => /[\p{L}]/u.test(s),
          )
          void (async () => {
            if (!sentences.length) return
            setSpeaking({ source: 'auto' })
            for (const sentence of sentences) {
              await stream.enqueue(sentence.slice(0, 4096), false, settings.ttsVoice, voiceToProvider(settings.ttsVoice))
            }
            await stream.enqueue('', true, settings.ttsVoice, voiceToProvider(settings.ttsVoice))
          })()
        }
        const assistant: UIMessage = {
          id: uid(),
          role: 'assistant',
          content: accumulator,
          thinking: thinkingAcc || undefined,
          steps: steps.length ? steps : undefined,
          sources: sources.length ? sources : undefined,
          images: images.length ? images : undefined,
          stats,
        }
        setMessages((prev) => [...prev, assistant])
        setStreaming(false)
        setLiveSteps([])
        setLiveThinking('')
        setLiveContent('')
        abortRef.current = null
      }
    },
    [
      settings.model,
      settings.temperature,
      settings.contextWindow,
      settings.thinkingEnabled,
      settings.thinkLevel,
      settings.webSearch,
      settings.deepResearch,
      settings.searchProvider,
      settings.tavilyApiKey,
      settings.systemPrompt,
      settings.ttsEnabled,
      settings.ttsVoice,
      capabilities,
      messages,
      thinkLevels,
      playTtsChunk,
    ],
  )

  const handleStop = useCallback(() => {
    abortRef.current?.abort()
  }, [])

  // One-shot speech synthesis for a given voice; returns a blob URL.
  const synthesizeBlob = useCallback(async (voice: string, text: string): Promise<string> => {
    const spoken = stripMarkdownForSpeech(text)
    if (!spoken) throw new Error('Nothing to speak')
    const provider = voiceToProvider(voice)
    const body =
      provider === 'ollama'
        ? { provider: 'ollama', model: 'lfm3-omni:latest', input: spoken.slice(0, 4096) }
        : { provider, voice, input: spoken.slice(0, 4096) }
    const res = await fetch(`${API_BASE}/speech`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    if (!res.ok) throw new Error(`TTS failed (${res.status})`)
    const blob = await res.blob()
    return URL.createObjectURL(blob)
  }, [])

  // "Listen" plays the reply through the shared gapless player (so the floating
  // play/stop control is linked and rows get natural gaps) and also stores a
  // blob URL for a replayable Streamlit-style audio bar.
  const handleSpeak = useCallback(
    async (messageId: string, text: string) => {
      setMessages((prev) =>
        prev.map((m) => (m.id === messageId ? { ...m, speaking: true, audioError: undefined } : m)),
      )
      const player = ttsPlayerRef.current
      player?.stop()
      setTtsPaused(false)
      try {
        const spoken = stripMarkdownForSpeech(text)
        const { ready } = popCompleteSentences(spoken + '\n')
        const sentences = (ready.length ? ready : spoken ? [spoken] : []).filter((s) => /[\p{L}]/u.test(s))
        if (!sentences.length) throw new Error('Nothing to speak')

        // Kick off blob generation for the replay bar (non-blocking).
        synthesizeBlob(settings.ttsVoice, text)
          .then((url) =>
            setMessages((prev) =>
              prev.map((m) => (m.id === messageId ? { ...m, audioUrl: url, speaking: false } : m)),
            ),
          )
          .catch(() => {})

        // Stream sentences through the gapless player with gaps + linked control.
        const provider = voiceToProvider(settings.ttsVoice)
        const model = provider === 'ollama' ? 'lfm3-omni:latest' : 'gemini-2.5-flash-preview-tts'
        const voice = settings.ttsVoice
        setSpeaking({ source: 'listen' })
        void (async () => {
          for (const sentence of sentences) {
            try {
              const res = await fetch(`${API_BASE}/speech`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ provider, voice, model, input: sentence.slice(0, 4096) }),
              })
              if (!res.ok) continue
              const blob = await res.blob()
              const b64 = await blob.arrayBuffer().then((buf) => {
                let bin = ''
                const bytes = new Uint8Array(buf)
                for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i])
                return btoa(bin)
              })
              await player?.enqueue(b64, 0.45)
            } catch {
              /* skip failed sentence */
            }
          }
        })()
      } catch {
        setMessages((prev) =>
          prev.map((m) => (m.id === messageId ? { ...m, speaking: false, audioError: true } : m)),
        )
      }
    },
    [settings.ttsVoice, synthesizeBlob],
  )

  const [testingVoice, setTestingVoice] = useState<string | null>(null)
  const handleTestVoice = useCallback(
    async (voice: string) => {
      setTestingVoice(voice)
      try {
        const url = await synthesizeBlob(
          voice,
          `Hi, this is the ${voice} voice. Here is a short sample of how I sound when reading your replies.`,
        )
        const audio = new Audio(url)
        await audio.play().catch(() => {})
      } catch {
        /* ignore */
      } finally {
        setTimeout(() => setTestingVoice(null), 1200)
      }
    },
    [synthesizeBlob],
  )

  const onNewChat = useCallback(() => {
    abortRef.current?.abort()
    setMessages([])
    setLastCtxUsed(0)
    setLiveContent('')
    setLiveThinking('')
    setLiveSteps([])
  }, [])

  const meta = useMemo(() => {
    const caps = capabilities
    const parts: string[] = []
    if (caps.includes('vision')) parts.push('images')
    if (caps.includes('audio')) parts.push('audio')
    return parts.length ? `Attachments: ${parts.join(', ')}` : 'No attachments'
  }, [capabilities])

  const liveMessage: UIMessage | null = streaming
    ? {
        id: 'live',
        role: 'assistant',
        content: liveContent,
        thinking: liveThinking,
        steps: liveSteps,
      }
    : null

  const maxWidth = settings.chatLayout === 'compact' ? 'max-w-3xl' : 'max-w-4xl'

  return (
    <div className="flex min-h-screen">
      {/* background glow */}
      <div
        className="pointer-events-none fixed inset-0 -z-10"
        style={{
          background:
            'radial-gradient(ellipse 60% 52% at 50% 56%, var(--glow) 0%, color-mix(in srgb, var(--glow) 45%, transparent) 40%, transparent 72%)',
        }}
      />
      <Sidebar
        settings={settings}
        update={update}
        models={displayedModels}
        modelsLoading={modelsLoading}
        modelsError={modelsError}
        thinkLevels={thinkLevels}
        thinkingSupported={thinkingSupported}
        capabilities={capabilities}
        lastCtxUsed={lastCtxUsed}
        onNewChat={onNewChat}
        onTestVoice={handleTestVoice}
        testingVoice={testingVoice}
        onUnloadAll={async () => {
          await unloadAllModels()
        }}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <div className="flex min-h-screen w-full flex-1 flex-col">
        {/* header */}
        <header className="sticky top-0 z-20 border-b border-line bg-headerbg backdrop-blur-xl">
          <div className="mx-auto flex w-full max-w-4xl items-center justify-between gap-2 px-4 py-2.5">
            <div className="flex items-center gap-2">
              <button
                className="rounded-lg p-1.5 text-muted hover:bg-surfacehover md:hidden"
                onClick={() => setSidebarOpen(true)}
              >
                <Menu size={18} />
              </button>
              <span className="text-[1.05rem] font-semibold flex items-center gap-1.5 text-app">
                <Sparkles size={16} className="text-brand-purple" />
                Local LLM Chatbot
              </span>
            </div>
            <div className="flex items-center gap-2 text-[0.88rem] text-muted">
              {backendDown && (
                <span className="flex items-center gap-1 text-red-400/80">
                  <WifiOff size={12} /> offline
                </span>
              )}
              <span className="max-w-[40vw] truncate">
                Model: <span className="text-soft">{settings.model || 'none selected'}</span>
              </span>
              <span className="hidden sm:inline">· {meta}</span>
              <button
                onClick={toggleTheme}
                className="ml-1 rounded-lg p-1.5 text-muted hover:bg-surfacehover hover:text-app transition-colors"
                title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              >
                {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
              </button>
            </div>
          </div>
        </header>

        {/* Gemini-style floating play/pause + stop control while speaking */}
        {speaking && (
          <div className="fixed right-4 top-14 z-50 flex items-center gap-1 rounded-full border border-line bg-surface/95 px-1.5 py-1 shadow-lg shadow-black/30 backdrop-blur-xl animate-fade-up">
            <span className="search-spark mx-1" />
            <button
              type="button"
              onClick={togglePause}
              className="flex h-8 w-8 items-center justify-center rounded-full text-app hover:bg-surfacehover transition-colors"
              title={ttsPaused ? 'Resume' : 'Pause'}
            >
              {ttsPaused ? <Play size={15} fill="currentColor" /> : <Pause size={15} fill="currentColor" />}
            </button>
            <button
              type="button"
              onClick={stopSpeaking}
              className="flex h-8 w-8 items-center justify-center rounded-full text-red-400 hover:bg-red-500/15 transition-colors"
              title="Stop speaking"
            >
              <Square size={13} fill="currentColor" />
            </button>
          </div>
        )}

        {/* messages */}
        <main ref={scrollRef} className="flex-1 overflow-y-auto">
          <div className={cnContainer(maxWidth)}>
            {messages.length === 0 && !streaming ? (
              <EmptyState model={settings.model} />
            ) : (
              <div className="space-y-5 py-6">
                {messages.map((m) => (
                  <MessageBubble
                    key={m.id}
                    message={m}
                    contextWindow={settings.contextWindow}
                    onSpeak={handleSpeak}
                  />
                ))}
                {liveMessage && (
                  <MessageBubble
                    message={liveMessage}
                    contextWindow={settings.contextWindow}
                    streaming
                  />
                )}
              </div>
            )}
          </div>
        </main>

        {/* composer */}
        <div className="sticky bottom-0 pt-2" style={{ background: 'linear-gradient(to top, var(--app-bg) 30%, color-mix(in srgb, var(--app-bg) 92%, transparent))' }}>
          <Composer
            onSend={handleSend}
            disabled={!settings.model}
            streaming={streaming}
            onStop={handleStop}
          />
        </div>
      </div>
    </div>
  )
}

function cnContainer(maxWidth: string) {
  return `mx-auto w-full ${maxWidth} px-4`
}

function EmptyState({ model }: { model: string }) {
  return (
    <div className="flex min-h-[55vh] flex-col items-center justify-center text-center">
      <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-brand-blue/25 to-brand-purple/25 border border-line">
        <Sparkles size={26} className="text-brand-purple" />
      </div>
      <h1 className="text-2xl font-semibold text-app">How can I help you today?</h1>
      <p className="mt-2 max-w-md text-sm text-muted">
        {model
          ? `Chatting with ${model}. Enable web search or deep research in settings for up-to-date answers.`
          : 'Select a model in settings to get started.'}
      </p>
    </div>
  )
}
