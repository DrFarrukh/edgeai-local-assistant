import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Menu, Sparkles, WifiOff, Sun, Moon, Pause, Play, Square, FileText } from 'lucide-react'
import { Sidebar } from './components/Sidebar'
import { ChatsPanel } from './components/ChatsPanel'
import { ReferencesDrawer } from './components/ReferencesDrawer'
import { LibraryModal } from './components/LibraryModal'
import { Composer, type PendingAttachment } from './components/Composer'
import { MessageBubble, type TraceItem, type UIMessage } from './components/MessageBubble'
import {
  API_BASE,
  createSpeechStream,
  fetchCapabilities,
  fetchModels,
  fetchThinkingOptions,
  streamChat,
  transcribeAudio,
  summarizeTitle,
  unloadAllModels,
  uploadRagDocument,
} from './lib/api'
import {
  forcedCtxFor,
  curateModels,
  DEFAULT_SETTINGS,
  RECOMMENDED_SYSTEM_PROMPT,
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
  WeatherData,
  MathResult,
  CodeExecItem,
  UploadJob,
} from './lib/types'
import type { PlotFigure } from './components/PlotCard'
import {
  fileToBase64,
  popCompleteSentences,
  stripMarkdownForSpeech,
  uid,
  voiceToProvider,
  blobToBase64,
} from './lib/utils'
import { TtsPlayer } from './lib/ttsPlayer'
import {
  loadConversations,
  loadCurrentId,
  saveConversations,
  saveCurrentId,
  titleFromMessages,
  type Conversation,
} from './lib/history'

/** Conversation id currently encoded in the URL (?c=<id>), if any. */
function conversationIdFromUrl(): string | null {
  try {
    return new URLSearchParams(window.location.search).get('c')
  } catch {
    return null
  }
}

/** Reflect the active conversation in the URL, like ChatGPT/Gemini/DeepSeek.
 *  Uses pushState for real navigations (back/forward aware) and replaceState
 *  for in-place updates (first message of a new chat). */
function setConversationUrl(id: string | null, mode: 'push' | 'replace' = 'push') {
  try {
    const url = new URL(window.location.href)
    if (id) url.searchParams.set('c', id)
    else url.searchParams.delete('c')
    const next = url.pathname + url.search + url.hash
    if (next === window.location.pathname + window.location.search + window.location.hash) return
    if (mode === 'replace') window.history.replaceState({ c: id }, '', next)
    else window.history.pushState({ c: id }, '', next)
  } catch {
    /* ignore */
  }
}

function SettingsStore() {
  const [settings, setSettings] = useState<Settings>(() => {
    try {
      const raw = localStorage.getItem('local-llm-settings')
      if (raw) {
        const merged: Settings = { ...DEFAULT_SETTINGS, ...JSON.parse(raw) }
        // One-time upgrade: replace the old bare default prompt with the strong
        // recommended one (only if the user never customized it).
        const p = (merged.systemPrompt || '').trim()
        if (!p || p === 'You are a helpful assistant.') {
          merged.systemPrompt = RECOMMENDED_SYSTEM_PROMPT
        }
        return merged
      }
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

/** Restore stored messages, dropping ephemeral audio state (blob/data URLs and
 *  speaking flags) that can't be trusted after a reload. */
function hydrateMessages(messages: UIMessage[]): UIMessage[] {
  return messages.map((m) => ({ ...m, audioUrl: undefined, speaking: false, audioError: undefined }))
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
  useEffect(() => {
    document.documentElement.classList.toggle('large-font', settings.largeFont)
  }, [settings.largeFont])
  const toggleTheme = useCallback(() => setTheme((t) => (t === 'dark' ? 'light' : 'dark')), [])

  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [chatsOpen, setChatsOpen] = useState(() => {
    try {
      const v = localStorage.getItem('local-llm-chats-open')
      return v === null ? true : v === '1'
    } catch {
      return true
    }
  })
  const setChatsOpenPersist = useCallback((v: boolean) => {
    setChatsOpen(v)
    try {
      localStorage.setItem('local-llm-chats-open', v ? '1' : '0')
    } catch {
      /* ignore */
    }
  }, [])
  const [refsOpen, setRefsOpen] = useState(false)
  const [refsTab, setRefsTab] = useState<'references' | 'documents'>('references')
  const [libraryOpen, setLibraryOpen] = useState(false)
  const [docsRefreshKey, setDocsRefreshKey] = useState(0)
  const [uploadJobs, setUploadJobs] = useState<UploadJob[]>([])
  const uploadQueueRef = useRef<{ id: string; file: File; chatId: string | null }[]>([])
  const uploadWorkerActiveRef = useRef(false)
  const [heldSend, setHeldSend] = useState<{ text: string; attachments: PendingAttachment[] } | null>(null)
  const [location, setLocation] = useState<string>('')
  const [locating, setLocating] = useState(false)
  const [allModels, setAllModels] = useState<string[]>([])
  const [, setModelsLoading] = useState(true)
  const [, setModelsError] = useState<string | null>(null)
  const [capabilities, setCapabilities] = useState<string[]>([])
  const [thinkLevels, setThinkLevels] = useState<string[]>([])
  const [thinkingSupported, setThinkingSupported] = useState(true)
  const [backendDown, setBackendDown] = useState(false)

  const [messages, setMessages] = useState<UIMessage[]>([])
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [currentId, setCurrentId] = useState<string | null>(null)
  const [streaming, setStreaming] = useState(false)
  const [liveSteps, setLiveSteps] = useState<string[]>([])
  const [liveTrace, setLiveTrace] = useState<TraceItem[]>([])
  const [liveThinking, setLiveThinking] = useState('')
  const [liveContent, setLiveContent] = useState('')
  const [liveImages, setLiveImages] = useState<ImageResult[]>([])
  const [liveWeather, setLiveWeather] = useState<WeatherData | null>(null)
  const [livePlot, setLivePlot] = useState<PlotFigure | null>(null)
  const [liveMath, setLiveMath] = useState<MathResult | null>(null)
  const [liveCodeExecs, setLiveCodeExecs] = useState<CodeExecItem[]>([])
  const [livePlotCheck, setLivePlotCheck] = useState<string>('')
  const [livePlan, setLivePlan] = useState<string>('')
  const [lastCtxUsed, setLastCtxUsed] = useState(0)

  // ---- Chat history (persisted locally) ----
  useEffect(() => {
    const convos = loadConversations()
    setConversations(convos)
    const urlId = conversationIdFromUrl()
    const savedId = loadCurrentId()
    const active =
      convos.find((c) => c.id === urlId) ??
      convos.find((c) => c.id === savedId) ??
      convos[0]
    if (active) {
      setCurrentId(active.id)
      setMessages(hydrateMessages(active.messages))
      setConversationUrl(active.id, 'replace')
    } else {
      const id = uid()
      setCurrentId(id)
      setMessages([])
      setConversationUrl(null, 'replace')
    }
  }, [])

  // Back/forward: load whatever conversation the URL now points to.
  useEffect(() => {
    const onPop = () => {
      abortRef.current?.abort()
      setSpeaking(null)
      ttsPlayerRef.current?.stop()
      const id = conversationIdFromUrl()
      const convo = id ? loadConversations().find((c) => c.id === id) : undefined
      if (convo) {
        setCurrentId(convo.id)
        setMessages(hydrateMessages(convo.messages))
        saveCurrentId(convo.id)
      } else {
        // No id in URL (e.g. back to "New chat"): start a fresh, unsaved chat.
        setCurrentId(uid())
        setMessages([])
      }
      setLiveContent('')
      setLiveThinking('')
      setLiveSteps([])
      setLiveImages([])
      setLiveWeather(null)
      setLivePlot(null)
      setLiveMath(null)
      setLiveCodeExecs([])
      setLivePlotCheck('')
      setLivePlan('')
    }
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  // Persist the active conversation whenever messages change.
  useEffect(() => {
    if (!currentId) return
    setConversations((prev) => {
      const idx = prev.findIndex((c) => c.id === currentId)
      const existing = idx >= 0 ? prev[idx] : undefined
      // Keep a user-renamed or previously-summarized title; only seed a
      // provisional title from the first message so the list isn't empty.
      const provisional = titleFromMessages(messages) || 'New chat'
      const title = existing && existing.title && existing.title !== 'New chat' ? existing.title : provisional
      const entry: Conversation = {
        id: currentId,
        title,
        messages,
        updatedAt: Date.now(),
        manualTitle: existing?.manualTitle,
      }
      let next: Conversation[]
      if (idx >= 0) {
        next = [...prev]
        next[idx] = entry
      } else {
        if (messages.length === 0) return prev // don't store empty chats
        next = [entry, ...prev]
      }
      saveConversations(next)
      return next
    })
    saveCurrentId(currentId)
    // Once a chat has content, reflect it in the URL (?c=<id>) in place.
    if (messages.length > 0) setConversationUrl(currentId, 'replace')
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [messages, currentId])

  // Auto-title: once a conversation reaches up to 5 messages, summarize it.
  const summarizedRef = useRef<Set<string>>(new Set())
  useEffect(() => {
    if (!currentId || !settings.model) return
    const count = messages.length
    if (count < 2 || count > 5) return
    if (summarizedRef.current.has(currentId)) return
    // Only summarize when the model just finished (last message is assistant).
    if (messages[messages.length - 1]?.role !== 'assistant') return
    const convo = conversations.find((c) => c.id === currentId)
    if (convo?.manualTitle) return
    summarizedRef.current.add(currentId)
    const transcript = messages
      .slice(0, 5)
      .map((m) => `${m.role === 'user' ? 'User' : 'Assistant'}: ${m.content}`)
      .join('\n')
    summarizeTitle(settings.model, transcript, settings.contextWindow).then((title) => {
      if (!title) return
      setConversations((prev) => {
        const next = prev.map((c) =>
          c.id === currentId && !c.manualTitle ? { ...c, title } : c,
        )
        saveConversations(next)
        return next
      })
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [messages, currentId, settings.model])

  const renameConversation = useCallback((id: string, title: string) => {
    const clean = title.trim().slice(0, 80) || 'New chat'
    setConversations((prev) => {
      const next = prev.map((c) => (c.id === id ? { ...c, title: clean, manualTitle: true } : c))
      saveConversations(next)
      return next
    })
  }, [])

  const abortRef = useRef<AbortController | null>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const ttsStream = useRef<ReturnType<typeof createSpeechStream> | null>(null)

  // ---- Load models ----
  const loadModels = useCallback(async () => {
    setModelsLoading(true)
    setModelsError(null)
    try {
      const res = await fetchModels()
      const list = res.models ?? []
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
  }, [settings.showAllModels, settings.model, update])

  useEffect(() => {
    void loadModels()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Re-evaluate default model when the filtered list changes.
  const displayedModels = useMemo(
    () => curateModels(visibleModels(allModels, settings.showAllModels)),
    [allModels, settings.showAllModels],
  )
  useEffect(() => {
    if (displayedModels.length && !displayedModels.includes(settings.model)) {
      update('model', pickDefaultModel(displayedModels))
    }
  }, [displayedModels, settings.model, update])

  // Auto-select each model's max 100%-GPU context window.
  useEffect(() => {
    const autoCtx = forcedCtxFor(settings.model)
    if (autoCtx && settings.contextWindow !== autoCtx) {
      update('contextWindow', autoCtx)
    }
  }, [settings.model, settings.contextWindow, update])

  // ---- Capabilities + thinking options per model ----
  useEffect(() => {
    const model = settings.model
    if (!model) return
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
  // Monotonic id for the latest Listen request; older in-flight ones bail out.
  const speakReqRef = useRef(0)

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
    // Invalidate any in-flight Listen synthesis so it won't start playing.
    speakReqRef.current++
    ttsPlayerRef.current?.stop()
    if (listenAudioRef.current) {
      listenAudioRef.current.pause()
      listenAudioRef.current.onended = null
      listenAudioRef.current = null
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
      const activeUploads = uploadJobs.some((j) => j.status === 'queued' || j.status === 'processing')
      if (activeUploads) {
        setHeldSend({ text, attachments })
        return
      }

      let prompt = text
      const media: UIMessage['media'] = []
      const imageB64: string[] = []
      let hasAudio = false
      let firstAudioB64 = ''

      for (const att of attachments) {
        const b64 = await fileToBase64(att.file)
        media.push({ kind: att.isAudio ? 'audio' : 'image', name: att.file.name, data: b64 })
        if (att.isAudio) {
          hasAudio = true
          if (!firstAudioB64) firstAudioB64 = b64
        } else {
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
      // Text-only models automatically use backend vision extraction + offload for images.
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
        system_prompt:
          (settings.systemPrompt || '') +
          (location ? `\n\nUser location: ${location}. Use it for weather/local queries when relevant.` : '') ||
          null,
        force_cpu: settings.forceCpu,
        conversation_id: currentId,
      }

      setStreaming(true)
      setLiveSteps([])
      setLiveTrace([])
      setLiveThinking('')
      setLiveContent('')
      setLiveImages([])
      setLiveWeather(null)
      setLivePlot(null)
      setLiveMath(null)
      setLiveCodeExecs([])
      setLivePlotCheck('')
      setLivePlan('')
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
      let trace: TraceItem[] = []
      let sources: Source[] = []
      let images: ImageResult[] = []
      let weather: WeatherData | undefined
      let plot: PlotFigure | undefined
      let mathResult: MathResult | undefined
      let codeExecs: CodeExecItem[] = []
      let plotCheck = ''
      let plan = ''
      let stats: GenerationStats | undefined
      let thinkStart = 0
      let thinkEnd = 0

      const pushTraceStep = (text: string) => {
        const last = trace[trace.length - 1]
        if (last?.kind === 'step' && last.text === text) return
        trace = [...trace, { kind: 'step', text }]
        setLiveTrace(trace)
      }
      const appendTraceThought = (delta: string) => {
        const last = trace[trace.length - 1]
        if (last?.kind === 'thought') {
          trace = [...trace.slice(0, -1), { kind: 'thought', text: last.text + delta }]
        } else {
          trace = [...trace, { kind: 'thought', text: delta }]
        }
        setLiveTrace(trace)
      }

      try {
        await streamChat(
          request,
          (chunk) => {
            if ('ctx_used' in chunk) {
              if (chunk.ctx_used > 0) setLastCtxUsed(chunk.ctx_used)
            } else if ('search_status' in chunk) {
              // Dedupe consecutive identical status lines (e.g. repeated "Running code…").
              if (steps[steps.length - 1] !== chunk.search_status) {
                steps = [...steps, chunk.search_status]
                setLiveSteps(steps)
              }
              pushTraceStep(chunk.search_status)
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
              setLiveImages([...images])
            } else if ('weather' in chunk) {
              weather = chunk.weather
              setLiveWeather(chunk.weather)
            } else if ('plot' in chunk) {
              plot = chunk.plot as PlotFigure
              setLivePlot(chunk.plot as PlotFigure)
            } else if ('math' in chunk) {
              mathResult = chunk.math
              setLiveMath(chunk.math)
            } else if ('code_exec' in chunk) {
              const item = chunk.code_exec
              const idx = codeExecs.findIndex((c) => c.id === item.id)
              codeExecs =
                idx >= 0
                  ? codeExecs.map((c, i) => (i === idx ? item : c))
                  : [...codeExecs, item]
              setLiveCodeExecs(codeExecs)
            } else if ('plot_check' in chunk) {
              plotCheck = chunk.plot_check
              setLivePlotCheck(chunk.plot_check)
            } else if ('plan' in chunk) {
              plan = chunk.plan
              setLivePlan(chunk.plan)
            } else if ('search_error' in chunk) {
              const errStep = `⚠️ ${chunk.search_error}`
              steps = [...steps, errStep]
              setLiveSteps(steps)
              pushTraceStep(errStep)
            } else if ('error' in chunk) {
              const errStep = `⚠️ ${chunk.error}`
              steps = [...steps, errStep]
              setLiveSteps(steps)
              pushTraceStep(errStep)
            } else if ('message' in chunk) {
              const msg = chunk.message
              if (msg.thinking) {
                if (!thinkStart) thinkStart = performance.now()
                thinkingAcc += msg.thinking
                setLiveThinking(thinkingAcc)
                appendTraceThought(msg.thinking)
                setLastCtxUsed((c) => c + 1)
              }
              if (chunk.replace_content) {
                accumulator = msg.content ?? ''
                if (accumulator && thinkingAcc && !thinkEnd) thinkEnd = performance.now()
                setLiveContent(accumulator)
              } else if (msg.content) {
                if (!thinkStart) thinkStart = performance.now()
                if (thinkingAcc && !thinkEnd) thinkEnd = performance.now()
                accumulator += msg.content
                setLiveContent(accumulator)
                setLastCtxUsed((c) => c + 1)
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
        const thinkSeconds =
          thinkStart && thinkEnd ? Math.max(1, Math.round((thinkEnd - thinkStart) / 1000)) : undefined
        const assistant: UIMessage = {
          id: uid(),
          role: 'assistant',
          content: accumulator,
          thinking: thinkingAcc || undefined,
          thinkingSeconds: thinkSeconds,
          steps: steps.length ? steps : undefined,
          trace: trace.length ? trace : undefined,
          sources: sources.length ? sources : undefined,
          images: images.length ? images : undefined,
          weather: weather,
          plot: plot,
          math: mathResult,
          codeExecs: codeExecs.length ? codeExecs : undefined,
          plotCheck: plotCheck || undefined,
          plan: plan || undefined,
          stats,
        }
        setMessages((prev) => [...prev, assistant])
        setStreaming(false)
        setLiveSteps([])
        setLiveTrace([])
        setLiveThinking('')
        setLiveContent('')
        setLiveWeather(null)
        setLivePlot(null)
        setLiveMath(null)
        setLiveCodeExecs([])
        setLivePlotCheck('')
        setLivePlan('')
        setLiveImages([])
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
      location,
    ],
  )

  const enqueueUploads = useCallback(
    (files: FileList | File[]) => {
      const list = Array.from(files)
      if (!list.length) return
      const targetChatId = currentId
      const newJobs: UploadJob[] = list.map((file) => ({
        id: uid(),
        name: file.name,
        status: 'queued',
      }))
      list.forEach((file, idx) => {
        uploadQueueRef.current.push({ id: newJobs[idx].id, file, chatId: targetChatId })
      })
      setUploadJobs((prev) => [...prev, ...newJobs])

      if (uploadWorkerActiveRef.current) return
      uploadWorkerActiveRef.current = true
      void (async () => {
        try {
          while (uploadQueueRef.current.length > 0) {
            const next = uploadQueueRef.current.shift()!
            setUploadJobs((prev) =>
              prev.map((j) => (j.id === next.id ? { ...j, status: 'processing' } : j)),
            )
            try {
              await uploadRagDocument(next.file, next.chatId)
              setDocsRefreshKey((k) => k + 1)
              setUploadJobs((prev) => prev.filter((j) => j.id !== next.id))
            } catch (err) {
              const msg = err instanceof Error ? err.message : 'Upload failed'
              setUploadJobs((prev) =>
                prev.map((j) => (j.id === next.id ? { ...j, status: 'error', error: msg } : j)),
              )
              setTimeout(() => {
                setUploadJobs((prev) => prev.filter((j) => j.id !== next.id))
              }, 6000)
            }
          }
        } finally {
          uploadWorkerActiveRef.current = false
        }
      })()
    },
    [currentId],
  )

  const activeUploadCount = useMemo(
    () => uploadJobs.filter((j) => j.status === 'queued' || j.status === 'processing').length,
    [uploadJobs],
  )

  // Automatically release a held prompt as soon as all queued uploads finish.
  useEffect(() => {
    if (activeUploadCount === 0 && heldSend && !streaming) {
      const queued = heldSend
      setHeldSend(null)
      void handleSend(queued.text, queued.attachments)
    }
  }, [activeUploadCount, heldSend, streaming, handleSend])

  const handleStop = useCallback(() => {
    abortRef.current?.abort()
  }, [])

  // One-shot speech synthesis for a given voice; returns a durable data URL
  // (survives re-renders, unlike a blob: URL which can be revoked/GC'd).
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
    const b64 = await blobToBase64(blob)
    return `data:audio/wav;base64,${b64}`
  }, [])

  // "Listen" plays the reply through the shared gapless player (so the floating
  // play/stop control is linked and rows get natural gaps) and also stores a
  // blob URL for a replayable Streamlit-style audio bar.
  const handleSpeak = useCallback(
    async (messageId: string, text: string) => {
      // Guard against double-clicks / overlapping Listen calls producing two
      // audios: only the most recent request is allowed to play.
      const reqId = ++speakReqRef.current
      setMessages((prev) =>
        prev.map((m) => (m.id === messageId ? { ...m, speaking: true, audioError: undefined } : m)),
      )
      // Stop any auto-speak (streaming voice mode) and any previous Listen audio.
      ttsPlayerRef.current?.stop()
      if (listenAudioRef.current) {
        listenAudioRef.current.pause()
        listenAudioRef.current.onended = null
        listenAudioRef.current.src = ''
        listenAudioRef.current = null
      }
      setTtsPaused(false)
      try {
        // Synthesize the whole reply to a single blob and play it in its own
        // <audio> element (does not enter streaming/voice mode).
        const url = await synthesizeBlob(settings.ttsVoice, text)
        // A newer Listen/Stop happened while we were synthesizing — drop this one.
        if (reqId !== speakReqRef.current) return
        // Another player may have started meanwhile; stop it before playing.
        const prev = listenAudioRef.current as HTMLAudioElement | null
        if (prev) {
          prev.pause()
          prev.onended = null
          listenAudioRef.current = null
        }
        setMessages((prev) =>
          prev.map((m) => (m.id === messageId ? { ...m, audioUrl: url, speaking: false } : m)),
        )
        const audio = new Audio(url)
        listenAudioRef.current = audio
        listenMsgRef.current = messageId
        audio.onended = () => {
          if (listenAudioRef.current === audio) {
            listenAudioRef.current = null
            listenMsgRef.current = null
            setSpeaking(null)
          }
        }
        await audio.play()
        // Show the floating play/pause/stop pill at the top-right for this playback.
        setSpeaking({ source: 'listen' })
      } catch {
        if (reqId !== speakReqRef.current) return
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

  // Regenerate a reply's audio overview using a different voice.
  const handleRespeak = useCallback(
    async (messageId: string, text: string, voice: string) => {
      setMessages((prev) => prev.map((m) => (m.id === messageId ? { ...m, speaking: true } : m)))
      try {
        const url = await synthesizeBlob(voice, text)
        setMessages((prev) =>
          prev.map((m) => (m.id === messageId ? { ...m, audioUrl: url, speaking: false } : m)),
        )
      } catch {
        setMessages((prev) => prev.map((m) => (m.id === messageId ? { ...m, speaking: false } : m)))
      }
    },
    [synthesizeBlob],
  )

  const onNewChat = useCallback(() => {
    abortRef.current?.abort()
    setSpeaking(null)
    ttsPlayerRef.current?.stop()
    const id = uid()
    setCurrentId(id)
    setMessages([])
    setLastCtxUsed(0)
    setLiveContent('')
    setLiveThinking('')
    setLiveSteps([])
    setLiveTrace([])
    setLiveImages([])
    setLiveWeather(null)
    setLivePlot(null)
    setLiveMath(null)
    setLiveCodeExecs([])
    setLivePlotCheck('')
    setLivePlan('')
    setLastCtxUsed(0)
    setConversationUrl(null, 'push')
  }, [])

  const openConversation = useCallback((id: string) => {
    abortRef.current?.abort()
    setSpeaking(null)
    ttsPlayerRef.current?.stop()
    const convo = loadConversations().find((c) => c.id === id)
    if (!convo) return
    setCurrentId(id)
    setMessages(convo.messages)
    setLiveContent('')
    setLiveThinking('')
    setLiveSteps([])
    setLiveTrace([])
    setLiveImages([])
    setLiveWeather(null)
    setLivePlot(null)
    setLiveMath(null)
    setLiveCodeExecs([])
    setLivePlotCheck('')
    setLivePlan('')
    setSidebarOpen(false)
    setConversationUrl(id, 'push')
  }, [])

  const deleteConversation = useCallback(
    (id: string) => {
      setConversations((prev) => {
        const next = prev.filter((c) => c.id !== id)
        saveConversations(next)
        return next
      })
      // Always navigate to a fresh new chat window when deleting a chat.
      onNewChat()
    },
    [onNewChat],
  )

  // Aggregate references from assistant messages (most recent first).
  const refs = useMemo(() => {
    const sources = new Map<string, Source>()
    const steps: string[] = []
    for (let i = messages.length - 1; i >= 0; i--) {
      const m = messages[i]
      if (m.role !== 'assistant') continue
      for (const s of m.sources ?? []) {
        if (s.url && !sources.has(s.url)) sources.set(s.url, s)
      }
      for (const st of m.steps ?? []) steps.push(st)
    }
    return { sources: [...sources.values()], steps }
  }, [messages])

  const requestLocation = useCallback(() => {
    if (!navigator.geolocation) {
      alert('Geolocation is not available in this browser.')
      return
    }
    setLocating(true)
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const { latitude, longitude } = pos.coords
        setLocation(`Latitude ${latitude.toFixed(4)}, Longitude ${longitude.toFixed(4)}`)
        setLocating(false)
      },
      () => {
        setLocating(false)
        alert(
          'Location permission was denied or unavailable. Tip: browsers only allow location on https:// or localhost.',
        )
      },
      { timeout: 10000 },
    )
  }, [])

  const liveMessage: UIMessage | null = streaming
    ? {
        id: 'live',
        role: 'assistant',
        content: liveContent,
        thinking: liveThinking,
        steps: liveSteps,
        trace: liveTrace.length ? liveTrace : undefined,
        images: liveImages.length ? liveImages : undefined,
        weather: liveWeather ?? undefined,
        plot: livePlot ?? undefined,
        math: liveMath ?? undefined,
        codeExecs: liveCodeExecs.length ? liveCodeExecs : undefined,
        plotCheck: livePlotCheck || undefined,
        plan: livePlan || undefined,
      }
    : null

  const voiceOptions = useMemo(() => {
    const v: { value: string; label: string }[] = [
      { value: 'af_heart', label: 'Heart' },
      { value: 'af_bella', label: 'Bella' },
      { value: 'af_nova', label: 'Nova' },
      { value: 'af_sky', label: 'Sky' },
    ]
    if (settings.enableVertex) {
      v.push({ value: 'Aoede', label: 'Aoede' }, { value: 'Kore', label: 'Kore' })
    }
    return v
  }, [settings.enableVertex])

  const maxWidth = settings.chatLayout === 'compact' ? 'max-w-3xl' : 'max-w-6xl'

  return (
    <div className="flex h-screen overflow-hidden">
      {/* background glow */}
      <div
        className="pointer-events-none fixed inset-0 -z-10"
        style={{
          background:
            'radial-gradient(ellipse 60% 52% at 50% 56%, var(--glow) 0%, color-mix(in srgb, var(--glow) 45%, transparent) 40%, transparent 72%)',
        }}
      />
      <ChatsPanel
        open={chatsOpen}
        onOpen={() => setChatsOpenPersist(true)}
        onClose={() => setChatsOpenPersist(false)}
        conversations={conversations}
        currentId={currentId}
        onOpenConversation={openConversation}
        onDeleteConversation={deleteConversation}
        onRenameConversation={renameConversation}
        onNewChat={onNewChat}
        onOpenSettings={() => setSidebarOpen(true)}
      />
      <Sidebar
        settings={settings}
        update={update}
        thinkingSupported={thinkingSupported}
        capabilities={capabilities}
        onNewChat={onNewChat}
        onTestVoice={handleTestVoice}
        testingVoice={testingVoice}
        onUnloadAll={async () => {
          await unloadAllModels()
        }}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <div className="flex h-full min-w-0 flex-1 flex-col">
        {/* Floating top controls (no header bar) */}
        <div className="pointer-events-none sticky top-0 z-20">
          <div className="flex items-center justify-between px-3 py-2.5">
            <div className="pointer-events-auto flex items-center gap-1.5">
              {!chatsOpen && (
                <button
                  onClick={() => setChatsOpenPersist(true)}
                  className="lg:hidden flex items-center gap-1.5 rounded-full border border-line bg-surface/90 px-3 py-1.5 text-[0.88rem] font-medium text-soft shadow-sm hover:bg-surfacehover transition-colors"
                  title="Show chats"
                >
                  <Menu size={16} />
                  Chats
                </button>
              )}
            </div>
            <div className="pointer-events-auto flex items-center gap-1.5">
              {backendDown && (
                <span className="flex items-center gap-1 text-[0.8rem] text-red-400/80">
                  <WifiOff size={12} /> offline
                </span>
              )}
              <button
                onClick={() => {
                  setRefsTab('documents')
                  setRefsOpen((v) => !v)
                }}
                className="rounded-full border border-line bg-surface/90 p-2 text-muted shadow-sm backdrop-blur hover:bg-surfacehover hover:text-app transition-colors"
                title="Attachments & References"
              >
                <FileText size={16} />
              </button>
              <button
                onClick={toggleTheme}
                className="rounded-full border border-line bg-surface/90 p-2 text-muted shadow-sm backdrop-blur hover:bg-surfacehover hover:text-app transition-colors"
                title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              >
                {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
              </button>
            </div>
          </div>
        </div>

        {/* Gemini-style floating play/pause + stop control while speaking (below header, safe margin) */}
        {speaking && (
          <div className="fixed right-4 top-20 z-50 flex items-center gap-1 rounded-full border border-line bg-surface/95 px-1.5 py-1 shadow-lg shadow-black/30 backdrop-blur-xl animate-fade-up">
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
        <main ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto">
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
                    voices={voiceOptions}
                    currentVoice={settings.ttsVoice}
                    onRespeak={handleRespeak}
                    onShowSources={() => {
                      setRefsTab('references')
                      setRefsOpen(true)
                    }}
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
        <div className="shrink-0 pt-2" style={{ background: 'linear-gradient(to top, var(--app-bg) 30%, color-mix(in srgb, var(--app-bg) 92%, transparent))' }}>
          <Composer
            onSend={handleSend}
            disabled={!settings.model}
            streaming={streaming}
            onStop={handleStop}
            models={displayedModels}
            model={settings.model}
            onSelectModel={(m) => update('model', m)}
            location={location}
            locating={locating}
            onUseLocation={requestLocation}
            webSearch={settings.webSearch}
            onToggleWebSearch={(v) => update('webSearch', v)}
            thinkingEnabled={settings.thinkingEnabled}
            thinkingSupported={thinkingSupported}
            onToggleThinking={(v) => update('thinkingEnabled', v)}
            autoSpeak={settings.ttsEnabled}
            onToggleAutoSpeak={(v) => update('ttsEnabled', v)}
            contextWindow={settings.contextWindow}
            ctxUsed={lastCtxUsed}
            chatId={currentId}
            onOpenLibrary={() => setLibraryOpen(true)}
            onEnqueueUploads={enqueueUploads}
            activeUploadCount={activeUploadCount}
            heldPromptText={heldSend?.text ?? null}
            onCancelHeldPrompt={() => setHeldSend(null)}
            onDocumentUploaded={() => {
              setDocsRefreshKey((k) => k + 1)
              setRefsTab('documents')
              setRefsOpen(true)
            }}
          />
        </div>
      </div>

      <ReferencesDrawer
        open={refsOpen}
        onClose={() => setRefsOpen(false)}
        sources={refs.sources}
        steps={refs.steps}
        chatId={currentId}
        tab={refsTab}
        onTabChange={setRefsTab}
        docsRefreshKey={docsRefreshKey}
        onOpenLibrary={() => setLibraryOpen(true)}
        onEnqueueUploads={enqueueUploads}
        uploadJobs={uploadJobs}
      />

      <LibraryModal
        open={libraryOpen}
        onClose={() => setLibraryOpen(false)}
        chatId={currentId}
        docsRefreshKey={docsRefreshKey}
        onEnqueueUploads={enqueueUploads}
        onChanged={() => {
          setDocsRefreshKey((k) => k + 1)
        }}
      />
    </div>
  )
}

function cnContainer(maxWidth: string) {
  const pad = maxWidth === 'max-w-3xl' ? 'px-4' : 'px-6 lg:px-8'
  return `mx-auto w-full ${maxWidth} ${pad}`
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
          ? `Chatting with ${model}. Search and DeepThink are on — toggle them below or open settings for more.`
          : 'Select a model in settings to get started.'}
      </p>
    </div>
  )
}
