import type {
  CapabilitiesResponse,
  ChatChunk,
  ChatRequest,
  ContextWindow,
  ModelsResponse,
  SpeechProvider,
  SpeechStreamItem,
  ThinkingOptionsResponse,
} from './types'

// Same-origin in dev via Vite proxy (/api -> backend). Override with VITE_BACKEND_URL.
export const API_BASE = (import.meta.env.VITE_BACKEND_URL as string | undefined)?.replace(/\/$/, '') ?? '/api'

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body?.detail ?? detail
    } catch {
      /* ignore */
    }
    throw new Error(detail || `Request failed (${res.status})`)
  }
  return res.json() as Promise<T>
}

export async function fetchModels(): Promise<ModelsResponse> {
  return json<ModelsResponse>(await fetch(`${API_BASE}/models`))
}


export async function fetchCapabilities(model: string): Promise<CapabilitiesResponse> {
  return json<CapabilitiesResponse>(
    await fetch(`${API_BASE}/models/capabilities`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model }),
    }),
  )
}

export async function fetchThinkingOptions(model: string): Promise<ThinkingOptionsResponse> {
  return json<ThinkingOptionsResponse>(
    await fetch(`${API_BASE}/models/thinking-options`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model }),
    }),
  )
}

export async function unloadModel(model: string): Promise<void> {
  await fetch(`${API_BASE}/models/unload`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model }),
  })
}

export async function unloadAllModels(): Promise<string[]> {
  const data = await json<{ models: string[] }>(await fetch(`${API_BASE}/models/unload-all`, { method: 'POST' }))
  return data.models ?? []
}

/**
 * Ask the model for a short conversation title from a snippet of the chat.
 * Returns a trimmed single-line title or '' on failure.
 */
export async function summarizeTitle(model: string, transcript: string, contextWindow: number | string = 32768): Promise<string> {
  const req = {
    model,
    messages: [
      {
        role: 'user' as const,
        content:
          'Summarize this chat in a title of 4 words. ' +
          'Reply with ONLY the title, no quotes or punctuation at the end.\n\n' +
          transcript.slice(0, 2000),
        images: [],
      },
    ],
    temperature: 0.2,
    context_window: contextWindow as ContextWindow,
    think: false,
    web_search: false,
    deep_research: false,
    search_provider: 'ddg' as const,
    tavily_api_key: null,
    system_prompt: 'You generate very short chat titles of 4 words.',
  }
  try {
    let text = ''
    await streamChat(req, (chunk) => {
      if ('message' in chunk && chunk.message.content) text += chunk.message.content
    })
    const cleaned = text
      .replace(/["'`\n]/g, ' ')
      .replace(/[.;:,]+$/g, '')
      .replace(/\s+/g, ' ')
      .trim()
    // Hard cap at 3 words regardless of what the model returned.
    return cleaned.split(' ').filter(Boolean).slice(0, 3).join(' ').slice(0, 60)
  } catch {
    return ''
  }
}

export async function transcribeAudio(audioB64: string): Promise<string> {
  const data = await json<{ text: string }>(
    await fetch(`${API_BASE}/transcribe`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ audio_b64: audioB64 }),
    }),
  )
  return data.text ?? ''
}

/**
 * Stream POST /chat as NDJSON. Calls `onChunk` for every parsed line.
 * Resolves when the stream ends. Rejects on network failure or non-200.
 */
export async function streamChat(
  request: ChatRequest,
  onChunk: (chunk: ChatChunk) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
    signal,
  })
  if (!res.ok || !res.body) {
    let detail = `Request failed (${res.status})`
    try {
      const body = await res.json()
      detail = body?.detail ?? detail
    } catch {
      /* ignore */
    }
    throw new Error(detail)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let idx: number
    while ((idx = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, idx).trim()
      buffer = buffer.slice(idx + 1)
      if (!line) continue
      try {
        onChunk(JSON.parse(line) as ChatChunk)
      } catch {
        /* skip malformed line */
      }
    }
  }
  const tail = buffer.trim()
  if (tail) {
    try {
      onChunk(JSON.parse(tail) as ChatChunk)
    } catch {
      /* ignore */
    }
  }
}

export interface SpeechStreamHandlers {
  onAudio: (base64: string) => void
  onError?: (message: string) => void
}

/**
 * Streaming TTS helper. Starts reading GET /speech/stream/{id} and returns a
 * controller to enqueue text chunks and close the stream.
 */
export function createSpeechStream(
  streamId: string,
  handlers: SpeechStreamHandlers,
  signal?: AbortSignal,
  model = 'gemini-2.5-flash-preview-tts',
): {
  enqueue: (text: string, done?: boolean, voice?: string, provider?: SpeechProvider) => Promise<void>
  close: () => void
} {
  // Fire-and-forget reader over the NDJSON audio stream.
  void (async () => {
    try {
      const res = await fetch(`${API_BASE}/speech/stream/${encodeURIComponent(streamId)}`, { signal })
      if (!res.ok || !res.body) return
      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        let idx: number
        while ((idx = buffer.indexOf('\n')) >= 0) {
          const line = buffer.slice(0, idx).trim()
          buffer = buffer.slice(idx + 1)
          if (!line) continue
          try {
            const item = JSON.parse(line) as SpeechStreamItem
            if (item.error) handlers.onError?.(item.error)
            else if (item.audio_b64) handlers.onAudio(item.audio_b64)
          } catch {
            /* ignore */
          }
        }
      }
    } catch {
      /* aborted or network error */
    }
  })()

  return {
    enqueue: async (text, done = false, voice = 'af_bella', provider: SpeechProvider = 'kokoro') => {
      await fetch(`${API_BASE}/speech/enqueue`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ stream_id: streamId, text, done, model, voice, provider }),
      })
    },
    close: () => {
      /* caller should enqueue done:true; kept for symmetry */
    },
  }
}

// ---- RAG (local documents) ----

export interface RagDocument {
  id: string
  name: string
  kind: string
  char_count: number
  page_count: number | null
  chunks?: number
  size_bytes?: number
  created_at?: string
  deduplicated?: boolean
}

export interface RagDocumentsResponse {
  documents: RagDocument[]
  library: RagDocument[]
  total_bytes?: number
  max_bytes?: number
}

export async function fetchRagDocuments(chatId?: string | null): Promise<RagDocumentsResponse> {
  const qs = chatId ? `?chat_id=${encodeURIComponent(chatId)}` : ''
  return json<RagDocumentsResponse>(await fetch(`${API_BASE}/rag/documents${qs}`))
}

export async function uploadRagDocument(file: File, chatId?: string | null): Promise<RagDocument> {
  const form = new FormData()
  form.append('file', file)
  if (chatId) form.append('chat_id', chatId)
  return json<RagDocument>(await fetch(`${API_BASE}/rag/upload`, { method: 'POST', body: form }))
}

export async function attachRagDocument(chatId: string, documentId: string): Promise<void> {
  const qs = `?chat_id=${encodeURIComponent(chatId)}&document_id=${encodeURIComponent(documentId)}`
  await json<{ ok: boolean }>(await fetch(`${API_BASE}/rag/attach${qs}`, { method: 'POST' }))
}

export async function detachRagDocument(chatId: string, documentId: string): Promise<void> {
  const qs = `?chat_id=${encodeURIComponent(chatId)}&document_id=${encodeURIComponent(documentId)}`
  await json<{ ok: boolean }>(await fetch(`${API_BASE}/rag/detach${qs}`, { method: 'DELETE' }))
}

export interface RagDocumentDetail extends RagDocument {
  text: string
}

export async function fetchRagDocument(id: string): Promise<RagDocumentDetail> {
  return json<RagDocumentDetail>(await fetch(`${API_BASE}/rag/documents/${encodeURIComponent(id)}`))
}

export async function deleteRagDocument(id: string): Promise<void> {
  await json<{ ok: boolean }>(await fetch(`${API_BASE}/rag/documents/${id}`, { method: 'DELETE' }))
}
