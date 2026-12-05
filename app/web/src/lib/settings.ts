import type { ContextWindow, SearchProvider } from './types'

export interface Settings {
  model: string
  systemPrompt: string
  temperature: number
  contextWindow: ContextWindow
  thinkingEnabled: boolean
  thinkLevel: string
  webSearch: boolean
  deepResearch: boolean
  searchProvider: SearchProvider
  tavilyApiKey: string
  chatLayout: 'compact' | 'wide'
  ttsEnabled: boolean
  ttsVoice: string
  // Advanced gates
  showAllModels: boolean
  enableTavily: boolean
  enableVertex: boolean
  enableCloudModels: boolean
}

export const CTX_OPTIONS: ContextWindow[] = [4096, 8192, 12288, 14336, 16384, 32768, 65536, 131072]

export const PREFERRED_MODEL = 'qwen35-9b-128k-iq4xs:latest'
export const FALLBACK_MODEL = 'gemma4:e4b'

export const HIDDEN_SUFFIXES = ['-32k', '-48k', '-64k', '-128k', '-gpu', 'embedding']

export const KOKORO_VOICES: Record<string, string> = {
  af_heart: 'Heart (Warm female — Local Kokoro)',
  af_bella: 'Bella (Natural female — Local Kokoro)',
  af_nova: 'Nova (Clear female — Local Kokoro)',
  af_sky: 'Sky (Bright female — Local Kokoro)',
  ollama: 'Local Ollama (lfm3-omni)',
}

export const VERTEX_VOICES: Record<string, string> = {
  Aoede: 'Aoede (Warm female — Gemini TTS)',
  Kore: 'Kore (Clear female — Gemini TTS)',
  Leda: 'Leda (Expressive female — Gemini TTS)',
  Zephyr: 'Zephyr (Friendly female — Gemini TTS)',
}

export const SEARCH_PROVIDER_LABELS: Record<SearchProvider, string> = {
  ddg: 'DuckDuckGo (no API key)',
  tavily: 'Tavily (DuckDuckGo fallback)',
  vertex: 'Google Vertex AI (DuckDuckGo fallback)',
}

export const DEFAULT_SETTINGS: Settings = {
  model: '',
  systemPrompt: 'You are a helpful assistant.',
  temperature: 0.7,
  contextWindow: 16384,
  thinkingEnabled: true,
  thinkLevel: 'low',
  webSearch: true,
  deepResearch: false,
  searchProvider: 'ddg',
  tavilyApiKey: '',
  chatLayout: 'wide',
  ttsEnabled: false,
  ttsVoice: 'af_heart',
  showAllModels: false,
  enableTavily: false,
  enableVertex: false,
  enableCloudModels: false,
}

export function isCloudModel(model: string): boolean {
  return model.startsWith('vertex:') || model.startsWith('aistudio:')
}

export function visibleModels(all: string[], showAll: boolean): string[] {
  if (showAll) return all
  const filtered = all.filter(
    (m) => m.toLowerCase().includes('iq4xs') || !HIDDEN_SUFFIXES.some((s) => m.toLowerCase().includes(s)),
  )
  return filtered.length ? filtered : all
}

export function pickDefaultModel(models: string[]): string {
  if (models.includes(PREFERRED_MODEL)) return PREFERRED_MODEL
  if (models.includes(FALLBACK_MODEL)) return FALLBACK_MODEL
  return models[0] ?? ''
}
