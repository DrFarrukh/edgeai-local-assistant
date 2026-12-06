// Shared types mirroring the FastAPI backend contract (app/backend/schemas.py + main.py).

export type Role = 'user' | 'assistant' | 'system'

export interface Source {
  title: string
  url: string
  snippet: string
}

export interface ChatMessage {
  role: Role
  content: string
  images: string[]
  // Client-only replay metadata (not part of the wire schema; ignored by pydantic).
  media?: ChatMedia[]
}

export interface ChatMedia {
  kind: 'image' | 'audio'
  name: string
  data: string // base64
}

export type ContextWindow =
  | 4096
  | 8192
  | 12288
  | 14336
  | 16384
  | 32768
  | 65536
  | 131072

export type SearchProvider = 'tavily' | 'vertex' | 'ddg'
export type ThinkLevel = boolean | string

export interface ChatRequest {
  model: string
  messages: ChatMessage[]
  temperature: number
  context_window: ContextWindow
  think: ThinkLevel
  web_search: boolean
  deep_research: boolean
  search_provider: SearchProvider
  tavily_api_key: string | null
  system_prompt: string | null
  force_cpu?: boolean
  conversation_id?: string | null
}

// ---- NDJSON chunk shapes from POST /chat ----
export interface SearchStatusChunk {
  search_status: string
}
export interface SearchResultsChunk {
  search_results: Source[]
}
export interface SearchImagesChunk {
  search_images: ImageResult[]
}
export interface ImageResult {
  url: string
  alt: string
  source: string
  credit?: string
}

export interface WeatherHour {
  time: string
  temp: number | null
  group: string // clear | partly | cloudy | fog | drizzle | rain | snow | sleet | thunder
  precip: number | null
}
export interface WeatherData {
  place: string
  region: string
  country: string
  temp: number | null
  high: number
  low: number
  condition: string
  group: string
  humidity: number
  wind: number
  precip_now: number | null
  hourly: WeatherHour[]
  attribution: string
}
export interface WeatherChunk {
  weather: WeatherData
}
export interface PlotChunk {
  // A Plotly figure spec (data + layout) produced by the backend.
  plot: { data: unknown[]; layout?: Record<string, unknown> }
}
export interface MathResult {
  latex: string[]
  plain?: string
}
export interface MathChunk {
  math: MathResult
}
export interface PlotCheckChunk {
  plot_check: string
}
export interface CodeExecItem {
  id: string
  status: 'running' | 'ok' | 'error'
  code: string
  output?: string
  error?: string
}
export interface CodeExecChunk {
  code_exec: CodeExecItem
}
export interface CtxUsedChunk {
  ctx_used: number
}
export interface PlanChunk {
  plan: string
}
export interface SearchErrorChunk {
  search_error: string
}
export interface ErrorChunk {
  error: string
}
export interface MessageChunk {
  message: {
    role?: string
    content?: string
    thinking?: string
    tool_calls?: unknown[]
  }
  replace_content?: boolean
  done?: boolean
  total_duration?: number
  load_duration?: number
  prompt_eval_count?: number
  prompt_eval_duration?: number
  eval_count?: number
  eval_duration?: number
}

export type ChatChunk =
  | SearchStatusChunk
  | SearchResultsChunk
  | SearchImagesChunk
  | WeatherChunk
  | PlotChunk
  | MathChunk
  | PlotCheckChunk
  | CodeExecChunk
  | CtxUsedChunk
  | PlanChunk
  | SearchErrorChunk
  | ErrorChunk
  | MessageChunk

export interface GenerationStats {
  totalDurationSec: number
  evalCount: number
  tokensPerSec: number
  contextUsed: number
}

// ---- Model endpoints ----
export interface ModelsResponse {
  models: string[]
}
export interface CapabilitiesResponse {
  capabilities: string[]
}
export interface ThinkingOptionsResponse {
  values: ThinkLevel[]
  default: ThinkLevel
}

export type SpeechProvider = 'kokoro' | 'vertex' | 'ollama'

export interface SpeechStreamItem {
  audio_b64?: string
  error?: string
}

export interface UploadJob {
  id: string
  name: string
  status: 'queued' | 'processing' | 'done' | 'error'
  error?: string
}
