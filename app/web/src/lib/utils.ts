import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

const AUDIO_EXT = new Set(['wav', 'mp3', 'm4a', 'ogg', 'flac', 'aac', 'opus', 'webm'])
export const AUDIO_MIME = AUDIO_EXT

export function isAudioFile(file: File): boolean {
  if (file.type.startsWith('audio')) return true
  if (file.type.startsWith('image')) return false
  const ext = file.name.split('.').pop()?.toLowerCase() ?? ''
  return AUDIO_EXT.has(ext)
}

export function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const result = String(reader.result ?? '')
      const comma = result.indexOf(',')
      resolve(comma >= 0 ? result.slice(comma + 1) : result)
    }
    reader.onerror = () => reject(reader.error ?? new Error('Could not read file'))
    reader.readAsDataURL(file)
  })
}

export function base64ToDataUrl(b64: string, mime = 'audio/wav'): string {
  return `data:${mime};base64,${b64}`
}

/**
 * Split buffered text into ready-to-speak sentences.
 * Mirrors the Streamlit frontend: split after . ! ? followed by whitespace,
 * or on newlines; keep fragments < 12 chars without terminal punctuation.
 */
export function popCompleteSentences(buffer: string): { ready: string[]; rest: string } {
  const ready: string[] = []
  let rest = buffer
  const re = /(?<=[.!?])\s+|\n+/g
  while (true) {
    re.lastIndex = 0
    const match = re.exec(rest)
    if (!match) break
    const head = rest.slice(0, match.index).trim()
    const tail = rest.slice(match.index + match[0].length)
    if (head.length < 12 && !/[.!?]$/.test(head)) break
    if (head) ready.push(head)
    rest = tail
  }
  return { ready, rest }
}

export function voiceToProvider(voice: string): 'ollama' | 'kokoro' | 'vertex' {
  if (voice === 'ollama') return 'ollama'
  if (voice.startsWith('af_')) return 'kokoro'
  return 'vertex'
}

export function formatNumber(n: number): string {
  return n.toLocaleString('en-US')
}

export function formatStats(
  stats: { totalDurationSec: number; evalCount: number; tokensPerSec: number; contextUsed: number },
  ctxTotal: number,
): string {
  const pct = ctxTotal ? (stats.contextUsed / ctxTotal) * 100 : 0
  return (
    `Generation: ${stats.totalDurationSec.toFixed(2)}s · Tokens: ${stats.evalCount} · ` +
    `Speed: ${stats.tokensPerSec.toFixed(2)} tokens/s · ` +
    `Context: ${formatNumber(stats.contextUsed)} / ${formatNumber(ctxTotal)} (${pct.toFixed(1)}%)`
  )
}

export function uid(): string {
  return crypto.randomUUID().replace(/-/g, '')
}
