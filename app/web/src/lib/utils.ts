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
 *
 * Speech-aware: avoids treating list markers ("1.", "-", "*") or abbreviations
 * as sentence ends, ignores headings, and only emits chunks that contain real
 * words. This prevents the "speak a couple words then restart" stutter when
 * markdown streams in token by token.
 */
export function popCompleteSentences(buffer: string): { ready: string[]; rest: string } {
  const ready: string[] = []
  let rest = buffer

  const emit = (raw: string) => {
    // Strip leading list/heading markers so TTS never reads "1." or "#".
    let text = raw
      .replace(/^\s{0,3}#{1,6}\s*/, '') // heading
      .replace(/^\s*(?:[-*+]|\d+[.)])\s+/, '') // bullet or "1." / "1)"
      .replace(/[*_`~#|>]+/g, '') // markdown marks
      .replace(/\s+/g, ' ')
      .trim()
    // Require real words and a minimum length to be worth speaking.
    const words = text.match(/[\p{L}\p{N}]+/gu)?.length ?? 0
    if (words >= 2 && /[\p{L}]/u.test(text)) ready.push(text)
  }

  // A real sentence boundary: . ! ? followed by whitespace, and the next
  // character is NOT a lowercase letter/digit (avoids "1. Ancient" and "e.g.").
  // Newlines also end a chunk, but only when we already have real text.
  const boundary = /(?<=[.!?])\s+(?=[^\s a-z0-9])|\n+/g

  while (true) {
    boundary.lastIndex = 0
    const match = boundary.exec(rest)
    if (!match) break
    const head = rest.slice(0, match.index)
    const tail = rest.slice(match.index + match[0].length)
    const words = head.match(/[\p{L}\p{N}]+/gu)?.length ?? 0
    // Wait for more text if this chunk is too small to be a sentence.
    if (words < 3 && !/[.!?]\s*$/.test(head)) break
    emit(head)
    rest = tail
  }
  return { ready, rest }
}

/**
 * Convert markdown to plain prose suitable for one-shot TTS. Removes tables,
 * horizontal rules, headings, formatting and citation markers so the text
 * never contains symbols (pipes, dashes) that make synthesis fail or go silent.
 */
export function stripMarkdownForSpeech(md: string): string {
  let text = md || ''
  text = text.replace(/```[\s\S]*?```/g, ' ') // fenced code
  text = text.replace(/`([^`]*)`/g, '$1') // inline code
  text = text.replace(/!\[[^\]]*\]\([^)]*\)/g, ' ') // images
  text = text.replace(/\[([^\]]+)\]\([^)]*\)/g, '$1') // links
  text = text.replace(/\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]/g, '') // citations [1] / [1, 2] / [1-3]
  text = text.replace(/\[\s*\d[\d,\s–-]*\]/g, '') // leftover numeric brackets
  text = text.replace(/【[^】]*】/g, '') // fullwidth citations
  // Drop table separator rows and any line that is mostly pipes/dashes.
  text = text
    .split('\n')
    .filter((line) => !/^\s*\|?[\s:|-]*\|[\s:|-]*$/.test(line))
    .filter((line) => !/^\s*[-*_]{3,}\s*$/.test(line))
    .map((line) => line.replace(/\|/g, ' '))
    .join('\n')
  text = text.replace(/^\s{0,3}#{1,6}\s+/gm, '') // headings
  text = text.replace(/^\s*(?:[-*+]|\d+[.)])\s+/gm, '') // list markers
  text = text.replace(/[*_~>]/g, '') // emphasis / blockquote marks
  text = text.replace(/[ \t]+/g, ' ').replace(/\s*\n\s*/g, ' ').trim()
  return text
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
