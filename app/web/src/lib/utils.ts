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
  text = tablesToProse(text) // tables -> natural sentences
  // Drop remaining separator rows / horizontal rules.
  text = text
    .split('\n')
    .filter((line) => !/^\s*\|?[\s:|-]*\|[\s:|-]*$/.test(line))
    .filter((line) => !/^\s*[-*_]{3,}\s*$/.test(line))
    .map((line) => line.replace(/\|/g, ' '))
    .join('\n')
  // Headings become their own sentence so TTS pauses before the body text.
  text = text.replace(/^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$/gm, (_m, h) => `${String(h).replace(/[*_`]/g, '')}.`)
  text = text.replace(/^\s*(?:[-*+]|\d+[.)])\s+/gm, '') // list markers
  text = text.replace(/[*_~>]/g, '') // emphasis / blockquote marks
  text = parensToClauses(text) // "(brain waves)" -> ", which are brain waves"
  // Collapse spaces but keep newlines so the speaker can split rows/sections.
  text = text.replace(/[ \t]+/g, ' ').replace(/ *\n */g, '\n').replace(/\n{2,}/g, '\n').trim()
  text = text.replace(/ +([.!?;:])/g, '$1') // no space before punctuation
  text = stripEmoji(text)
  text = spellAcronyms(text)
  return text
}

const PLURAL_HINT = /(?:[a-z]{2,}s|waves|signals|values|results|cells|nerves|muscles|electrodes)\b\.?$/i
const ADVERB_RE = /^[a-z]+ly$/

/**
 * Turn parenthetical asides into natural spoken clauses so TTS doesn't stumble
 * over brackets:
 *   "the brain (brain waves)"        -> "the brain, which are brain waves"
 *   "cortex (the brain)"             -> "cortex, which is the brain"
 *   "seizures (e.g., epilepsy)"      -> "seizures, for example, epilepsy"
 *   "X (i.e., Y)"                    -> "X, that is, Y"
 *   "sensors (electrodes) are …"     -> "sensors, which are electrodes, are …"
 * Plurality ("is"/"are") follows the parenthetical content; a single adverb
 * ("(roughly)") is set off with commas.
 */
export function parensToClauses(text: string): string {
  return text.replace(/(\s*)\(([^()]{1,120})\)(\s*)(\S*)/g, (
    _m,
    _pre: string,
    innerRaw: string,
    post: string,
    following: string,
  ) => {
    const inner = innerRaw.trim()
    if (!inner) return ' '
    // "for example," / "that is," / "also known as"
    let lead = ''
    let rest = inner
    if (/^(?:e\.g\.|eg\.?)\s*,?\s*/i.test(inner)) {
      lead = 'for example, '
      rest = inner.replace(/^(?:e\.g\.|eg\.?)\s*,?\s*/i, '')
    } else if (/^(?:i\.e\.|ie\.?)\s*,?\s*/i.test(inner)) {
      lead = 'that is, '
      rest = inner.replace(/^(?:i\.e\.|ie\.?)\s*,?\s*/i, '')
    } else if (/^(?:aka|a\.k\.a\.|also known as|also called)\b\s*/i.test(inner)) {
      lead = 'also known as '
      rest = inner.replace(/^(?:aka|a\.k\.a\.|also known as|also called)\b\s*/i, '')
    }
    // A lone adverb like "(roughly)" is set off with commas.
    if (!lead && ADVERB_RE.test(inner)) return `, ${inner},${post || ' '}${following}`
    // Choose is/are from the parenthetical content's plurality.
    const plural = PLURAL_HINT.test(rest)
    const clause = lead ? `, ${lead}${rest}` : `, which ${plural ? 'are' : 'is'} ${rest}`
    // Close with a comma when the next token continues the same sentence.
    const continues = following !== '' && !/^[.!?;:,)]/.test(following)
    return `${clause}${continues ? ',' : ''}${post || ' '}${following}`
  })
}

// Acronyms that should be spoken as a word, not spelled out letter-by-letter.
const PRONOUNCED_ACRONYMS = new Set([
  'NASA', 'SCUBA', 'RADAR', 'LASER', 'NATO', 'UNESCO', 'OPEC', 'FIFA', 'UEFA',
  'SIM', 'RAM', 'ROM', 'BLOB', 'GPU', 'CPU', 'URL', 'HTTP', 'HTTPS', 'API', 'SQL',
])

/**
 * Make TTS spell short all-caps acronyms (EEG, EMG, MRI, DNA, USA…) letter by
 * letter instead of reading them as a word ("eeg", "usa"). Inserts thin spaces
 * between the letters, which both Kokoro and Gemini TTS read as individual
 * letters. Length 2–5, not in the pronounced-as-word allowlist.
 */
function spellAcronyms(text: string): string {
  return text.replace(/\b[A-Z]{2,5}\b/g, (m) => {
    if (PRONOUNCED_ACRONYMS.has(m)) return m
    // Spell it: put a space between each letter so TTS says "E E G", not "eeg".
    return m.split('').join(' ')
  })
}

const SEP_RE = /^\s*\|?[\s:|-]*\|[\s:|-]*$/

function splitRow(line: string): string[] {
  let l = line.trim()
  if (l.startsWith('|')) l = l.slice(1)
  if (l.endsWith('|')) l = l.slice(0, -1)
  return l.split('|').map((c) => c.trim())
}

function cleanCell(s: string): string {
  return stripEmoji(
    s
      .replace(/\[[^\]]*\]/g, '')
      .replace(/[`*_~]+/g, '')
      .replace(/\s+/g, ' ')
      .trim()
      .replace(/^[ .,;:]+|[ .,;:]+$/g, ''),
  )
}

/** Remove emojis / pictographs / variation selectors so TTS never reads them or goes silent. */
function stripEmoji(s: string): string {
  return s
    .replace(/[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{2190}-\u{21FF}\u{2300}-\u{23FF}\u{FE00}-\u{FE0F}\u{200D}]/gu, '')
    .replace(/\s+/g, ' ')
    .trim()
}

/** Turn a verbose table header into a short spoken name.
 *  "🍠 EEG (Electroencephalography)" -> "EEG"; "Primary Goal" -> "Primary goal". */
function shortHeader(h: string): string {
  let s = cleanCell(h)
  // Drop a trailing parenthetical expansion: "EEG (Electroencephalography)" -> "EEG".
  s = s.replace(/\s*\([^)]*\)\s*/g, ' ').trim()
  // Keep it short: first up-to-3 words is plenty for a spoken label.
  const words = s.split(' ').filter(Boolean)
  if (words.length > 3) s = words.slice(0, 3).join(' ')
  // Sentence-case-ish: lowercase if it's a normal phrase, but keep acronyms (EEG, EMG).
  if (s && !/^[A-Z0-9]{2,}/.test(s)) s = s.charAt(0).toLowerCase() + s.slice(1)
  return s
}

/** Convert markdown tables into natural spoken sentences, one per row.
 *  Comparison tables are read like: "What it measures. For EEG: … . For EMG: … ." */
export function tablesToProse(text: string): string {
  const lines = text.split('\n')
  const out: string[] = []
  let i = 0
  let announced = false
  while (i < lines.length) {
    const line = lines[i]
    const next = lines[i + 1] ?? ''
    if (line.includes('|') && SEP_RE.test(next) && next.includes('-')) {
      const rawHeaders = splitRow(line)
      const heads = rawHeaders.map(shortHeader)
      const dataHeads = heads.slice(1).filter(Boolean)
      // Announce the comparison once so each row can use short column names.
      if (!announced && dataHeads.length >= 2) {
        out.push(`Comparing ${dataHeads[0]} and ${dataHeads[1]}.`)
        announced = true
      }
      i += 2
      while (i < lines.length && lines[i].includes('|') && !SEP_RE.test(lines[i])) {
        const cells = splitRow(lines[i])
        if (cells.some((c) => c)) {
          const vals = cells.map(cleanCell)
          while (vals.length < heads.length) vals.push('')
          const label = vals[0]
          // Build "<label>. For <head1>: <v1>. For <head2>: <v2>." sentences.
          const parts: string[] = []
          for (let k = 1; k < heads.length; k++) {
            const value = (vals[k] ?? '').replace(/"/g, '').trim()
            if (!value) continue
            const head = heads[k]
            parts.push(head ? `For ${head}: ${value}.` : `${value}.`)
          }
          if (parts.length) {
            out.push(label ? `${label}. ${parts.join(' ')}` : parts.join(' '))
          } else if (label) {
            out.push(`${label}.`)
          }
        }
        i += 1
      }
      continue
    }
    out.push(line)
    i += 1
  }
  return out.join('\n')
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

/** Encode mono Float32 PCM samples into a 16-bit WAV Blob. */
export function float32ToWav(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const view = new DataView(buffer)
  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i))
  }
  writeStr(0, 'RIFF')
  view.setUint32(4, 36 + samples.length * 2, true)
  writeStr(8, 'WAVE')
  writeStr(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true) // PCM
  view.setUint16(22, 1, true) // mono
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  writeStr(36, 'data')
  view.setUint32(40, samples.length * 2, true)
  let off = 44
  for (let i = 0; i < samples.length; i++, off += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true)
  }
  return new Blob([view], { type: 'audio/wav' })
}

export function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const result = String(reader.result ?? '')
      const comma = result.indexOf(',')
      resolve(comma >= 0 ? result.slice(comma + 1) : result)
    }
    reader.onerror = () => reject(reader.error ?? new Error('Could not read blob'))
    reader.readAsDataURL(blob)
  })
}
