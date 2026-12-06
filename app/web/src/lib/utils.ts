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

const TABLE_SEP_RE = /^\s*\|?[\s:|-]+\|[\s:|-]*$/
const HEADING_RE = /^\s{0,3}#{1,6}\s+\S/
const LIST_ITEM_RE = /^\s*(?:[-*+]|\d+[.)])\s+/
const HAS_WORD_RE = /[\p{L}\p{N}]/u
const ABBREV_END_RE = /\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Fig|No)\.\s*$/i

function hasUnclosedInlineMath(text: string): boolean {
  const count = text.match(/(?<!\\)\$/g)?.length ?? 0
  return count % 2 === 1
}

function splitTableChunks(header: string, sep: string, rows: string[], maxLen = 1800): string[] {
  const prefix = `${header}\n${sep}`
  if (rows.length === 0) return [prefix]
  const chunks: string[] = []
  let current = prefix
  let hasRow = false
  for (const row of rows) {
    if (hasRow && current.length + 1 + row.length > maxLen) {
      chunks.push(current)
      current = `${prefix}\n${row}`
    } else {
      current += `\n${row}`
      hasRow = true
    }
  }
  if (hasRow) chunks.push(current)
  return chunks
}

function splitLongProse(line: string, maxLen = 300): string[] {
  if (line.length <= maxLen) return [line]
  const out: string[] = []
  let current = ''
  const parts = line.split(/(?<=[.!?])\s+(?=[^\s a-z0-9])/u)
  let pending = ''
  for (const part of parts) {
    const piece = pending ? `${pending} ${part}` : part
    if (ABBREV_END_RE.test(piece) || hasUnclosedInlineMath(piece)) {
      pending = piece
      continue
    }
    pending = ''
    if (current && current.length + 1 + piece.length > maxLen) {
      out.push(current)
      current = piece
    } else {
      current = current ? `${current} ${piece}` : piece
    }
  }
  if (pending) {
    current = current ? `${current} ${pending}` : pending
  }
  if (current) out.push(current)
  return out
}

/**
 * Split buffered markdown into ready-to-speak chunks while preserving markdown
 * structure (headings, bullets, LaTeX, tables, and newlines) so the backend
 * `tts_client.py` remains the single source of truth for speech cleaning.
 */
export function popCompleteSentences(buffer: string): { ready: string[]; rest: string } {
  const ready: string[] = []
  const normalized = (buffer || '').replace(/\r\n/g, '\n')
  const lastNl = normalized.lastIndexOf('\n')
  const completePart = lastNl >= 0 ? normalized.slice(0, lastNl) : ''
  let rest = lastNl >= 0 ? normalized.slice(lastNl + 1) : normalized

  const lines = lastNl >= 0 ? completePart.split('\n') : []
  let i = 0
  while (i < lines.length) {
    const rawLine = lines[i]
    const trimmed = rawLine.trim()
    if (!trimmed) {
      i += 1
      continue
    }

    // Preserve markdown tables together (header + separator + data rows) so the
    // backend converts them to prose using the column headers.
    if (
      rawLine.includes('|') &&
      i + 1 < lines.length &&
      TABLE_SEP_RE.test(lines[i + 1]) &&
      lines[i + 1].includes('-')
    ) {
      const header = rawLine
      const sep = lines[i + 1]
      const rows: string[] = []
      let j = i + 2
      while (j < lines.length && lines[j].includes('|') && !TABLE_SEP_RE.test(lines[j])) {
        if (lines[j].trim()) rows.push(lines[j])
        j += 1
      }
      // If still streaming right at the end of a table, wait for a non-table line.
      if (j === lines.length && rest.length > 0) {
        const tableSlice = lines.slice(i).join('\n')
        rest = `${tableSlice}\n${rest}`
        break
      }
      for (const chunk of splitTableChunks(header, sep, rows)) {
        if (HAS_WORD_RE.test(chunk)) ready.push(chunk)
      }
      i = j
      continue
    }

    // Keep multi-line display math blocks ($$...$$ or \[...\]) intact.
    if (
      (trimmed.startsWith('$$') && (trimmed === '$$' || !trimmed.slice(2).includes('$$'))) ||
      (trimmed.startsWith('\\[') && !trimmed.includes('\\]'))
    ) {
      const closeToken = trimmed.startsWith('$$') ? '$$' : '\\]'
      let j = i + 1
      let closed = false
      while (j < lines.length) {
        if (lines[j].includes(closeToken)) {
          closed = true
          j += 1
          break
        }
        j += 1
      }
      if (!closed && rest.length > 0) {
        const mathSlice = lines.slice(i).join('\n')
        rest = `${mathSlice}\n${rest}`
        break
      }
      const block = lines.slice(i, j).join('\n').trim()
      if (HAS_WORD_RE.test(block)) ready.push(block)
      i = j
      continue
    }

    // Preserve headings verbatim (including 1-word headings like "## Results").
    if (HEADING_RE.test(rawLine)) {
      if (HAS_WORD_RE.test(trimmed)) ready.push(trimmed)
      i += 1
      continue
    }

    // Group short adjacent bullet/numbered list items with newlines preserved.
    if (LIST_ITEM_RE.test(rawLine)) {
      let group = trimmed
      i += 1
      while (
        i < lines.length &&
        LIST_ITEM_RE.test(lines[i]) &&
        group.length + 1 + lines[i].trim().length <= 240
      ) {
        group += '\n' + lines[i].trim()
        i += 1
      }
      if (HAS_WORD_RE.test(group)) ready.push(group)
      continue
    }

    // Regular prose line (split only if very long so streaming starts promptly).
    if (HAS_WORD_RE.test(trimmed)) {
      for (const chunk of splitLongProse(trimmed)) {
        if (HAS_WORD_RE.test(chunk)) ready.push(chunk)
      }
    }
    i += 1
  }

  // If the trailing non-newline fragment contains complete prose sentences,
  // emit them while keeping any incomplete tail (and avoiding tables / math).
  if (rest && !rest.includes('|') && !HEADING_RE.test(rest) && !rest.trimStart().startsWith('$$')) {
    const boundary = /(?<=[.!?])\s+(?=[^\s a-z0-9])/gu
    let searchFrom = 0
    while (true) {
      boundary.lastIndex = searchFrom
      const match = boundary.exec(rest)
      if (!match) break
      const head = rest.slice(0, match.index)
      if (ABBREV_END_RE.test(head) || hasUnclosedInlineMath(head)) {
        searchFrom = match.index + match[0].length
        continue
      }
      const trimmedHead = head.trim()
      if (HAS_WORD_RE.test(trimmedHead)) ready.push(trimmedHead)
      rest = rest.slice(match.index + match[0].length)
      searchFrom = 0
    }
  }

  return { ready, rest }
}

/**
 * Lightweight pre-filter before sending markdown to backend TTS.
 * Removes only fenced code blocks, markdown images, and horizontal rules while
 * preserving headings, bullets, LaTeX, tables, punctuation, and newlines so
 * backend `tts_client.py` is the single source of truth for speech cleaning.
 */
export function stripMarkdownForSpeech(md: string): string {
  let text = (md || '').replace(/\r\n/g, '\n')
  text = text.replace(/```[\s\S]*?(?:```|$)/g, '\n') // fenced code blocks
  text = text.replace(/!\[[^\]]*\]\([^)]*\)/g, '') // markdown image tags
  text = text.replace(/^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$/gm, '') // horizontal rules (---, ***, ___)
  text = text.replace(/\n{3,}/g, '\n\n').trim()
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
