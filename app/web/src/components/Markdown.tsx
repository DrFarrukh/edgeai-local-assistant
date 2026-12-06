import { useMemo, useRef } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import rehypeHighlight from 'rehype-highlight'
import 'katex/dist/katex.min.css'
import type { ImageResult } from '../lib/types'

const mdComponents = {
  a: (props: React.ComponentProps<'a'>) => <a {...props} target="_blank" rel="noreferrer noopener" />,
  // Collapse code blocks by default so scripts don't dominate the reply. The
  // user can expand with one click (e.g. when they asked for code).
  pre: (props: React.ComponentProps<'pre'>) => (
    <details className="my-2 overflow-hidden rounded-xl border border-line bg-surface2">
      <summary className="cursor-pointer select-none px-3 py-1.5 text-[0.8rem] font-medium text-muted hover:text-soft">
        Show code
      </summary>
      <pre {...props} className="overflow-x-auto border-t border-line p-3 text-[0.85rem]" />
    </details>
  ),
} as const

function MdChunk({ text }: { text: string }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[rehypeKatex, rehypeHighlight]}
      components={mdComponents}
    >
      {text}
    </ReactMarkdown>
  )
}

/**
 * Render markdown, with a Gemini-style image row (a few photos) placed after the
 * first content block.
 */
export function Markdown({
  children,
  streaming,
  images,
}: {
  children: string
  streaming?: boolean
  images?: ImageResult[]
}) {
  const normalized = useMemo(() => normalizeMathDelimiters(children), [children])
  const blocks = useMemo(() => splitBlocks(normalized), [normalized])
  const imgs = (images ?? []).slice(0, 5)

  // Streaming: render as one chunk so partial markdown doesn't break apart.
  if (streaming || !imgs.length || blocks.length <= 1) {
    return (
      <div className={streaming ? 'md-body streaming-cursor' : 'md-body'}>
        <MdChunk text={normalized} />
        {!streaming && imgs.length > 0 && <ImageRow images={imgs} />}
      </div>
    )
  }

  // Place the photo row after the first content block.
  return (
    <div className="md-body">
      {blocks.map((block, i) => (
        <div key={i}>
          <MdChunk text={block} />
          {i === 0 && <ImageRow images={imgs} />}
        </div>
      ))}
    </div>
  )
}

/** Gemini-style horizontal photo strip with captions and a scroll arrow. */
function ImageRow({ images }: { images: ImageResult[] }) {
  const scrollRef = useRef<HTMLDivElement>(null)
  const scrollRight = () => scrollRef.current?.scrollBy({ left: 340, behavior: 'smooth' })

  // Generated figures (data: URLs, e.g. matplotlib from run_code) render large;
  // web photos render as a compact Gemini-style row.
  const plots = images.filter((i) => i.url.startsWith('data:image'))
  const photos = images.filter((i) => !i.url.startsWith('data:image'))

  return (
    <div className="my-3 space-y-3">
      {plots.map((img, i) => (
        <figure key={`plot-${i}`} className="flex flex-col items-center">
          <img
            src={img.url}
            alt={img.alt || 'Plot'}
            className="max-h-[560px] w-full max-w-3xl rounded-2xl border border-line bg-white object-contain"
          />
          {img.alt && (
            <figcaption className="mt-1.5 text-[0.8rem] italic text-muted">{img.alt}</figcaption>
          )}
        </figure>
      ))}

      {photos.length > 0 && (
        <div className="group/row relative">
          <div
            ref={scrollRef}
            className="flex snap-x gap-3 overflow-x-auto pb-1 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
          >
            {photos.map((img, i) => (
              <figure key={`${img.url}-${i}`} className="w-[150px] shrink-0 snap-start">
                <a
                  href={img.source || img.url}
                  target="_blank"
                  rel="noreferrer noopener"
                  className="block h-[150px] w-[150px] overflow-hidden rounded-2xl border border-line bg-surface2"
                  title={img.alt || img.url}
                >
                  <img
                    src={img.url}
                    alt={img.alt || ''}
                    loading="lazy"
                    referrerPolicy="no-referrer"
                    className="h-full w-full object-cover"
                    onError={(e) => {
                      const f = e.currentTarget.closest('figure')
                      if (f) (f as HTMLElement).style.display = 'none'
                    }}
                  />
                </a>
                <figcaption className="mt-1.5 line-clamp-2 text-[0.78rem] leading-snug text-muted">
                  {img.alt || 'Image'}
                  {img.credit && <span className="text-faint"> · {img.credit}</span>}
                </figcaption>
              </figure>
            ))}
          </div>
          {photos.length > 3 && (
            <button
              type="button"
              onClick={scrollRight}
              className="absolute right-1 top-[75px] hidden h-8 w-8 -translate-y-1/2 items-center justify-center rounded-full border border-line bg-surface/95 text-soft shadow-md hover:bg-surfacehover group-hover/row:flex"
              title="More images"
            >
              ›
            </button>
          )}
        </div>
      )}
    </div>
  )
}


/** Split markdown into top-level blocks separated by blank lines, keeping
 *  fenced code blocks intact. */
function splitBlocks(md: string): string[] {
  const lines = md.split('\n')
  const blocks: string[] = []
  let buf: string[] = []
  let inFence = false
  let inTable = false
  const flush = () => {
    const text = buf.join('\n').trim()
    if (text) blocks.push(text)
    buf = []
  }
  for (const line of lines) {
    if (line.trimStart().startsWith('```')) inFence = !inFence
    const isTableRow = /^\s*\|/.test(line)
    if (!inFence && line.trim() === '') {
      flush()
      inTable = false
      continue
    }
    if (!inFence && !isTableRow && inTable) {
      // table ended; start a new block
      flush()
      inTable = false
    }
    if (!inFence && isTableRow) inTable = true
    buf.push(line)
  }
  flush()
  return blocks.length ? blocks : [md]
}

/** Convert \(...\) and \[...\] LaTeX delimiters to $...$ and $$...$$ outside code blocks. */
function normalizeMathDelimiters(md: string): string {
  // Split on fenced code blocks or inline code spans so code stays untouched.
  const parts = md.split(/(```[\s\S]*?```|`[^`\n]+`)/g)
  return parts
    .map((part, i) => {
      if (i % 2 === 1) return part
      return part
        .replace(/\\\[([\s\S]+?)\\\]/g, (_m, inner) => `$$${inner}$$`)
        .replace(/\\\((.+?)\\\)/g, (_m, inner) => `$${inner}$`)
    })
    .join('')
}
