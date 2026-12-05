import { useMemo } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeHighlight from 'rehype-highlight'
import type { ImageResult } from '../lib/types'

const mdComponents = {
  a: (props: React.ComponentProps<'a'>) => <a {...props} target="_blank" rel="noreferrer noopener" />,
} as const

function MdChunk({ text }: { text: string }) {
  return (
    <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeHighlight]} components={mdComponents}>
      {text}
    </ReactMarkdown>
  )
}

/** A responsive inline image (single or small grid) with graceful failure hiding. */
function InlineImage({ img }: { img: ImageResult }) {
  return (
    <figure className="my-4">
      <a
        href={img.source || img.url}
        target="_blank"
        rel="noreferrer noopener"
        className="group block overflow-hidden rounded-[1.5rem] border border-line bg-surface2"
        title={img.alt || img.url}
      >
        <img
          src={img.url}
          alt={img.alt || ''}
          loading="lazy"
          referrerPolicy="no-referrer"
          className="max-h-[420px] w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
          onError={(e) => {
            const f = e.currentTarget.closest('figure')
            if (f) (f as HTMLElement).style.display = 'none'
          }}
        />
      </a>
      {(img.alt || img.credit || img.source) && (
        <figcaption className="mt-1.5 px-1 text-[0.82rem] italic text-muted">
          {img.alt || 'Image'}
          {(img.credit || img.source) && (
            <>
              {' '}
              <a
                href={img.source}
                target="_blank"
                rel="noreferrer noopener"
                className="not-italic underline decoration-dotted underline-offset-2 hover:text-soft"
              >
                {img.credit || 'Source'}
              </a>
            </>
          )}
        </figcaption>
      )}
    </figure>
  )
}

/**
 * Render markdown, optionally weaving web images into the flow: one after the
 * first content block, the next after the third block, and any remainder at the
 * end. This keeps images interspersed with text rather than dumped at the tail.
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
  const blocks = useMemo(() => splitBlocks(children), [children])
  const validImages = (images ?? []).slice(0, 6)

  // Streaming: render as one chunk so partial markdown doesn't break apart.
  if (streaming || !validImages.length || blocks.length <= 1) {
    return (
      <div className={streaming ? 'md-body streaming-cursor' : 'md-body'}>
        <MdChunk text={children} />
        {!streaming && validImages.length > 0 && (
          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
            {validImages.slice(0, 3).map((img, i) => (
              <InlineImage key={i} img={img} />
            ))}
          </div>
        )}
      </div>
    )
  }

  // Insert images after 1st and 3rd content blocks, rest at the end.
  const afterSlots: Record<number, ImageResult[]> = {}
  const remaining = [...validImages]
  const slotAfterFirst = remaining.splice(0, 1)
  const slotAfterThird = remaining.splice(0, 2)
  const tail = remaining
  if (slotAfterFirst.length) afterSlots[0] = slotAfterFirst
  if (slotAfterThird.length) afterSlots[2] = slotAfterThird

  return (
    <div className="md-body">
      {blocks.map((block, i) => (
        <div key={i}>
          <MdChunk text={block} />
          {afterSlots[i] && afterSlots[i].map((img, j) => <InlineImage key={j} img={img} />)}
        </div>
      ))}
      {tail.length > 0 && (
        <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3">
          {tail.map((img, i) => (
            <InlineImage key={i} img={img} />
          ))}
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
