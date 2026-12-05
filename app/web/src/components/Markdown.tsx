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

/** A single inline image, shown complete (not cropped) with a caption. */
function InlineImage({ img }: { img: ImageResult }) {
  return (
    <figure className="my-2 flex flex-col items-center">
      <a
        href={img.source || img.url}
        target="_blank"
        rel="noreferrer noopener"
        className="block max-w-full overflow-hidden rounded-[1.25rem] border border-line bg-surface2"
        title={img.alt || img.url}
      >
        <img
          src={img.url}
          alt={img.alt || ''}
          loading="lazy"
          referrerPolicy="no-referrer"
          className="max-h-[360px] w-auto max-w-full object-contain"
          onError={(e) => {
            const f = e.currentTarget.closest('figure')
            if (f) (f as HTMLElement).style.display = 'none'
          }}
        />
      </a>
      {(img.alt || img.credit || img.source) && (
        <figcaption className="mt-1.5 max-w-full px-1 text-center text-[0.78rem] italic text-muted">
          {img.alt || 'Image'}
          {(img.credit || img.source) && (
            <>
              {' · '}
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
  // Keep only the single best (first) image — one complete, relevant picture.
  const image = (images ?? [])[0]

  // Streaming: render as one chunk so partial markdown doesn't break apart.
  if (streaming || !image || blocks.length <= 1) {
    return (
      <div className={streaming ? 'md-body streaming-cursor' : 'md-body'}>
        <MdChunk text={children} />
        {!streaming && image && (
          <div className="mt-3">
            <InlineImage img={image} />
          </div>
        )}
      </div>
    )
  }

  // Place the single image after the first content block.
  return (
    <div className="md-body">
      {blocks.map((block, i) => (
        <div key={i}>
          <MdChunk text={block} />
          {i === 0 && image && (
            <div className="mt-3">
              <InlineImage img={image} />
            </div>
          )}
        </div>
      ))}
    </div>
  )}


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
