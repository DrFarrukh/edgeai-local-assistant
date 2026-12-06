import { useEffect, useState } from 'react'
import { AudioLines, Check, Copy, FileText, ImageIcon, Loader2, X } from 'lucide-react'
import { fetchRagDocument, type RagDocumentDetail } from '../lib/api'
import { Markdown } from './Markdown'

interface Props {
  docId: string | null
  onClose: () => void
}

function kindLabel(kind?: string): string {
  const k = (kind || '').toLowerCase()
  if (k === 'image') return 'Extracted Image Text / OCR'
  if (k === 'audio') return 'Audio Transcript'
  if (k === 'pdf') return 'Extracted PDF Text'
  return 'Extracted Text'
}

function KindIcon({ kind }: { kind?: string }) {
  const k = (kind || '').toLowerCase()
  if (k === 'image') return <ImageIcon size={16} className="text-brand-blue" />
  if (k === 'audio') return <AudioLines size={16} className="text-brand-purple" />
  return <FileText size={16} className="text-brand-purple" />
}

/** NotebookLM-style source viewer showing verbatim extracted text / OCR / transcript. */
export function DocumentPreviewModal({ docId, onClose }: Props) {
  const [doc, setDoc] = useState<RagDocumentDetail | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    if (!docId) {
      setDoc(null)
      return
    }
    let cancelled = false
    setLoading(true)
    setError(null)
    fetchRagDocument(docId)
      .then((d) => {
        if (!cancelled) setDoc(d)
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof Error ? e.message : 'Failed to load document')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [docId])

  useEffect(() => {
    if (!docId) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [docId, onClose])

  if (!docId) return null

  const copyText = async () => {
    if (!doc?.text) return
    try {
      await navigator.clipboard.writeText(doc.text)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch {
      /* ignore */
    }
  }

  return (
    <>
      <div className="fixed inset-0 z-50 bg-black/50" onClick={onClose} />
      <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center p-4">
        <div
          className="pointer-events-auto flex max-h-[85vh] w-[760px] max-w-[94vw] flex-col overflow-hidden rounded-3xl border border-line bg-surface shadow-2xl shadow-black/50 animate-fade-up"
          role="dialog"
          aria-modal="true"
        >
          <div className="flex items-center justify-between gap-3 border-b border-line bg-gradient-to-r from-brand-purple/10 to-transparent px-5 py-3.5">
            <div className="flex min-w-0 items-center gap-2.5">
              <KindIcon kind={doc?.kind} />
              <div className="min-w-0">
                <div className="truncate text-sm font-semibold text-app">{doc?.name || 'Loading…'}</div>
                <div className="text-[0.74rem] text-faint">
                  {kindLabel(doc?.kind)}
                  {doc?.chunks ? ` · ${doc.chunks} chunks` : ''}
                  {doc?.char_count ? ` · ${doc.char_count.toLocaleString()} chars` : ''}
                </div>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              {doc?.text && (
                <button
                  type="button"
                  onClick={copyText}
                  className="flex items-center gap-1.5 rounded-lg border border-line bg-surface2 px-2.5 py-1 text-xs font-medium text-soft hover:bg-surfacehover transition-colors"
                >
                  {copied ? <Check size={13} className="text-emerald-400" /> : <Copy size={13} />}
                  {copied ? 'Copied' : 'Copy text'}
                </button>
              )}
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg p-1.5 text-muted hover:bg-surfacehover hover:text-app"
                title="Close"
              >
                <X size={16} />
              </button>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto px-5 py-4">
            {loading ? (
              <div className="flex items-center justify-center gap-2 py-12 text-sm text-muted">
                <Loader2 size={16} className="animate-spin" />
                Loading extracted content…
              </div>
            ) : error ? (
              <div className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-400">
                {error}
              </div>
            ) : doc?.text ? (
              <div className="text-sm text-soft">
                <Markdown>{doc.text}</Markdown>
              </div>
            ) : (
              <div className="py-8 text-center text-sm text-muted">No extracted text stored.</div>
            )}
          </div>
        </div>
      </div>
    </>
  )
}
