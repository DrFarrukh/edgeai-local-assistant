import { useEffect, useRef, useState } from 'react'
import { X, Globe, Link2, FileText, Plus, Loader2, Library, AlertCircle } from 'lucide-react'
import { DocumentPreviewModal } from './DocumentPreviewModal'
import type { Source, UploadJob } from '../lib/types'
import {
  detachRagDocument,
  fetchRagDocuments,
  type RagDocument,
} from '../lib/api'

interface Props {
  open: boolean
  onClose: () => void
  sources: Source[]
  steps?: string[]
  chatId: string | null
  tab?: 'references' | 'documents'
  onTabChange?: (tab: 'references' | 'documents') => void
  docsRefreshKey?: number
  onOpenLibrary?: () => void
  onEnqueueUploads?: (files: FileList | File[]) => void
  uploadJobs?: UploadJob[]
}

/** Right-hand drawer with References (web sources) and Attachments (per-chat RAG files). */
export function ReferencesDrawer({
  open,
  onClose,
  sources,
  chatId,
  tab = 'references',
  onTabChange,
  docsRefreshKey = 0,
  onOpenLibrary,
  onEnqueueUploads,
  uploadJobs = [],
}: Props) {
  const [docs, setDocs] = useState<RagDocument[]>([])
  const [previewDocId, setPreviewDocId] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  const refreshDocs = () => {
    fetchRagDocuments(chatId)
      .then((res) => {
        setDocs(res.documents)
      })
      .catch(() => {})
  }

  useEffect(() => {
    refreshDocs()
  }, [chatId, docsRefreshKey, open])

  const onUpload = (files: FileList | null) => {
    if (!files || !files.length) return
    onEnqueueUploads?.(files)
  }

  const onDetach = async (docId: string) => {
    if (!chatId) return
    await detachRagDocument(chatId, docId).catch(() => {})
    refreshDocs()
  }

  return (
    <>
      {/* Dim only on small screens; desktop keeps the window interactive (no blur/dim lag) */}
      {open && <div className="fixed inset-0 z-30 bg-black/20 lg:hidden" onClick={onClose} />}
      <aside
        className={[
          // Desktop: docked column in normal flow (pushes chat window like left panel). Mobile: slide-over overlay.
          'z-40 flex w-[340px] max-w-[88vw] flex-col overflow-hidden rounded-3xl border border-line bg-surface/95 backdrop-blur-xl transition-transform',
          'lg:static lg:h-[calc(100vh-1.25rem)] lg:mb-2 lg:mt-2 lg:mr-2 lg:shrink-0 lg:shadow-sm',
          'max-lg:fixed max-lg:bottom-3 max-lg:right-3 max-lg:top-3 max-lg:shadow-2xl max-lg:shadow-black/25',
          open ? 'translate-x-0' : 'max-lg:translate-x-[calc(100%+1rem)] max-lg:pointer-events-none lg:hidden',
        ].join(' ')}
      >
        <div className="flex items-center justify-between rounded-t-3xl border-b border-line bg-gradient-to-r from-brand-blue/10 to-transparent px-3 py-2.5">
          <div className="flex items-center gap-1 rounded-xl bg-surface2 p-0.5">
            <button
              type="button"
              onClick={() => onTabChange?.('references')}
              className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors ${
                tab === 'references' ? 'bg-surface text-app shadow-sm' : 'text-muted hover:text-app'
              }`}
            >
              <Globe size={13} className={tab === 'references' ? 'text-brand-blue' : ''} />
              References
            </button>
            <button
              type="button"
              onClick={() => onTabChange?.('documents')}
              className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors ${
                tab === 'documents' ? 'bg-surface text-app shadow-sm' : 'text-muted hover:text-app'
              }`}
            >
              <FileText size={13} className={tab === 'documents' ? 'text-brand-purple' : ''} />
              Attachments{docs.length > 0 ? ` (${docs.length})` : ''}
            </button>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-muted hover:bg-surfacehover hover:text-app"
            title="Close panel"
          >
            <X size={16} />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-3 py-3">
          {tab === 'documents' ? (
            <div className="space-y-3">
              <p className="px-1 text-[0.8rem] text-faint">
                Upload PDFs, Word (.docx), text/Markdown, images, or audio (100 MB library quota); answers are grounded with [D1] citations.
              </p>
              <input
                ref={fileRef}
                type="file"
                accept=".pdf,.docx,.txt,.md,.csv,image/*,audio/*,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain"
                multiple
                hidden
                onChange={(e) => {
                  onUpload(e.target.files)
                  e.target.value = ''
                }}
              />
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => fileRef.current?.click()}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded-xl border border-line bg-surface2 px-3 py-2 text-xs font-medium text-soft hover:bg-surfacehover transition-colors"
                >
                  <Plus size={14} />
                  Upload
                </button>
                <button
                  type="button"
                  onClick={() => onOpenLibrary?.()}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded-xl border border-line bg-surface2 px-3 py-2 text-xs font-medium text-soft hover:bg-surfacehover transition-colors"
                >
                  <Library size={14} className="text-brand-purple" />
                  From library
                </button>
              </div>
              {uploadJobs.length > 0 && (
                <div className="space-y-1">
                  {uploadJobs.map((job) => (
                    <div
                      key={job.id}
                      className="flex items-center justify-between gap-2 rounded-xl border border-line/70 bg-surface2/60 px-3 py-1.5 text-[0.78rem]"
                    >
                      <span className="truncate text-soft" title={job.name}>
                        {job.name}
                      </span>
                      {job.status === 'processing' && (
                        <span className="inline-flex shrink-0 items-center gap-1 text-brand-blue">
                          <Loader2 size={12} className="animate-spin" />
                          Processing
                        </span>
                      )}
                      {job.status === 'queued' && (
                        <span className="shrink-0 text-muted">Queued</span>
                      )}
                      {job.status === 'error' && (
                        <span className="inline-flex shrink-0 items-center gap-1 text-red-400" title={job.error}>
                          <AlertCircle size={12} />
                          Failed
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              )}
              {docs.length === 0 && uploadJobs.length === 0 ? (
                <div className="px-1 py-2 text-sm text-muted">
                  No attachments in this chat. Upload a file or add one from your library.
                </div>
              ) : docs.length > 0 ? (
                <div className="space-y-1.5">
                  <div className="px-1 text-[0.72rem] font-semibold uppercase tracking-wider text-faint">
                    In this chat ({docs.length})
                  </div>
                  {docs.map((d) => (
                    <div
                      key={d.id}
                      className="flex items-center justify-between gap-2 rounded-xl border border-line bg-surface2 px-3 py-2 text-[0.82rem] text-soft hover:border-brand-purple/40 transition-colors"
                    >
                      <button
                        type="button"
                        onClick={() => setPreviewDocId(d.id)}
                        className="min-w-0 flex-1 truncate text-left hover:text-app"
                        title={`Click to view extracted text: ${d.name}`}
                      >
                        {d.name}
                        <span className="text-faint"> · {d.chunks ?? '?'} chunks</span>
                      </button>
                      <button
                        onClick={() => onDetach(d.id)}
                        className="shrink-0 rounded p-1 text-muted hover:bg-surfacehover hover:text-app"
                        title="Detach from this chat (keeps in library)"
                      >
                        <X size={13} />
                      </button>
                    </div>
                  ))}
                </div>
              ) : null}
            </div>
          ) : (
            <section>
              <div className="mb-1.5 flex items-center gap-1.5 px-1 text-[0.8rem] font-semibold uppercase tracking-wide text-faint">
                <Link2 size={12} /> Sources ({sources.length})
              </div>
              {sources.length === 0 ? (
                <div className="px-2 py-3 text-sm text-muted">No sources yet. Ask a question with web search on.</div>
              ) : (
                <div className="space-y-1.5">
                  {sources.map((s, i) => (
                    <a
                      key={`${s.url}-${i}`}
                      href={s.url}
                      target="_blank"
                      rel="noreferrer noopener"
                      className="block rounded-lg border border-line bg-surface2 px-3 py-2 hover:border-brand-blue/40 transition-colors"
                    >
                      <div className="line-clamp-1 text-sm font-medium text-brand-blue/90">
                        {i + 1}. {s.title || s.url}
                      </div>
                      {s.snippet && (
                        <div className="mt-0.5 line-clamp-2 text-[0.78rem] text-muted">{s.snippet}</div>
                      )}
                      <div className="mt-0.5 line-clamp-1 text-[0.72rem] text-faint">{s.url}</div>
                    </a>
                  ))}
                </div>
              )}
            </section>
          )}
        </div>
      </aside>
      <DocumentPreviewModal docId={previewDocId} onClose={() => setPreviewDocId(null)} />
    </>
  )
}
