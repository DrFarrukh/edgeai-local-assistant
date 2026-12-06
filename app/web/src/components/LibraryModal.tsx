import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AudioLines,
  Check,
  FileText,
  ImageIcon,
  Library,
  Loader2,
  Plus,
  Search,
  Trash2,
  X,
} from 'lucide-react'
import {
  attachRagDocument,
  deleteRagDocument,
  detachRagDocument,
  fetchRagDocuments,
  uploadRagDocument,
  type RagDocument,
} from '../lib/api'

interface LibraryModalProps {
  open: boolean
  onClose: () => void
  chatId: string | null
  docsRefreshKey?: number
  onChanged?: () => void
  onEnqueueUploads?: (files: FileList | File[]) => void
}

type KindFilter = 'all' | 'docs' | 'image' | 'audio'

const DEFAULT_MAX_BYTES = 100 * 1024 * 1024
const ACCEPT =
  '.pdf,.docx,.txt,.md,.csv,image/*,audio/*,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain'

const FILTER_OPTIONS: { id: KindFilter; label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'docs', label: 'Docs' },
  { id: 'image', label: 'Images' },
  { id: 'audio', label: 'Audio' },
]

function matchesFilter(doc: RagDocument, filter: KindFilter): boolean {
  const kind = (doc.kind || '').toLowerCase()
  if (filter === 'all') return true
  if (filter === 'image') return kind === 'image'
  if (filter === 'audio') return kind === 'audio'
  return kind === 'pdf' || kind === 'text' || (kind !== 'image' && kind !== 'audio')
}

function formatFileSize(bytes?: number): string {
  const n = Math.max(0, bytes ?? 0)
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / (1024 * 1024)).toFixed(1)} MB`
}

function formatMb(bytes: number): string {
  return (Math.max(0, bytes) / (1024 * 1024)).toFixed(1)
}

function KindIcon({ kind }: { kind: string }) {
  const k = (kind || '').toLowerCase()
  if (k === 'image') {
    return (
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-brand-blue/12 text-brand-blue">
        <ImageIcon size={17} />
      </div>
    )
  }
  if (k === 'audio') {
    return (
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-brand-purple/15 text-brand-purple">
        <AudioLines size={17} />
      </div>
    )
  }
  return (
    <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-surfacehover text-soft">
      <FileText size={17} />
    </div>
  )
}

export function LibraryModal({
  open,
  onClose,
  chatId,
  docsRefreshKey = 0,
  onChanged,
  onEnqueueUploads,
}: LibraryModalProps) {
  const [library, setLibrary] = useState<RagDocument[]>([])
  const [attachedIds, setAttachedIds] = useState<Set<string>>(new Set())
  const [totalBytes, setTotalBytes] = useState(0)
  const [maxBytes, setMaxBytes] = useState(DEFAULT_MAX_BYTES)
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<KindFilter>('all')
  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [busyId, setBusyId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      const res = await fetchRagDocuments(chatId)
      const lib = res.library ?? []
      setLibrary(lib)
      setAttachedIds(new Set((res.documents ?? []).map((d) => d.id)))
      const computedTotal =
        typeof res.total_bytes === 'number'
          ? res.total_bytes
          : lib.reduce((acc, d) => acc + (d.size_bytes ?? d.char_count ?? 0), 0)
      setTotalBytes(computedTotal)
      setMaxBytes(typeof res.max_bytes === 'number' && res.max_bytes > 0 ? res.max_bytes : DEFAULT_MAX_BYTES)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load library')
    } finally {
      setLoading(false)
    }
  }, [chatId])

  useEffect(() => {
    if (!open) return
    setError(null)
    void refresh()
  }, [open, docsRefreshKey, refresh])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [open, onClose])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return library.filter((doc) => {
      if (!matchesFilter(doc, filter)) return false
      if (q && !doc.name.toLowerCase().includes(q)) return false
      return true
    })
  }, [library, filter, query])

  const handleUpload = async (files: FileList | null) => {
    if (!files || !files.length) return
    if (onEnqueueUploads) {
      onEnqueueUploads(files)
      return
    }
    setUploading(true)
    setError(null)
    try {
      for (const f of Array.from(files)) {
        await uploadRagDocument(f, chatId)
      }
      await refresh()
      onChanged?.()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Upload failed')
    } finally {
      setUploading(false)
    }
  }

  const handleAttach = async (docId: string) => {
    if (!chatId) return
    setBusyId(docId)
    setError(null)
    try {
      await attachRagDocument(chatId, docId)
      await refresh()
      onChanged?.()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to attach file')
    } finally {
      setBusyId(null)
    }
  }

  const handleDetach = async (docId: string) => {
    if (!chatId) return
    setBusyId(docId)
    setError(null)
    try {
      await detachRagDocument(chatId, docId)
      await refresh()
      onChanged?.()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to detach file')
    } finally {
      setBusyId(null)
    }
  }

  const handleDelete = async (docId: string) => {
    setBusyId(docId)
    setError(null)
    try {
      await deleteRagDocument(docId)
      await refresh()
      onChanged?.()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to delete file')
    } finally {
      setBusyId(null)
    }
  }

  const pct = Math.min(100, maxBytes > 0 ? (totalBytes / maxBytes) * 100 : 0)
  const barColor = pct >= 95 ? 'bg-red-400' : pct >= 80 ? 'bg-amber-400' : 'bg-brand-blue'

  if (!open) return null

  return (
    <>
      <div className="fixed inset-0 z-40 bg-black/40" onClick={onClose} />
      <div className="fixed inset-0 z-50 flex items-center justify-center p-4 pointer-events-none">
        <div
          className="pointer-events-auto flex max-h-[82vh] w-[680px] max-w-[92vw] flex-col overflow-hidden rounded-3xl border border-line bg-surface shadow-2xl shadow-black/40 animate-fade-up"
          role="dialog"
          aria-modal="true"
          aria-label="Library"
        >
          {/* Header */}
          <div className="flex items-center justify-between border-b border-line bg-gradient-to-r from-brand-purple/10 to-transparent px-6 pt-4 pb-3">
            <div className="flex items-center gap-2">
              <Library size={16} className="text-brand-purple" />
              <span className="text-sm font-semibold text-app">Library</span>
              <span className="rounded-full bg-surface2 px-2 py-0.5 text-[0.72rem] font-medium text-muted">
                {library.length}
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              <input
                ref={fileRef}
                type="file"
                accept={ACCEPT}
                multiple
                hidden
                onChange={(e) => {
                  void handleUpload(e.target.files)
                  e.target.value = ''
                }}
              />
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                disabled={uploading}
                className="flex items-center gap-1 rounded-lg bg-brand-blue/15 border border-brand-blue/25 px-2.5 py-1 text-xs font-medium text-brand-blue hover:bg-brand-blue/25 transition-colors disabled:opacity-50"
              >
                {uploading ? <Loader2 size={13} className="animate-spin" /> : <Plus size={13} />}
                {uploading ? 'Uploading…' : 'Upload'}
              </button>
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg p-1.5 text-muted hover:bg-surfacehover hover:text-app transition-colors"
                title="Close library"
              >
                <X size={16} />
              </button>
            </div>
          </div>

          {/* Search, filters & compact storage bar */}
          <div className="space-y-3 border-b border-line px-6 py-3.5">
            <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center">
              <div className="relative flex-1">
                <Search
                  size={15}
                  className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-faint"
                />
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search files by name…"
                  className="w-full rounded-xl border border-linestrong bg-surface2 py-2 pl-9 pr-8 text-sm text-soft placeholder:text-faint outline-none focus:border-brand-blue/60 focus:ring-1 focus:ring-brand-blue/30"
                />
                {query && (
                  <button
                    type="button"
                    onClick={() => setQuery('')}
                    className="absolute right-2 top-1/2 -translate-y-1/2 rounded-md p-1 text-faint hover:bg-surfacehover hover:text-soft"
                    title="Clear search"
                  >
                    <X size={13} />
                  </button>
                )}
              </div>

              <div className="flex shrink-0 items-center gap-1 rounded-xl bg-surface2 p-1">
                {FILTER_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setFilter(opt.id)}
                    className={`rounded-lg px-2.5 py-1 text-xs font-medium transition-colors ${
                      filter === opt.id
                        ? 'bg-surface text-app shadow-sm'
                        : 'text-muted hover:text-soft'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Compact storage quota bar */}
            <div className="flex items-center gap-3">
              <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-surface2">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${barColor}`}
                  style={{ width: `${pct}%` }}
                />
              </div>
              <span className="shrink-0 text-[0.74rem] font-medium tabular-nums text-muted">
                {formatMb(totalBytes)} MB / {Math.round(maxBytes / (1024 * 1024))} MB
              </span>
            </div>

            {error && (
              <div className="flex items-center justify-between gap-2 rounded-xl border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-400">
                <span>{error}</span>
                <button
                  type="button"
                  onClick={() => setError(null)}
                  className="shrink-0 rounded p-0.5 hover:bg-red-500/15"
                >
                  <X size={12} />
                </button>
              </div>
            )}
          </div>

          {/* Scrollable file list */}
          <div className="flex-1 overflow-y-auto px-6 py-4">
            {loading && library.length === 0 ? (
              <div className="flex items-center justify-center gap-2 py-12 text-sm text-muted">
                <Loader2 size={16} className="animate-spin" />
                Loading library…
              </div>
            ) : library.length === 0 ? (
              <div className="py-12 text-center">
                <div className="text-sm font-medium text-soft">Your library is empty</div>
                <p className="mt-1 text-xs text-muted">
                  Upload PDFs, Word docs, text/Markdown, images, or audio to attach across any chat.
                </p>
              </div>
            ) : filtered.length === 0 ? (
              <div className="py-12 text-center">
                <div className="text-sm text-muted">No files match your search.</div>
                <button
                  type="button"
                  onClick={() => {
                    setQuery('')
                    setFilter('all')
                  }}
                  className="mt-2 rounded-lg px-3 py-1 text-xs font-medium text-brand-blue hover:bg-brand-blue/10 transition-colors"
                >
                  Clear filters
                </button>
              </div>
            ) : (
              <div className="space-y-2">
                {filtered.map((doc) => {
                  const isAttached = attachedIds.has(doc.id)
                  const isBusy = busyId === doc.id
                  const sizeBytes = doc.size_bytes && doc.size_bytes > 0 ? doc.size_bytes : doc.char_count
                  const metaParts = [
                    doc.kind || 'file',
                    `${doc.chunks ?? '?'} ${doc.chunks === 1 ? 'chunk' : 'chunks'}`,
                    formatFileSize(sizeBytes),
                  ]

                  return (
                    <div
                      key={doc.id}
                      className="flex items-center gap-3 rounded-2xl border border-line bg-surface2/70 px-3.5 py-2.5 transition-colors hover:border-linestrong"
                    >
                      <KindIcon kind={doc.kind} />

                      <div className="min-w-0 flex-1">
                        <div
                          className="line-clamp-2 break-words text-sm font-medium leading-snug text-app"
                          title={doc.name}
                        >
                          {doc.name}
                        </div>
                        <div className="mt-0.5 text-[0.75rem] text-faint">
                          {metaParts.join(' · ')}
                        </div>
                      </div>

                      <div className="flex shrink-0 items-center gap-1.5">
                        {isAttached ? (
                          <button
                            type="button"
                            onClick={() => void handleDetach(doc.id)}
                            disabled={isBusy || !chatId}
                            className="flex items-center gap-1 rounded-full border border-brand-blue/35 bg-brand-blue/15 px-2.5 py-1 text-xs font-medium text-brand-blue hover:bg-brand-blue/25 transition-colors disabled:opacity-50"
                            title="Attached to this chat — click to detach"
                          >
                            {isBusy ? <Loader2 size={12} className="animate-spin" /> : <Check size={12} />}
                            Attached
                          </button>
                        ) : (
                          <button
                            type="button"
                            onClick={() => void handleAttach(doc.id)}
                            disabled={isBusy || !chatId}
                            className="flex items-center gap-1 rounded-full border border-line bg-surface px-2.5 py-1 text-xs font-medium text-soft hover:border-brand-blue/40 hover:text-brand-blue transition-colors disabled:opacity-40"
                            title={chatId ? 'Attach to this chat' : 'Open or start a chat to attach'}
                          >
                            {isBusy ? <Loader2 size={12} className="animate-spin" /> : <Plus size={12} />}
                            Attach
                          </button>
                        )}

                        <button
                          type="button"
                          onClick={() => void handleDelete(doc.id)}
                          disabled={isBusy}
                          className="rounded-lg p-1.5 text-faint hover:bg-surfacehover hover:text-red-400 transition-colors disabled:opacity-40"
                          title="Delete from library permanently"
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    </>
  )
}
