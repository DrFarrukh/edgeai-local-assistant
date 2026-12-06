import { useState } from 'react'
import {
  Plus,
  MoreHorizontal,
  Pencil,
  Trash2,
  PanelLeftClose,
  PanelLeftOpen,
  Settings as SettingsIcon,
  SquarePen,
  MessageSquare,
} from 'lucide-react'
import type { Conversation } from '../lib/history'
import { cn } from '../lib/utils'

interface Props {
  open: boolean
  onOpen: () => void
  onClose: () => void
  conversations: Conversation[]
  currentId: string | null
  onOpenConversation: (id: string) => void
  onDeleteConversation: (id: string) => void
  onRenameConversation: (id: string, title: string) => void
  onNewChat: () => void
  onOpenSettings?: () => void
}

function bucketOf(ts: number): string {
  const now = Date.now()
  const day = 24 * 60 * 60 * 1000
  if (now - ts < day) return 'Today'
  if (now - ts < 7 * day) return 'Previous 7 Days'
  if (now - ts < 30 * day) return 'Previous 30 Days'
  return 'Older'
}

const BUCKET_ORDER = ['Today', 'Previous 7 Days', 'Previous 30 Days', 'Older']

/** DeepSeek-style chat history panel, grouped by recency, with a Gemini feel. */
export function ChatsPanel({
  open,
  onOpen,
  onClose,
  conversations,
  currentId,
  onOpenConversation,
  onDeleteConversation,
  onRenameConversation,
  onNewChat,
  onOpenSettings,
}: Props) {
  const [editingId, setEditingId] = useState<string | null>(null)
  const [editTitle, setEditTitle] = useState('')
  const [menuId, setMenuId] = useState<string | null>(null)

  // Group by recency bucket, newest first.
  const groups: Record<string, Conversation[]> = {}
  for (const c of [...conversations].sort((a, b) => b.updatedAt - a.updatedAt)) {
    const key = bucketOf(c.updatedAt)
    ;(groups[key] ??= []).push(c)
  }

  return (
    <>
      {/* Backdrop only on small screens (desktop is docked, no blur overlay) */}
      {open && <div className="fixed inset-0 z-30 bg-black/30 backdrop-blur-[1px] lg:hidden" onClick={onClose} />}
      <aside
        className={cn(
          // Desktop: docked column in normal flow (full 280px when open, slim 58px Gemini-style icon rail when collapsed).
          // Mobile: slide-over overlay.
          'z-40 flex flex-col overflow-hidden rounded-3xl border border-line bg-surface/95 backdrop-blur-xl transition-[width,transform] duration-200',
          'lg:static lg:h-[calc(100vh-1.25rem)] lg:mb-2 lg:mt-2 lg:ml-2 lg:shrink-0 lg:shadow-sm',
          open ? 'lg:w-[280px]' : 'lg:w-[58px]',
          'max-lg:fixed max-lg:bottom-3 max-lg:left-3 max-lg:top-3 max-lg:w-[280px] max-lg:max-w-[88vw] max-lg:shadow-2xl max-lg:shadow-black/25',
          open ? 'max-lg:translate-x-0' : 'max-lg:-translate-x-[calc(100%+1rem)] max-lg:pointer-events-none',
        )}
      >
        {!open ? (
          /* Collapsed Gemini-style icon rail (desktop) */
          <div className="hidden lg:flex lg:h-full lg:flex-col lg:items-center lg:py-3.5">
            <button
              onClick={onOpen}
              className="flex h-10 w-10 items-center justify-center rounded-full text-soft hover:bg-surfacehover transition-colors"
              title="Expand sidebar"
            >
              <PanelLeftOpen size={18} />
            </button>

            <div className="mt-3 flex flex-col items-center gap-2">
              <button
                onClick={onNewChat}
                className="flex h-10 w-10 items-center justify-center rounded-full bg-surface2 text-app hover:bg-surfacehover transition-colors"
                title="New chat"
              >
                <SquarePen size={17} />
              </button>
              <button
                onClick={onOpen}
                className="flex h-10 w-10 items-center justify-center rounded-full text-muted hover:bg-surfacehover hover:text-app transition-colors"
                title="Chats"
              >
                <MessageSquare size={17} />
              </button>
            </div>

            {onOpenSettings && (
              <div className="mt-auto">
                <button
                  onClick={onOpenSettings}
                  className="flex h-10 w-10 items-center justify-center rounded-full text-muted hover:bg-surfacehover hover:text-app transition-colors"
                  title="Settings"
                >
                  <SettingsIcon size={18} />
                </button>
              </div>
            )}
          </div>
        ) : (
        <>
        {/* Brand header */}
        <div className="flex items-center justify-between px-4 pb-1 pt-3.5">
          <span className="flex items-center gap-1.5 text-[1.02rem] font-semibold text-app">
            <span className="text-brand-purple">✦</span> Local LLM
          </span>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-muted hover:bg-surfacehover hover:text-app"
            title="Close"
          >
            <PanelLeftClose size={16} />
          </button>
        </div>

        {/* New chat */}
        <div className="px-3 pt-2">
          <button
            onClick={() => {
              onNewChat()
              // Docked on desktop stays open; slide-over on mobile closes.
              if (window.matchMedia('(max-width: 1023px)').matches) onClose()
            }}
            className="flex w-full items-center justify-center gap-2 rounded-full bg-gradient-to-r from-brand-blue to-brand-purple py-2.5 text-sm font-semibold text-white shadow-md shadow-brand-blue/20 hover:opacity-95 transition"
          >
            <Plus size={16} />
            New chat
          </button>
        </div>

        {/* Grouped list */}
        <div className="mt-2 flex-1 overflow-y-auto px-2 pb-4">
          {conversations.length === 0 && (
            <div className="px-2 py-4 text-sm text-muted">No chats yet.</div>
          )}
          {BUCKET_ORDER.filter((k) => groups[k]?.length).map((bucket) => (
            <div key={bucket} className="mb-2">
              <div className="px-2 pb-1 pt-2 text-[0.72rem] font-semibold uppercase tracking-wider text-faint">
                {bucket}
              </div>
              {groups[bucket].map((c) => (
                <div
                  key={c.id}
                  className={cn(
                    'group relative flex items-center gap-1 rounded-xl px-2 py-1.5 text-sm transition-colors',
                    c.id === currentId ? 'bg-surfacehover text-app' : 'text-soft hover:bg-surfacehover',
                  )}
                >
                  {editingId === c.id ? (
                    <input
                      autoFocus
                      value={editTitle}
                      onChange={(e) => setEditTitle(e.target.value)}
                      onBlur={() => {
                        onRenameConversation(c.id, editTitle)
                        setEditingId(null)
                      }}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          onRenameConversation(c.id, editTitle)
                          setEditingId(null)
                        } else if (e.key === 'Escape') {
                          setEditingId(null)
                        }
                      }}
                      className="min-w-0 flex-1 rounded border border-brand-blue/40 bg-surface px-1.5 py-0.5 text-sm text-app outline-none"
                    />
                  ) : (
                    <button
                      onClick={() => {
                        onOpenConversation(c.id)
                        // Docked on desktop stays open; slide-over on mobile closes.
                        if (window.matchMedia('(max-width: 1023px)').matches) onClose()
                      }}
                      className="min-w-0 flex-1 truncate text-left"
                      title={c.title}
                    >
                      {c.title || 'New chat'}
                    </button>
                  )}
                  <button
                    onClick={() => setMenuId(menuId === c.id ? null : c.id)}
                    className={cn(
                      'shrink-0 rounded p-1 text-muted hover:bg-surface2 hover:text-app transition-opacity',
                      menuId === c.id ? 'opacity-100' : 'opacity-0 group-hover:opacity-100',
                    )}
                    title="More"
                  >
                    <MoreHorizontal size={15} />
                  </button>

                  {menuId === c.id && (
                    <div className="absolute right-1 top-8 z-50 w-36 rounded-xl border border-line bg-surface p-1 shadow-xl shadow-black/30 animate-fade-up">
                      <button
                        onClick={() => {
                          setEditingId(c.id)
                          setEditTitle(c.title)
                          setMenuId(null)
                        }}
                        className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-sm text-soft hover:bg-surfacehover"
                      >
                        <Pencil size={13} /> Rename
                      </button>
                      <button
                        onClick={() => {
                          onDeleteConversation(c.id)
                          setMenuId(null)
                        }}
                        className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-sm text-red-400 hover:bg-red-500/10"
                      >
                        <Trash2 size={13} /> Delete
                      </button>
                    </div>
                  )}
                </div>
              ))}
            </div>
          ))}
        </div>

        {/* Footer: Settings (bottom-left) */}
        {onOpenSettings && (
          <div className="mt-auto border-t border-line px-2 py-2">
            <button
              onClick={onOpenSettings}
              className="flex w-full items-center gap-2 rounded-xl px-3 py-2 text-sm font-medium text-muted hover:bg-surfacehover hover:text-app transition-colors"
              title="Settings"
            >
              <SettingsIcon size={16} />
              Settings
            </button>
          </div>
        )}
        </>
        )}
      </aside>
    </>
  )
}
