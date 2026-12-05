import { useState } from 'react'
import { Plus, MessageSquare, Pencil, Trash2, X } from 'lucide-react'
import type { Conversation } from '../lib/history'
import { cn } from '../lib/utils'

interface Props {
  open: boolean
  onClose: () => void
  conversations: Conversation[]
  currentId: string | null
  onOpenConversation: (id: string) => void
  onDeleteConversation: (id: string) => void
  onRenameConversation: (id: string, title: string) => void
  onNewChat: () => void
}

/** Gemini-style left panel listing chat history. */
export function ChatsPanel({
  open,
  onClose,
  conversations,
  currentId,
  onOpenConversation,
  onDeleteConversation,
  onRenameConversation,
  onNewChat,
}: Props) {
  const [editingId, setEditingId] = useState<string | null>(null)
  const [editTitle, setEditTitle] = useState('')

  return (
    <>
      {open && <div className="fixed inset-0 z-30 bg-black/40 lg:hidden" onClick={onClose} />}
      <aside
        className={cn(
          'fixed left-0 top-0 z-40 flex h-screen w-[280px] flex-col border-r border-line bg-sidebar backdrop-blur-xl transition-transform',
          open ? 'translate-x-0' : '-translate-x-full',
        )}
      >
        <div className="flex items-center justify-between px-3 py-3">
          <button
            onClick={onNewChat}
            className="flex flex-1 items-center gap-2 rounded-full px-3 py-2 text-sm font-medium text-app hover:bg-surfacehover transition-colors"
          >
            <Plus size={16} />
            New chat
          </button>
          <button onClick={onClose} className="rounded-lg p-1.5 text-muted hover:bg-surfacehover hover:text-app" title="Close">
            <X size={16} />
          </button>
        </div>

        <div className="px-3 pb-1 text-[0.75rem] font-semibold uppercase tracking-wider text-faint">Chats</div>
        <div className="flex-1 space-y-0.5 overflow-y-auto px-2 pb-4">
          {conversations.length === 0 && (
            <div className="px-2 py-3 text-sm text-muted">No chats yet.</div>
          )}
          {conversations.map((c) => (
            <div
              key={c.id}
              className={cn(
                'group flex items-center gap-1 rounded-lg px-2 py-2 text-sm transition-colors',
                c.id === currentId ? 'bg-brand-blue/15 text-app' : 'text-soft hover:bg-surfacehover',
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
                    onClose()
                  }}
                  className="flex min-w-0 flex-1 items-center gap-2 text-left"
                  title={c.title}
                >
                  <MessageSquare size={14} className="shrink-0 text-muted" />
                  <span className="truncate">{c.title || 'New chat'}</span>
                </button>
              )}
              <button
                onClick={() => {
                  setEditingId(c.id)
                  setEditTitle(c.title)
                }}
                className="shrink-0 rounded p-1 text-muted opacity-0 hover:bg-surface2 hover:text-app group-hover:opacity-100"
                title="Rename chat"
              >
                <Pencil size={12} />
              </button>
              <button
                onClick={() => onDeleteConversation(c.id)}
                className="shrink-0 rounded p-1 text-muted opacity-0 hover:bg-surface2 hover:text-red-400 group-hover:opacity-100"
                title="Delete chat"
              >
                <Trash2 size={13} />
              </button>
            </div>
          ))}
        </div>
      </aside>
    </>
  )
}
