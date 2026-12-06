import type { UIMessage } from '../components/MessageBubble'

export interface Conversation {
  id: string
  title: string
  messages: UIMessage[]
  updatedAt: number
  manualTitle?: boolean
}

const KEY = 'local-llm-conversations'
const CURRENT_KEY = 'local-llm-current-conversation'

export function loadConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(KEY)
    if (!raw) return []
    const list = JSON.parse(raw) as Conversation[]
    return Array.isArray(list) ? list : []
  } catch {
    return []
  }
}

export function saveConversations(list: Conversation[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(list))
  } catch {
    /* ignore quota errors */
  }
}

export function loadCurrentId(): string | null {
  try {
    return localStorage.getItem(CURRENT_KEY)
  } catch {
    return null
  }
}

export function saveCurrentId(id: string | null) {
  try {
    if (id) localStorage.setItem(CURRENT_KEY, id)
    else localStorage.removeItem(CURRENT_KEY)
  } catch {
    /* ignore */
  }
}

export function titleFromMessages(messages: UIMessage[]): string {
  const firstUser = messages.find((m) => m.role === 'user' && m.content.trim())
  const text = firstUser?.content.trim() || 'New chat'
  // Keep the provisional title short (≤4 words).
  const short = text.split(/\s+/).slice(0, 4).join(' ')
  return short.length > 60 ? short.slice(0, 60) + '…' : short
}
