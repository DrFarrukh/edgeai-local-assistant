import { useRef, useState, type KeyboardEvent } from 'react'
import { ArrowUp, Paperclip, Mic, X, Square, ImageIcon, AudioLines } from 'lucide-react'
import { cn, isAudioFile } from '../lib/utils'

export interface PendingAttachment {
  id: string
  file: File
  isAudio: boolean
  preview?: string
}

interface ComposerProps {
  onSend: (text: string, attachments: PendingAttachment[]) => void
  disabled?: boolean
  streaming?: boolean
  onStop?: () => void
}

const ACCEPT = 'image/png,image/jpeg,image/webp,image/gif,audio/wav,audio/mpeg,audio/mp4,audio/ogg,audio/webm'

export function Composer({ onSend, disabled, streaming, onStop }: ComposerProps) {
  const [text, setText] = useState('')
  const [attachments, setAttachments] = useState<PendingAttachment[]>([])
  const fileRef = useRef<HTMLInputElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  const addFiles = (files: FileList | null) => {
    if (!files) return
    const next: PendingAttachment[] = []
    for (const file of Array.from(files)) {
      const isAudio = isAudioFile(file)
      const att: PendingAttachment = {
        id: crypto.randomUUID(),
        file,
        isAudio,
      }
      if (!isAudio) att.preview = URL.createObjectURL(file)
      next.push(att)
    }
    setAttachments((prev) => [...prev, ...next])
  }

  const removeAttachment = (id: string) => {
    setAttachments((prev) => {
      const target = prev.find((a) => a.id === id)
      if (target?.preview) URL.revokeObjectURL(target.preview)
      return prev.filter((a) => a.id !== id)
    })
  }

  const submit = () => {
    const trimmed = text.trim()
    if (!trimmed && attachments.length === 0) return
    if (disabled) return
    onSend(trimmed, attachments)
    setAttachments([])
    setText('')
    if (textareaRef.current) textareaRef.current.style.height = 'auto'
  }

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submit()
    }
  }

  const autoGrow = (el: HTMLTextAreaElement) => {
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`
  }

  return (
    <div className="mx-auto w-full max-w-3xl px-4 pb-4">
      {attachments.length > 0 && (
        <div className="mb-2 flex flex-wrap gap-2">
          {attachments.map((a) => (
            <div
              key={a.id}
              className="group relative flex items-center gap-2 rounded-lg border border-white/12 bg-white/[0.05] px-2 py-1.5"
            >
              {a.isAudio ? (
                <AudioLines size={15} className="text-brand-purple shrink-0" />
              ) : a.preview ? (
                <img src={a.preview} alt="" className="h-8 w-8 rounded object-cover" />
              ) : (
                <ImageIcon size={15} className="text-brand-blue shrink-0" />
              )}
              <span className="max-w-[120px] truncate text-xs text-white/70">{a.file.name}</span>
              <button
                onClick={() => removeAttachment(a.id)}
                className="ml-1 rounded-full p-0.5 text-white/40 hover:bg-white/10 hover:text-white/80"
              >
                <X size={12} />
              </button>
            </div>
          ))}
        </div>
      )}
      <div className="flex items-end gap-2 rounded-2xl border border-white/12 bg-[#12151c] px-2.5 py-2 shadow-lg shadow-black/30 focus-within:border-brand-blue/40">
        <input
          ref={fileRef}
          type="file"
          accept={ACCEPT}
          multiple
          hidden
          onChange={(e) => {
            addFiles(e.target.files)
            e.target.value = ''
          }}
        />
        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          disabled={disabled}
          className="rounded-lg p-2 text-white/45 hover:bg-white/8 hover:text-white/80 transition-colors disabled:opacity-40"
          title="Attach image or audio"
        >
          <Paperclip size={18} />
        </button>
        <textarea
          ref={textareaRef}
          value={text}
          onChange={(e) => {
            setText(e.target.value)
            autoGrow(e.target)
          }}
          onKeyDown={onKeyDown}
          rows={1}
          disabled={disabled}
          placeholder="Type your message, or attach an image / audio clip…"
          className="max-h-[200px] flex-1 resize-none bg-transparent py-2 text-[0.95rem] text-white/90 placeholder:text-white/35 outline-none disabled:opacity-50"
        />
        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          disabled={disabled}
          className="rounded-lg p-2 text-white/45 hover:bg-white/8 hover:text-white/80 transition-colors disabled:opacity-40"
          title="Record / attach audio"
        >
          <Mic size={18} />
        </button>
        {streaming ? (
          <button
            type="button"
            onClick={onStop}
            className="flex h-9 w-9 items-center justify-center rounded-xl bg-red-500/80 text-white hover:bg-red-500 transition-colors"
            title="Stop"
          >
            <Square size={14} fill="currentColor" />
          </button>
        ) : (
          <button
            type="button"
            onClick={submit}
            disabled={disabled || (!text.trim() && attachments.length === 0)}
            className={cn(
              'flex h-9 w-9 items-center justify-center rounded-xl transition-colors',
              text.trim() || attachments.length
                ? 'bg-brand-blue text-white hover:bg-brand-blue/90'
                : 'bg-white/8 text-white/30',
            )}
            title="Send"
          >
            <ArrowUp size={18} />
          </button>
        )}
      </div>
    </div>
  )
}
