import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { ArrowUp, Paperclip, Mic, MicOff, X, Square, ImageIcon, AudioLines } from 'lucide-react'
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
  const [recording, setRecording] = useState(false)
  const [recordSecs, setRecordSecs] = useState(0)
  const fileRef = useRef<HTMLInputElement>(null)
  const audioInputRef = useRef<HTMLInputElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const streamRef = useRef<MediaStream | null>(null)
  const timerRef = useRef<number | null>(null)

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

  const addAudioBlob = (blob: Blob, ext = 'webm') => {
    const file = new File([blob], `recording-${Date.now()}.${ext}`, { type: blob.type || 'audio/webm' })
    setAttachments((prev) => [...prev, { id: crypto.randomUUID(), file, isAudio: true }])
  }

  const stopRecording = (discard = false) => {
    const rec = recorderRef.current
    recorderRef.current = null
    if (timerRef.current) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }
    setRecordSecs(0)
    setRecording(false)
    if (rec && rec.state !== 'inactive') {
      if (discard) {
        rec.onstop = null
      }
      rec.stop()
    }
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
  }

  const startRecording = async () => {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      // Fallback: audio file picker if the browser can't record.
      audioInputRef.current?.click()
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      streamRef.current = stream
      const mime = MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : ''
      const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined)
      chunksRef.current = []
      rec.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data)
      }
      rec.onstop = () => {
        if (chunksRef.current.length) {
          addAudioBlob(new Blob(chunksRef.current, { type: mime || 'audio/webm' }))
        }
        chunksRef.current = []
      }
      recorderRef.current = rec
      rec.start()
      setRecording(true)
      setRecordSecs(0)
      timerRef.current = window.setInterval(() => setRecordSecs((s) => s + 1), 1000)
    } catch {
      // Permission denied or unavailable — fall back to file picker.
      audioInputRef.current?.click()
    }
  }

  const toggleRecording = () => {
    if (recording) stopRecording()
    else void startRecording()
  }

  // Stop any active recording when disabled (e.g., while streaming).
  useEffect(() => {
    if (disabled && recording) stopRecording(true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [disabled])

  useEffect(() => () => stopRecording(true), []) // eslint-disable-line react-hooks/exhaustive-deps

  const submit = () => {
    const trimmed = text.trim()
    if (!trimmed && attachments.length === 0) return
    if (disabled || streaming) return
    onSend(trimmed, attachments)
    setAttachments([])
    setText('')
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
      // Keep focus so the cursor stays in the box after sending.
      textareaRef.current.focus()
    }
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
              className="group relative flex items-center gap-2 rounded-lg border border-linestrong bg-surface2 px-2 py-1.5"
            >
              {a.isAudio ? (
                <AudioLines size={15} className="text-brand-purple shrink-0" />
              ) : a.preview ? (
                <img src={a.preview} alt="" className="h-8 w-8 rounded object-cover" />
              ) : (
                <ImageIcon size={15} className="text-brand-blue shrink-0" />
              )}
              <span className="max-w-[120px] truncate text-xs text-soft">{a.file.name}</span>
              <button
                onClick={() => removeAttachment(a.id)}
                className="ml-1 rounded-full p-0.5 text-muted hover:bg-surfacehover hover:text-soft"
              >
                <X size={12} />
              </button>
            </div>
          ))}
        </div>
      )}
      <div className="flex items-end gap-2 rounded-2xl border border-linestrong bg-surface px-2.5 py-2 shadow-lg shadow-black/30 focus-within:border-brand-blue/40">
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
        <input
          ref={audioInputRef}
          type="file"
          accept="audio/*"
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
          className="rounded-lg p-2 text-muted hover:bg-surfacehover hover:text-soft transition-colors disabled:opacity-40"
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
          className="max-h-[200px] flex-1 resize-none bg-transparent py-2 text-[0.95rem] text-soft placeholder:text-faint outline-none disabled:opacity-50"
        />
        {recording && (
          <span className="flex items-center gap-1.5 rounded-lg bg-red-500/15 px-2 py-1 text-xs text-red-400">
            <span className="h-2 w-2 animate-pulse rounded-full bg-red-500" />
            {Math.floor(recordSecs / 60)}:{(recordSecs % 60).toString().padStart(2, '0')}
          </span>
        )}
        <button
          type="button"
          onClick={toggleRecording}
          disabled={disabled}
          className={cn(
            'rounded-lg p-2 transition-colors disabled:opacity-40',
            recording
              ? 'bg-red-500/20 text-red-500'
              : 'text-muted hover:bg-surfacehover hover:text-soft',
          )}
          title={recording ? 'Stop recording' : 'Record voice message'}
        >
          {recording ? <MicOff size={18} /> : <Mic size={18} />}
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
                : 'bg-surfacehover text-faint',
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
