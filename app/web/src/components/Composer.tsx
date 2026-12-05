import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { ArrowUp, Mic, X, Square, ImageIcon, AudioLines, Loader2, Plus } from 'lucide-react'
import { isAudioFile, float32ToWav, blobToBase64 } from '../lib/utils'
import { transcribeAudio } from '../lib/api'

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
  const [transcribing, setTranscribing] = useState(false)
  const [liveCaption, setLiveCaption] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)
  const audioInputRef = useRef<HTMLInputElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const timerRef = useRef<number | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)
  const analyserRef = useRef<AnalyserNode | null>(null)
  const pcmRef = useRef<Float32Array[]>([])
  const sampleRateRef = useRef(48000)
  const sttTimerRef = useRef<number | null>(null)
  const captionBaseRef = useRef('') // typed text at record start (kept intact)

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


  // Merge accumulated PCM chunks into one Float32Array.
  const mergedPcm = () => {
    const parts = pcmRef.current
    if (!parts.length) return new Float32Array(0)
    let len = 0
    for (const p of parts) len += p.length
    const out = new Float32Array(len)
    let off = 0
    for (const p of parts) {
      out.set(p, off)
      off += p.length
    }
    return out
  }

  // Send the audio captured so far to the transcriber for a live partial caption.
  const transcribeSoFar = async () => {
    if (!pcmRef.current.length) return
    try {
      setTranscribing(true)
      const wav = float32ToWav(mergedPcm(), sampleRateRef.current)
      const b64 = await blobToBase64(wav)
      const t = (await transcribeAudio(b64)).trim()
      if (t) {
        setLiveCaption(t)
        // Show the live transcript in the textarea, keeping any typed prefix.
        setText(() => captionBaseRef.current + (captionBaseRef.current ? ' ' : '') + t)
      }
    } catch {
      /* ignore transient errors */
    } finally {
      setTranscribing(false)
    }
  }

  const drawWaveform = (canvas: HTMLCanvasElement, analyser: AnalyserNode) => {
    const ctx2d = canvas.getContext('2d')
    if (!ctx2d) return
    const data = new Uint8Array(analyser.frequencyBinCount)
    const render = () => {
      if (!analyserRef.current) return
      analyser.getByteTimeDomainData(data)
      const w = canvas.width
      const h = canvas.height
      ctx2d.clearRect(0, 0, w, h)
      ctx2d.lineWidth = 2
      const grad = ctx2d.createLinearGradient(0, 0, w, 0)
      grad.addColorStop(0, '#4285f4')
      grad.addColorStop(0.5, '#9b72cb')
      grad.addColorStop(1, '#d96570')
      ctx2d.strokeStyle = grad
      ctx2d.beginPath()
      const slice = w / data.length
      for (let i = 0; i < data.length; i++) {
        const v = (data[i] - 128) / 128
        const y = h / 2 + v * (h / 2) * 0.9
        const x = i * slice
        if (i === 0) ctx2d.moveTo(x, y)
        else ctx2d.lineTo(x, y)
      }
      ctx2d.stroke()
      if (analyserRef.current) requestAnimationFrame(render)
    }
    render()
  }
  const canvasRef = useRef<HTMLCanvasElement>(null)

  const stopRecording = (discard = false) => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }
    if (sttTimerRef.current) {
      window.clearInterval(sttTimerRef.current)
      sttTimerRef.current = null
    }
    setRecordSecs(0)
    setRecording(false)
    analyserRef.current = null
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    void audioCtxRef.current?.close().catch(() => {})
    audioCtxRef.current = null
    if (discard) {
      pcmRef.current = []
      setLiveCaption('')
      return
    }
    // Final transcription pass once recording stops.
    void transcribeSoFar()
  }

  const startRecording = async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      audioInputRef.current?.click()
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      streamRef.current = stream
      const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
      const audioCtx = new Ctx()
      audioCtxRef.current = audioCtx
      sampleRateRef.current = audioCtx.sampleRate
      const source = audioCtx.createMediaStreamSource(stream)
      const analyser = audioCtx.createAnalyser()
      analyser.fftSize = 1024
      analyserRef.current = analyser
      source.connect(analyser)
      // ScriptProcessor captures raw PCM for WAV encoding + live transcription.
      const processor = audioCtx.createScriptProcessor(4096, 1, 1)
      pcmRef.current = []
      processor.onaudioprocess = (e) => {
        const input = e.inputBuffer.getChannelData(0)
        pcmRef.current.push(new Float32Array(input))
      }
      source.connect(processor)
      processor.connect(audioCtx.destination)

      captionBaseRef.current = text.trim()
      setLiveCaption('')
      setRecording(true)
      setRecordSecs(0)
      timerRef.current = window.setInterval(() => setRecordSecs((s) => s + 1), 1000)
      // Live transcription every ~1.3s (Claude-style streaming caption).
      sttTimerRef.current = window.setInterval(() => void transcribeSoFar(), 1300)
      // Canvas mounts after the recording state renders; start drawing next frame.
      requestAnimationFrame(() => {
        if (canvasRef.current && analyserRef.current) drawWaveform(canvasRef.current, analyser)
      })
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
      {/* Gemini-style single rounded pill */}
      <div className="flex items-center gap-1.5 rounded-full border border-line bg-surface px-2 py-1.5 shadow-lg shadow-black/20 focus-within:border-brand-blue/40">
        <input ref={fileRef} type="file" accept={ACCEPT} multiple hidden onChange={(e) => { addFiles(e.target.files); e.target.value = '' }} />
        <input ref={audioInputRef} type="file" accept="audio/*" hidden onChange={(e) => { addFiles(e.target.files); e.target.value = '' }} />

        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          disabled={disabled}
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-muted hover:bg-surfacehover hover:text-soft transition-colors disabled:opacity-40"
          title="Add files (image / audio)"
        >
          <Plus size={20} />
        </button>

        {recording ? (
          <div className="flex min-w-0 flex-1 items-center gap-2 px-1">
            <canvas ref={canvasRef} width={240} height={26} className="h-[26px] min-w-0 flex-1" />
            <span className="shrink-0 font-mono text-xs text-red-400">
              {Math.floor(recordSecs / 60)}:{(recordSecs % 60).toString().padStart(2, '0')}
            </span>
          </div>
        ) : (
          <textarea
            ref={textareaRef}
            value={text}
            onChange={(e) => { setText(e.target.value); autoGrow(e.target) }}
            onKeyDown={onKeyDown}
            rows={1}
            disabled={disabled}
            placeholder="Ask anything, or attach an image / audio…"
            className="max-h-[200px] min-w-0 flex-1 resize-none bg-transparent py-2 text-[1rem] text-soft placeholder:text-faint outline-none disabled:opacity-50"
          />
        )}

        {/* While recording: stop (next to mic). While streaming: stop. Else: mic / send. */}
        {recording ? (
          <>
            <button
              type="button"
              onClick={() => stopRecording()}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-surfacehover text-app hover:bg-surface2 transition-colors"
              title="Stop dictation"
            >
              <Square size={14} fill="currentColor" />
            </button>
            <button
              type="button"
              onClick={() => { stopRecording(); setTimeout(() => textareaRef.current?.focus(), 0) }}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-brand-blue text-white hover:bg-brand-blue/90 transition-colors"
              title="Use transcript"
            >
              <ArrowUp size={18} />
            </button>
          </>
        ) : streaming ? (
          <button
            type="button"
            onClick={onStop}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-red-500/80 text-white hover:bg-red-500 transition-colors"
            title="Stop generating"
          >
            <Square size={14} fill="currentColor" />
          </button>
        ) : text.trim() || attachments.length ? (
          <button
            type="button"
            onClick={submit}
            disabled={disabled}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-brand-blue text-white hover:bg-brand-blue/90 transition-colors"
            title="Send"
          >
            <ArrowUp size={18} />
          </button>
        ) : (
          <button
            type="button"
            onClick={toggleRecording}
            disabled={disabled}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-muted hover:bg-surfacehover hover:text-soft transition-colors disabled:opacity-40"
            title="Use microphone"
          >
            <Mic size={18} />
          </button>
        )}
      </div>
      {recording && (
        <div className="mt-1.5 flex items-center gap-2 px-3 text-xs text-muted">
          <span className="h-2 w-2 animate-pulse rounded-full bg-red-500" />
          {transcribing ? <Loader2 size={12} className="animate-spin" /> : null}
          <span className="truncate">{liveCaption || (transcribing ? 'Transcribing…' : 'Listening… speak now')}</span>
        </div>
      )}
    </div>
  )
}
