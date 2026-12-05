/**
 * Gapless streaming TTS player.
 *
 * The backend streams one complete WAV file per sentence as base64 chunks.
 * Playing each chunk as its own <audio> element causes gaps, overlap and
 * "double voice" artifacts. Instead we decode each WAV with the Web Audio API
 * and schedule the resulting buffers back-to-back on the audio clock, which is
 * sample-accurate and gap-free.
 */
export class TtsPlayer {
  private ctx: AudioContext | null = null
  private playhead = 0
  private pending = 0
  private sources = new Set<AudioBufferSourceNode>()
  private paused = false
  private pausedAt = 0

  private ensureCtx(): AudioContext {
    if (!this.ctx) {
      const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
      this.ctx = new Ctx()
    }
    if (this.ctx.state === 'suspended') void this.ctx.resume()
    return this.ctx
  }

  /** Enqueue a base64-encoded WAV chunk for gapless playback. */
  async enqueue(base64: string): Promise<void> {
    try {
      const ctx = this.ensureCtx()
      const bytes = base64ToBytes(base64)
      const arrayBuffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer
      const buffer = await ctx.decodeAudioData(arrayBuffer)
      if (this.paused) {
        this.pending += 1
        // While paused, hold chunks until resume() is called.
        this.held.push(buffer)
        return
      }
      this.schedule(buffer)
    } catch {
      /* ignore undecodable chunk */
    }
  }

  private held: AudioBuffer[] = []

  private schedule(buffer: AudioBuffer) {
    const ctx = this.ensureCtx()
    const src = ctx.createBufferSource()
    src.buffer = buffer
    src.connect(ctx.destination)
    const startAt = Math.max(ctx.currentTime + 0.05, this.playhead)
    src.start(startAt)
    this.playhead = startAt + buffer.duration
    this.sources.add(src)
    src.onended = () => this.sources.delete(src)
  }

  pause() {
    if (this.paused) return
    const ctx = this.ensureCtx()
    this.paused = true
    this.pausedAt = ctx.currentTime
    void ctx.suspend()
  }

  resume() {
    if (!this.paused) return
    const ctx = this.ensureCtx()
    this.paused = false
    void ctx.resume()
    // Re-anchor the playhead: shift by however long we were suspended.
    const delta = ctx.currentTime - this.pausedAt
    this.playhead += Math.max(0, delta)
    // Flush any chunks held while paused.
    const held = this.held
    this.held = []
    for (const b of held) this.schedule(b)
  }

  /** Stop everything and release the audio context. */
  stop() {
    this.sources.forEach((s) => {
      try {
        s.stop()
      } catch {
        /* already stopped */
      }
    })
    this.sources.clear()
    this.held = []
    this.pending = 0
    this.playhead = 0
    if (this.ctx && this.ctx.state === 'suspended') {
      void this.ctx.resume()
    }
    this.paused = false
  }

  /** Approximate remaining buffered audio, in seconds. */
  remaining(): number {
    if (!this.ctx) return 0
    return Math.max(0, this.playhead - this.ctx.currentTime)
  }

  get isPaused() {
    return this.paused
  }
}

function base64ToBytes(b64: string): Uint8Array {
  const binary = atob(b64)
  const len = binary.length
  const bytes = new Uint8Array(len)
  for (let i = 0; i < len; i++) bytes[i] = binary.charCodeAt(i)
  return bytes
}
