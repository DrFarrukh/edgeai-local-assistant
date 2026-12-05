"""Local speech-to-text using faster-whisper (CUDA GPU with CPU fallback)."""

import asyncio
import ctypes
import io
import logging
import os
import wave
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_whisper_model = None
DEFAULT_WHISPER_MODEL = "base.en"
TARGET_SAMPLE_RATE = 16000


def _preload_cuda12_libs() -> None:
    cuda12_dir = Path("/usr/local/lib/ollama/cuda_v12")
    for name in ("libcublasLt.so.12", "libcublas.so.12"):
        lib = cuda12_dir / name
        if lib.exists():
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        model_name = os.getenv("WHISPER_MODEL", "").strip() or DEFAULT_WHISPER_MODEL
        _preload_cuda12_libs()
        try:
            _whisper_model = WhisperModel(model_name, device="cuda", compute_type="float16")
            logger.info("Loaded Whisper %s on CUDA GPU", model_name)
        except Exception as exc:
            logger.warning("Whisper CUDA unavailable (%s), falling back to CPU", exc)
            _whisper_model = WhisperModel(model_name, device="cpu", compute_type="int8")
    return _whisper_model


def _wav_bytes_to_float32_16k(audio_bytes: bytes) -> np.ndarray | None:
    """Decode PCM WAV bytes to 16 kHz mono float32 ndarray (avoids PyAV version issues)."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
    except wave.Error:
        return None

    if sampwidth == 2:
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return None

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    if rate != TARGET_SAMPLE_RATE and len(samples) > 0:
        target_len = max(1, int(round(len(samples) * TARGET_SAMPLE_RATE / rate)))
        src_x = np.linspace(0.0, 1.0, len(samples), endpoint=False)
        dst_x = np.linspace(0.0, 1.0, target_len, endpoint=False)
        samples = np.interp(dst_x, src_x, samples).astype(np.float32)

    return samples


def _transcribe_sync(audio_bytes: bytes) -> str:
    model = _get_whisper_model()
    audio_input = _wav_bytes_to_float32_16k(audio_bytes)
    if audio_input is None:
        audio_input = io.BytesIO(audio_bytes)
    segments, _ = model.transcribe(audio_input, beam_size=5, vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()


async def transcribe_audio(audio_bytes: bytes) -> str:
    """Transcribe audio bytes to text using local faster-whisper."""
    if not audio_bytes:
        return ""
    return await asyncio.to_thread(_transcribe_sync, audio_bytes)
