"""Text-to-speech via local Kokoro ONNX or Google Vertex AI Gemini TTS."""

import asyncio
import base64
import io
import os
import re
import wave
from pathlib import Path
from typing import Optional

import httpx
import numpy as np

from .search_client import _get_vertex_access_token, _get_vertex_project

DEFAULT_VERTEX_TTS_MODEL = "gemini-2.5-flash-preview-tts"
DEFAULT_TTS_SAMPLE_RATE = 24000
DEFAULT_KOKORO_DIR = Path.home() / ".cache" / "kokoro-onnx"
_kokoro_instance = None

_EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)


def _split_table_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [cell.strip() for cell in line.split("|")]


def _table_to_prose(text: str) -> str:
    """Convert markdown tables into natural spoken sentences, one per row.

    Example row -> column mapping becomes:
      "<first column>: <header2> is "<cell2>". <header3> is "<cell3>"."
    Headers are used to phrase the sentence so it reads naturally rather than
    as a run-on list of bare cells.
    """
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if "|" in line and i + 1 < len(lines) and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]) and "-" in lines[i + 1]:
            headers = _split_table_row(line)
            i += 2  # skip header + separator
            while i < len(lines) and "|" in lines[i] and not re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i]):
                cells = _split_table_row(lines[i])
                if any(cells):
                    out.append(_row_to_sentence(headers, cells))
                i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def _clean_cell(text: str) -> str:
    """Strip inline markdown/citations from a single table cell."""
    text = _EMOJI_RE.sub("", text or "")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[[^\]]*\]", "", text)  # citations [3], [1, 6]
    text = re.sub(r"[`*_~]+", "", text)
    return re.sub(r"\s+", " ", text).strip().strip(" .,;:")


def _short_header(header: str) -> str:
    """Collapse a verbose header to a short spoken name.

    '🍠 EEG (Electroencephalography)' -> 'EEG'; 'Primary Goal' -> 'primary goal'.
    """
    s = _clean_cell(header)
    s = re.sub(r"\s*\([^)]*\)\s*", " ", s).strip()
    words = s.split()
    if len(words) > 3:
        s = " ".join(words[:3])
    if len(words) == 1 and s and not re.match(r"^[A-Z0-9]{2,}$", s):
        s = s.lower()
    return s


def _row_to_sentence(headers: list[str], cells: list[str]) -> str:
    vals = [_clean_cell(c) for c in cells]
    heads = [_short_header(h) for h in headers]
    vals += [""] * (len(heads) - len(vals))
    label = vals[0]
    # Build "<label>. For <head1>: <v1>. For <head2>: <v2>." — row-major, no
    # noisy per-row repetition of the full header text.
    parts: list[str] = []
    for k in range(1, len(heads)):
        value = vals[k].replace('"', "").strip()
        if not value:
            continue
        head = heads[k]
        parts.append(f"{head}: {value}." if head else f"{value}.")
    if not parts:
        return f"{label}." if label else ""
    return f"{label}. {' '.join(parts)}" if label else " ".join(parts)


def _row_label_and_values(cells: list[str]) -> tuple[str, list[str]]:
    vals = [_clean_cell(c) for c in cells]
    return (vals[0] if vals else ""), vals[1:]


def clean_text_for_speech(text: str) -> str:
    """Strip emojis and markdown punctuation so TTS reads natural prose."""
    text = text or ""
    # Convert markdown tables into natural spoken sentences first.
    text = _table_to_prose(text)
    cleaned = _EMOJI_RE.sub("", text)
    # Any leftover pipe fragments (non-table rows) are flattened to spaces.
    cleaned = re.sub(r"(?m)^\s*\|?[\s:|-]*\|[\s:|-]*$", "", cleaned)  # separator rows
    cleaned = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", "", cleaned)  # horizontal rules (---, ***, ___)
    cleaned = re.sub(r"\|\s*", " ", cleaned).replace("|", " ")
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)  # markdown links -> text
    cleaned = re.sub(r"\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]", "", cleaned)  # citations [1] / [1, 2] / [1-3]
    cleaned = re.sub(r"【[^】]*】", "", cleaned)  # fullwidth citations 【1】
    cleaned = re.sub(r"\[\s*\d[\d,\s\u2013-]*\]", "", cleaned)  # any leftover numeric bracket
    # Headings become their own sentence so the speaker pauses before the body.
    cleaned = re.sub(
        r"(?m)^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$",
        lambda m: re.sub(r"[`*_]", "", m.group(1)).rstrip(" .!?:;,") + ".",
        cleaned,
    )
    cleaned = re.sub(r"[`*_~#>]+", "", cleaned)  # markdown markers
    cleaned = cleaned.replace("\u258c", "")  # streaming cursor ▌
    # Drop any leftover control/symbol noise that would be read aloud.
    cleaned = re.sub(r"[\u2500-\u25FF\u2B00-\u2BFF]+", "", cleaned)
    # Turn "(brain waves)" into ", which are brain waves" so brackets aren't read.
    cleaned = _parens_to_clauses(cleaned)
    # Collapse spaces/tabs but PRESERVE newlines as paragraph/row boundaries so
    # the speaker can insert natural pauses between rows and sections.
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" +([.!?;:])", r"\1", cleaned)  # no space before punctuation
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()
    # Spell short all-caps acronyms letter-by-letter (EEG -> E E G) so TTS does
    # not read them as a word ("eeg"). Thin spaces keep them as separate letters.
    cleaned = _spell_acronyms(cleaned)
    # If nothing but punctuation/symbols remain, return empty (caller skips it).
    if not re.search(r"[^\W\d_]", cleaned) and not re.search(r"\d", cleaned):
        return ""
    return cleaned


_PRONOUNCED_ACRONYMS = {
    "NASA", "SCUBA", "RADAR", "LASER", "NATO", "UNESCO", "OPEC", "FIFA", "UEFA",
    "SIM", "RAM", "ROM", "BLOB", "GPU", "CPU", "URL", "HTTP", "HTTPS", "API", "SQL",
}


def _spell_acronyms(text: str) -> str:
    """Insert thin spaces between the letters of short all-caps acronyms."""

    def repl(m: "re.Match[str]") -> str:
        token = m.group(0)
        if token in _PRONOUNCED_ACRONYMS:
            return token
        return " ".join(token)

    return re.sub(r"\b[A-Z]{2,5}\b", repl, text)


_PLURAL_HINT = re.compile(
    r"(?:[a-z]{2,}s|waves|signals|values|results|cells|nerves|muscles|electrodes)\b\.?$",
    re.IGNORECASE,
)
_ADVERB_RE = re.compile(r"^[a-z]+ly$")


def _parens_to_clauses(text: str) -> str:
    """Convert parenthetical asides into natural spoken clauses.

    "the brain (brain waves)"     -> "the brain, which are brain waves"
    "cortex (the brain)"          -> "cortex, which is the brain"
    "seizures (e.g., epilepsy) …" -> "seizures, for example, epilepsy, …"
    "sensors (electrodes) are …"  -> "sensors, which are electrodes, are …"
    """

    def repl(m: "re.Match[str]") -> str:
        inner = (m.group(2) or "").strip()
        post = m.group(3) or ""
        following = m.group(4) or ""
        if not inner:
            return " "
        lead = ""
        rest = inner
        if re.match(r"^(?:e\.g\.|eg\.?)\s*,?\s*", inner, re.IGNORECASE):
            lead = "for example, "
            rest = re.sub(r"^(?:e\.g\.|eg\.?)\s*,?\s*", "", inner, flags=re.IGNORECASE)
        elif re.match(r"^(?:i\.e\.|ie\.?)\s*,?\s*", inner, re.IGNORECASE):
            lead = "that is, "
            rest = re.sub(r"^(?:i\.e\.|ie\.?)\s*,?\s*", "", inner, flags=re.IGNORECASE)
        elif re.match(r"^(?:aka|a\.k\.a\.|also known as|also called)\b\s*", inner, re.IGNORECASE):
            lead = "also known as "
            rest = re.sub(r"^(?:aka|a\.k\.a\.|also known as|also called)\b\s*", "", inner, flags=re.IGNORECASE)
        if not lead and _ADVERB_RE.match(inner):
            return ", {}, ,{}".format(inner, post or " ") + following
        plural = bool(_PLURAL_HINT.search(rest))
        clause = ", {}{}".format(lead, rest) if lead else ", which {} {}".format("are" if plural else "is", rest)
        continues = bool(following) and not re.match(r"^[.!?;:,)]", following)
        return "{}{}{}{}".format(clause, "," if continues else "", post or " ", following)

    return re.sub(r"(\s*)\(([^()]{1,120})\)(\s*)(\S*)", repl, text)


def _pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = DEFAULT_TTS_SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _parse_sample_rate(mime_type: str) -> int:
    match = re.search(r"rate=(\d+)", mime_type or "")
    return int(match.group(1)) if match else DEFAULT_TTS_SAMPLE_RATE


async def synthesize_vertex_tts(text: str, voice: str = "Aoede") -> bytes:
    """Synthesize natural speech using Vertex AI Gemini TTS and return WAV bytes."""
    project = await asyncio.to_thread(_get_vertex_project)
    location = (
        os.getenv("VERTEX_TTS_LOCATION", "").strip()
        or os.getenv("VERTEX_LOCATION", "").strip()
        or "global"
    )
    model = os.getenv("VERTEX_TTS_MODEL", "").strip() or DEFAULT_VERTEX_TTS_MODEL
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    url = (
        f"https://{host}/v1/projects/{project}/locations/{location}"
        f"/publishers/google/models/{model}:generateContent"
    )

    payload = {
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice or "Aoede"}
                }
            },
        },
    }

    token = await asyncio.to_thread(_get_vertex_access_token, False)
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            url,
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
        )
        if response.status_code == 401:
            token = await asyncio.to_thread(_get_vertex_access_token, True)
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
            )
        response.raise_for_status()
        data = response.json()

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Vertex AI TTS returned no candidates")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    for part in parts:
        inline = part.get("inlineData") or {}
        b64_audio = inline.get("data")
        if b64_audio:
            raw_bytes = base64.b64decode(b64_audio)
            mime_type = inline.get("mimeType", "")
            if "wav" in mime_type.lower():
                return raw_bytes
            return _pcm16_to_wav(raw_bytes, _parse_sample_rate(mime_type))

    raise RuntimeError("Vertex AI TTS response contained no audio data")


def _get_kokoro():
    global _kokoro_instance
    if _kokoro_instance is None:
        from kokoro_onnx import Kokoro

        model_dir = Path(os.getenv("KOKORO_MODEL_DIR", str(DEFAULT_KOKORO_DIR)))
        model_path = model_dir / "kokoro-v1.0.onnx"
        voices_path = model_dir / "voices-v1.0.bin"
        if not model_path.exists() or not voices_path.exists():
            raise RuntimeError(
                f"Kokoro model files not found in {model_dir} "
                "(expected kokoro-v1.0.onnx and voices-v1.0.bin)"
            )
        _kokoro_instance = Kokoro(str(model_path), str(voices_path))
    return _kokoro_instance


def _synthesize_kokoro_sync(text: str, voice: Optional[str] = "af_heart") -> bytes:
    kokoro = _get_kokoro()
    samples, sample_rate = kokoro.create(
        text,
        voice=voice or "af_heart",
        speed=1.0,
        lang="en-us",
    )
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    return _pcm16_to_wav(pcm16, int(sample_rate))


async def synthesize_kokoro_tts(text: str, voice: Optional[str] = "af_heart") -> bytes:
    """Synthesize natural speech 100% locally using Kokoro ONNX and return WAV bytes."""
    return await asyncio.to_thread(_synthesize_kokoro_sync, text, voice)
