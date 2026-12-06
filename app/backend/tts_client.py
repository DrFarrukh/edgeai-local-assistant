"""Text-to-speech via local Kokoro ONNX or Google Vertex AI Gemini TTS."""

import asyncio
import base64
import io
import os
import re
import wave
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import httpx
import numpy as np

from .search_client import _get_vertex_access_token, _get_vertex_project

DEFAULT_VERTEX_TTS_MODEL = "gemini-2.5-flash-preview-tts"
DEFAULT_TTS_SAMPLE_RATE = 24000
DEFAULT_KOKORO_DIR = Path.home() / ".cache" / "kokoro-onnx"
_kokoro_instance = None

_HEADING_SENTINEL = "\x00HEADING\x00"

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

# ---------------------------------------------------------------------------
# Citations & URLs
# ---------------------------------------------------------------------------

_RAW_URL_RE = re.compile(r"https?://[^\s<>()\[\]\"']+")
_STANDALONE_URL_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:[-*+•][ \t]+)?https?://\S+[ \t]*$"
)
_RAG_CITATION_RE = re.compile(
    r"\[\s*D\d+(?:\s*[,;–—-]\s*D?\d+)*\s*\]"
)
_NUMERIC_CITATION_RE = re.compile(
    r"\[\s*\d+(?:\s*[,–—-]\s*\d+)*\s*\]"
)
_FULLWIDTH_CITATION_RE = re.compile(r"【[^】]*】")


def _clean_urls(text: str) -> str:
    """Remove markdown images, unwrap markdown links, and clean raw URLs."""
    # Remove markdown image syntax ![alt](url) completely.
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    # Keep markdown link text [label](url) -> label.
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Strip standalone raw URL lines completely.
    text = _STANDALONE_URL_LINE_RE.sub("", text)

    # Replace inline raw URLs with just their clean hostname, preserving trailing punctuation.
    def _url_repl(m: "re.Match[str]") -> str:
        raw = m.group(0)
        trailing = ""
        while raw and raw[-1] in ".,;:!?":
            trailing = raw[-1] + trailing
            raw = raw[:-1]
        parsed = urlparse(raw)
        host = (parsed.hostname or "").strip()
        if host.lower().startswith("www."):
            host = host[4:]
        return f"{host}{trailing}" if host else trailing

    return _RAW_URL_RE.sub(_url_repl, text)


def _strip_citations(text: str) -> str:
    """Strip RAG citations ([D1], [D1, D2], [D1–D3]) and numeric citations ([1], [1-3], 【1】)."""
    text = _RAG_CITATION_RE.sub("", text)
    text = _FULLWIDTH_CITATION_RE.sub("", text)

    def _num_cite_repl(m: "re.Match[str]") -> str:
        # Preserve math intervals like "t \in [0, 1]" or "x ∈ [0, 1]".
        prefix = text[: m.start()]
        if re.search(r"(?:\\in|∈)\s*$", prefix):
            return m.group(0)
        return ""

    return _NUMERIC_CITATION_RE.sub(_num_cite_repl, text)


# ---------------------------------------------------------------------------
# Markdown Tables
# ---------------------------------------------------------------------------


def _split_table_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [cell.strip() for cell in line.split("|")]


def _clean_cell(text: str) -> str:
    """Strip decorative markdown/citations from a table cell while preserving math & code."""
    text = _EMOJI_RE.sub("", text or "")
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = _strip_citations(text)
    text = re.sub(r"\*\*|__|~~", "", text)
    return re.sub(r"\s+", " ", text).strip().strip(" .,;:")


def _short_header(header: str) -> str:
    """Collapse a verbose header to a short spoken name.

    'EEG (Electroencephalography)' -> 'EEG'; 'Primary Goal' -> 'primary goal'.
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


def _table_to_prose(text: str) -> str:
    """Convert markdown tables into natural spoken sentences, one per row."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if (
            "|" in line
            and i + 1 < len(lines)
            and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1])
            and "-" in lines[i + 1]
        ):
            headers = _split_table_row(line)
            i += 2  # skip header + separator
            while (
                i < len(lines)
                and "|" in lines[i]
                and not re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i])
            ):
                cells = _split_table_row(lines[i])
                if any(cells):
                    out.append(_row_to_sentence(headers, cells))
                i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Inline Code
# ---------------------------------------------------------------------------


def _clean_inline_code(text: str) -> str:
    """Unwrap inline backticks and make identifiers speakable."""

    def _repl(m: "re.Match[str]") -> str:
        inner = m.group(1)
        # Convert dotted attribute/module paths like scipy.signal.filtfilt -> scipy signal filtfilt
        # without touching numeric decimals like 3.14.
        inner = re.sub(r"(?<=[A-Za-z0-9_])\.(?=[A-Za-z_])", " ", inner)
        # Convert snake_case underscores inside code to spaces (snr_in -> snr in).
        inner = inner.replace("_", " ")
        return re.sub(r"[ \t]+", " ", inner).strip()

    return re.sub(r"`([^`\n]+)`", _repl, text)


# ---------------------------------------------------------------------------
# LaTeX & Math Cleaning
# ---------------------------------------------------------------------------

_CURRENCY_PREFIX_RE = re.compile(
    r"^\d[\d,]*(?:\.\d+)?(?:\s*[KMBTkmbt]\b)?(?:\s+|[),;:]|$)"
)
_MATH_INDICATOR_RE = re.compile(r"[\\^_=+×÷≤≥≠≈±∈→<>]")

_GREEK_AND_OPERATOR_LATEX: list[tuple[str, str]] = [
    (r"\\approx", " approximately "),
    (r"\\pm", " plus or minus "),
    (r"\\mp", " minus or plus "),
    (r"\\times", " times "),
    (r"\\cdot", " times "),
    (r"\\div", " divided by "),
    (r"\\leq?", " less than or equal to "),
    (r"\\geq?", " greater than or equal to "),
    (r"\\neq?", " not equal to "),
    (r"\\notin", " not in "),
    (r"\\in", " in "),
    (r"\\implies", " implies "),
    (r"\\Rightarrow", " implies "),
    (r"\\longrightarrow", " to "),
    (r"\\rightarrow", " to "),
    (r"\\to", " to "),
    (r"\\infty", " infinity "),
    (r"\\propto", " proportional to "),
    (r"\\equiv", " equivalent to "),
    (r"\\sim", " approximately "),
    (r"\\sum", " sum "),
    (r"\\prod", " product "),
    (r"\\int", " integral "),
    (r"\\partial", " partial "),
    (r"\\nabla", " nabla "),
    (r"\\Delta", " delta "),
    (r"\\delta", " delta "),
    (r"\\pi", " pi "),
    (r"\\Sigma", " sigma "),
    (r"\\sigma", " sigma "),
    (r"\\mu", " mu "),
    (r"\\Theta", " theta "),
    (r"\\theta", " theta "),
    (r"\\Omega", " omega "),
    (r"\\omega", " omega "),
    (r"\\alpha", " alpha "),
    (r"\\beta", " beta "),
    (r"\\Gamma", " gamma "),
    (r"\\gamma", " gamma "),
    (r"\\Lambda", " lambda "),
    (r"\\lambda", " lambda "),
    (r"\\varphi", " phi "),
    (r"\\Phi", " phi "),
    (r"\\phi", " phi "),
    (r"\\tau", " tau "),
    (r"\\varepsilon", " epsilon "),
    (r"\\epsilon", " epsilon "),
    (r"\\rho", " rho "),
    (r"\\eta", " eta "),
    (r"\\Psi", " psi "),
    (r"\\psi", " psi "),
    (r"\\chi", " chi "),
    (r"\\nu", " nu "),
    (r"\\kappa", " kappa "),
    (r"\\zeta", " zeta "),
    (r"\\xi", " xi "),
]

_UNICODE_MATH_MAP: list[tuple[str, str]] = [
    ("×", " times "),
    ("÷", " divided by "),
    ("±", " plus or minus "),
    ("≈", " approximately "),
    ("≤", " less than or equal to "),
    ("≥", " greater than or equal to "),
    ("≠", " not equal to "),
    ("∉", " not in "),
    ("∈", " in "),
    ("⇒", " implies "),
    ("→", " to "),
    ("∞", " infinity "),
    ("∑", " sum "),
    ("∫", " integral "),
    ("√", " square root of "),
    ("−", " minus "),
    ("π", " pi "),
    ("Δ", " delta "),
    ("δ", " delta "),
    ("σ", " sigma "),
    ("Σ", " sigma "),
    ("θ", " theta "),
    ("Θ", " theta "),
    ("ω", " omega "),
    ("Ω", " omega "),
    ("α", " alpha "),
    ("β", " beta "),
    ("γ", " gamma "),
    ("Γ", " gamma "),
    ("λ", " lambda "),
    ("Λ", " lambda "),
    ("φ", " phi "),
    ("ϕ", " phi "),
    ("Φ", " phi "),
]

_INTERVAL_UNIT_MAP = {
    "s": "seconds",
    "ms": "milliseconds",
    "µs": "microseconds",
    "μs": "microseconds",
    "ns": "nanoseconds",
    "Hz": "hertz",
    "kHz": "kilohertz",
    "MHz": "megahertz",
    "GHz": "gigahertz",
    "dB": "decibels",
    "m": "meters",
    "cm": "centimeters",
    "mm": "millimeters",
    "km": "kilometers",
    "V": "volts",
    "A": "amps",
    "W": "watts",
    "°C": "degrees Celsius",
    "K": "kelvin",
}


def _read_braced(text: str, pos: int) -> Optional[tuple[str, int]]:
    """Read a balanced {...} group starting at pos; return (inner, next_pos)."""
    if pos >= len(text) or text[pos] != "{":
        return None
    depth = 0
    i = pos
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[pos + 1 : i], i + 1
        i += 1
    return None


def _replace_frac_and_sqrt(text: str) -> str:
    """Recursively expand nested \\frac{a}{b}, \\sqrt[n]{x}, and \\sqrt{x}."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "\\":
            frac_m = re.match(r"\\(?:d|t)?frac\s*", text[i:])
            if frac_m:
                pos = i + frac_m.end()
                num = _read_braced(text, pos)
                if num is not None:
                    num_inner, pos2 = num
                    while pos2 < n and text[pos2].isspace():
                        pos2 += 1
                    den = _read_braced(text, pos2)
                    if den is not None:
                        den_inner, pos3 = den
                        num_clean = _replace_frac_and_sqrt(num_inner)
                        den_clean = _replace_frac_and_sqrt(den_inner)
                        out.append(f" {num_clean} over {den_clean} ")
                        i = pos3
                        continue
            sqrt_m = re.match(r"\\sqrt\s*", text[i:])
            if sqrt_m:
                pos = i + sqrt_m.end()
                root_idx: Optional[str] = None
                if pos < n and text[pos] == "[":
                    close_b = text.find("]", pos + 1)
                    if close_b != -1:
                        root_idx = text[pos + 1 : close_b].strip()
                        pos = close_b + 1
                        while pos < n and text[pos].isspace():
                            pos += 1
                arg = _read_braced(text, pos)
                if arg is not None:
                    arg_inner, pos2 = arg
                    arg_clean = _replace_frac_and_sqrt(arg_inner)
                    if root_idx:
                        if root_idx == "2":
                            out.append(f" square root of {arg_clean} ")
                        elif root_idx == "3":
                            out.append(f" cube root of {arg_clean} ")
                        else:
                            out.append(f" {root_idx}-th root of {arg_clean} ")
                    else:
                        out.append(f" square root of {arg_clean} ")
                    i = pos2
                    continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _unwrap_latex_wrappers(text: str) -> str:
    """Unwrap formatting wrappers like \\text{...}, \\mathrm{...}, \\mathbf{...}."""
    wrapper_re = re.compile(
        r"\\(?:text|mathrm|mathbf|mathit|operatorname|mathcal|mathbb|boldsymbol|mathsf|mathtt|rm)\s*(?=\{)"
    )
    changed = True
    passes = 0
    while changed and passes < 6:
        changed = False
        passes += 1
        out: list[str] = []
        i = 0
        while i < len(text):
            m = wrapper_re.match(text, i)
            if m:
                grp = _read_braced(text, m.end())
                if grp is not None:
                    out.append(grp[0])
                    i = grp[1]
                    changed = True
                    continue
            out.append(text[i])
            i += 1
        text = "".join(out)
    return text


def _replace_braced_exponents(text: str) -> str:
    """Expand balanced ^{...} exponents and transposes."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "^" and i + 1 < n and text[i + 1] == "{":
            grp = _read_braced(text, i + 1)
            if grp is not None:
                exp_raw, next_pos = grp
                exp = _replace_braced_exponents(exp_raw).strip()
                out.append(_format_exponent(exp))
                i = next_pos
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _format_exponent(exp: str) -> str:
    if exp in ("T", "\\top", "\\mathsf{T}"):
        return " transpose"
    if exp == "-1":
        return " inverse"
    if exp == "2":
        return " squared"
    if exp == "3":
        return " cubed"
    if exp.startswith("-"):
        rest = exp[1:].strip()
        return f" to the power of minus {rest}" if rest else " to the power of minus"
    return f" to the power of {exp}"


def _format_subscript(sub: str) -> str:
    sub = sub.strip()
    if not sub:
        return ""
    if re.fullmatch(r"\d+", sub):
        return f" {sub}"
    if re.fullmatch(r"[A-Za-z]", sub):
        return f" sub {sub}"
    return f" {sub}"


def _replace_braced_subscripts(text: str) -> str:
    """Expand balanced _{...} subscripts (after log_{b} has been handled)."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "_" and i + 1 < n and text[i + 1] == "{":
            grp = _read_braced(text, i + 1)
            if grp is not None:
                sub_raw, next_pos = grp
                out.append(_format_subscript(sub_raw))
                i = next_pos
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _preprocess_explicit_math(inner: str) -> str:
    """Transform math-only constructs inside explicit LaTeX delimiters."""
    s = inner.strip()
    # Line breaks inside display math environments.
    s = s.replace("\\\\", ", ")
    # Unwrap \text{...} early so hyphenated words inside \text{low-pass} stay intact.
    s = _unwrap_latex_wrappers(s)
    # Strip \left, \right, \bigl, \bigr, etc.
    s = re.sub(r"\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|big|Big|bigg|Bigg)(?![A-Za-z])", "", s)
    # Handle fractions inside math: e.g., t/\tau or a/b -> a over b (not inside exponents like ^-1).
    s = re.sub(r"(?<=[A-Za-z0-9})])\s*/\s*(?=[\\A-Za-z0-9({])", " over ", s)
    # Handle binary and unary '-' inside math delimiters without breaking hyphenated words.
    # Leave exponent `-` (e.g. `^{-1}`, `^-3`) for the exponent handler.
    s = re.sub(r"(?<!\^)(?<!\^\{)(?<![a-z]{2})\s*-\s*(?![a-z]{2})(?=[\\A-Za-z0-9({])", " minus ", s)
    return s


def _unwrap_inline_dollar_math(text: str) -> str:
    """Unwrap inline $...$ math while protecting currency amounts like '$50', '$1.5M', 'costs $50 to $100'."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "$":
            # Find the next '$' on the same line.
            nl = text.find("\n", i + 1)
            limit = n if nl == -1 else nl
            close = text.find("$", i + 1, limit)
            if close != -1 and close > i + 1:
                inner = text[i + 1 : close]
                after_char = text[close + 1] if close + 1 < n else ""
                has_edge_space = inner[0].isspace() or inner[-1].isspace()
                closing_is_currency = after_char.isdigit()
                looks_like_currency = bool(_CURRENCY_PREFIX_RE.match(inner)) and not bool(
                    _MATH_INDICATOR_RE.search(inner)
                )
                if not has_edge_space and not closing_is_currency and not looks_like_currency:
                    out.append(_preprocess_explicit_math(inner))
                    i = close + 1
                    continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _clean_latex_for_speech(text: str) -> str:
    """Convert LaTeX math and plain-text mathematical expressions into speakable prose."""
    # 1. Unwrap display math $$...$$ and \[...\] keeping paragraph boundaries.
    text = re.sub(
        r"\$\$([\s\S]*?)\$\$",
        lambda m: f"\n{_preprocess_explicit_math(m.group(1))}\n",
        text,
    )
    text = re.sub(
        r"\\\[([\s\S]*?)\\\]",
        lambda m: f"\n{_preprocess_explicit_math(m.group(1))}\n",
        text,
    )
    # 2. Unwrap inline math \(...\) and currency-safe $...$.
    text = re.sub(
        r"\\\((.+?)\\\)",
        lambda m: _preprocess_explicit_math(m.group(1)),
        text,
    )
    text = _unwrap_inline_dollar_math(text)

    # 3. Strip sizing delimiters and unwrap \text{...} / \mathrm{...} / etc.
    text = re.sub(
        r"\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|big|Big|bigg|Bigg)(?![A-Za-z])",
        "",
        text,
    )
    text = _unwrap_latex_wrappers(text)

    # 4. Accents: \hat{s} -> s hat, \bar{x} -> x bar, \vec{v} -> vector v, \tilde{x} -> x tilde.
    text = re.sub(r"\\(?:wide)?hat\{([^{}]+)\}", r"\1 hat", text)
    text = re.sub(r"\\(?:bar|overline)\{([^{}]+)\}", r"\1 bar", text)
    text = re.sub(r"\\vec\{([^{}]+)\}", r"vector \1", text)
    text = re.sub(r"\\(?:wide)?tilde\{([^{}]+)\}", r"\1 tilde", text)
    text = re.sub(r"\\hat\s+([A-Za-z])\b", r"\1 hat", text)
    text = re.sub(r"\\bar\s+([A-Za-z])\b", r"\1 bar", text)
    text = re.sub(r"\\vec\s+([A-Za-z])\b", r"vector \1", text)
    text = re.sub(r"\\tilde\s+([A-Za-z])\b", r"\1 tilde", text)

    # 5. Nested fractions and roots.
    text = _replace_frac_and_sqrt(text)

    # 6. Math functions: \log_{10}, \ln, \exp, \sin, \cos, \tan.
    text = re.sub(r"\\?log_\{([^{}]+)\}", r"log base \1", text)
    text = re.sub(r"\\?log_([A-Za-z0-9]+)\b", r"log base \1", text)
    text = re.sub(r"\\log(?![A-Za-z])", "log", text)
    text = re.sub(r"\\ln(?![A-Za-z])", "natural log", text)
    text = re.sub(r"\\exp(?![A-Za-z])", "e to the", text)
    text = re.sub(r"\\sin(?![A-Za-z])", "sine", text)
    text = re.sub(r"\\cos(?![A-Za-z])", "cosine", text)
    text = re.sub(r"\\tan(?![A-Za-z])", "tangent", text)

    # 7. Exponents & transpose (braced first, then plain-text tokens).
    text = _replace_braced_exponents(text)
    text = re.sub(r"\^T(?![A-Za-z0-9])", " transpose", text)
    text = re.sub(r"\^-1(?![0-9])", " inverse", text)
    text = re.sub(r"\^2(?![0-9])", " squared", text)
    text = re.sub(r"\^3(?![0-9])", " cubed", text)
    text = re.sub(
        r"\^(-?[A-Za-z0-9]+)",
        lambda m: _format_exponent(m.group(1)),
        text,
    )

    # 8. Subscripts: braced _{...} first, then short plain-text subscripts (f_c, RMS_s, x_1, SNR_in).
    text = _replace_braced_subscripts(text)
    text = re.sub(
        r"(?<![A-Za-z0-9_])([A-Za-z]{1,5})_([A-Za-z0-9]{1,6})(?![A-Za-z0-9_])",
        lambda m: f"{m.group(1)}{_format_subscript(m.group(2))}",
        text,
    )

    # 9. Intervals & ranges BEFORE stripping \in / ∈.
    def _interval_repl(m: "re.Match[str]") -> str:
        lo, hi, unit = m.group(1), m.group(2), m.group(3)
        unit_str = f" {_INTERVAL_UNIT_MAP[unit]}" if unit and unit in _INTERVAL_UNIT_MAP else (f" {unit}" if unit else "")
        return f" in {lo} to {hi}{unit_str}"

    text = re.sub(
        r"(?:\\in|∈)\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\](?:\s*(s|ms|µs|μs|ns|Hz|kHz|MHz|GHz|dB|m|cm|mm|km|V|A|W|°C|K)\b)?",
        _interval_repl,
        text,
    )

    # Numeric ranges with en-dash (0–100 Hz, 10–20) or hyphen followed by a unit (0-100 Hz).
    text = re.sub(
        r"(?<!\d)(\d+(?:\.\d+)?)\s*–\s*(\d+(?:\.\d+)?)(?!\d)",
        r"\1 to \2",
        text,
    )
    text = re.sub(
        r"(?<![\w/-])(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)(?=\s*(?:Hz|kHz|MHz|GHz|dB|ms|µs|μs|ns|s|m|cm|mm|km|kg|g|mg|V|mV|µV|A|mA|W|kW|MW|%|°C|°F|K)\b)",
        r"\1 to \2",
        text,
    )

    # 10. LaTeX operators & Greek commands.
    for pat, rep in _GREEK_AND_OPERATOR_LATEX:
        text = re.sub(pat + r"(?![A-Za-z])", rep, text)

    # 11. Math function calls: s(t) -> s of t, H(f) -> H of f, f(x) -> f of x, s hat(t) -> s hat of t.
    text = re.sub(
        r"(\b[A-Za-z]\s+(?:hat|bar|tilde|inverse)|\bvector\s+[A-Za-z]|\b[A-Za-z])\(([A-Za-z]|omega|theta|tau|phi|lambda|alpha|beta|gamma|sigma|mu|pi)\)",
        r"\1 of \2",
        text,
    )

    # 12. Magnitude bars |H(f)| / |X(f)| -> magnitude of H of f.
    text = re.sub(
        r"\|\|\s*([A-Za-z0-9][^|\n.?!;]{0,50}?)\s*\|\|",
        r" norm of \1 ",
        text,
    )
    text = re.sub(
        r"\|\s*([A-Za-z0-9][^|\n.?!;]{0,50}?)\s*\|",
        r" magnitude of \1 ",
        text,
    )

    # 13. Unicode operators & Greek symbols (protecting μs / μm / μV / μA / μF / μg units).
    for sym, rep in _UNICODE_MATH_MAP:
        text = text.replace(sym, rep)
    text = re.sub(r"μ(?!(?:s|m|V|A|F|g|Hz)\b)", " mu ", text)

    # 14. ASCII math operators: !=, <=, >=, =, +, spaced *, and binary - in plain-text equations.
    text = re.sub(r"(?<=\S)\s*!=\s*(?=\S)", " not equal to ", text)
    text = re.sub(r"(?<=\S)\s*<=\s*(?=\S)", " less than or equal to ", text)
    text = re.sub(r"(?<=\S)\s*>=\s*(?=\S)", " greater than or equal to ", text)
    text = re.sub(r"(?<=\S)\s*=\s*(?=\S)", " equals ", text)
    text = re.sub(r"(?<=\S)\s*\+\s*(?=\S)", " plus ", text)
    text = re.sub(r"(?<=\S)[ \t]+\*[ \t]+(?=\S)", " times ", text)

    # Binary '-' in plain-text equations (never touching hyphenated words like multi-class / low-pass
    # or bullet markers at start of line).
    def _clean_plain_minus_line(line: str) -> str:
        # Handle spaced '-' between single-letter/numeric operands anywhere on line (e.g., x - y, 5 - 3).
        line = re.sub(
            r"(?<=[\w)])[ \t]+-[ \t]+(?=(?:[A-Za-z]\b|\d))",
            lambda m: " minus " if _is_math_lhs(line, m.start()) else m.group(0),
            line,
        )
        # If the line is an equation (contains 'equals'), also handle `word - word` and `equals -num`.
        if " equals " in line:
            line = re.sub(r"(?<=\S)[ \t]+-[ \t]+(?=\S)", " minus ", line)
            line = re.sub(r"(?<=equals )-(?=[A-Za-z0-9])", "minus ", line)
        return line

    text = "\n".join(_clean_plain_minus_line(ln) for ln in text.split("\n"))

    # 15. Strip remaining LaTeX spacing/backslashes, braces, and stray non-currency $.
    text = re.sub(r"\\(?:quad|qquad|[,;!:\s])", " ", text)
    text = text.replace("\\", "")
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"\$(?!\d)", "", text)
    return text


def _is_math_lhs(line: str, pos: int) -> bool:
    """Return True if the token immediately before pos looks like a math operand."""
    prefix = line[:pos].rstrip()
    if not prefix:
        return False
    # Bullet marker at line start is never a math LHS.
    if prefix in ("-", "*", "+"):
        return False
    return bool(re.search(r"(?:^|[\s(])(?:[A-Za-z]|\d+(?:\.\d+)?|\))$", prefix))


# ---------------------------------------------------------------------------
# Headings
# ---------------------------------------------------------------------------


def _format_heading_text(raw: str) -> str:
    """Clean a heading string, turning parentheticals into ': ...' and ending with '.'."""
    h = re.sub(r"[`*_~]+", "", raw).strip()
    h = re.sub(r":?\s*\(([^()]+)\)", r": \1", h)
    h = re.sub(r"[ \t]+", " ", h).strip()
    h = h.rstrip(" .!?:;,")
    return f"{h}.{_HEADING_SENTINEL}" if h else ""


def _process_headings(text: str) -> str:
    """Convert markdown # headings and standalone **bold** headings into clean heading lines."""
    out: list[str] = []
    for line in text.split("\n"):
        atx = re.match(r"^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", line)
        if atx:
            formatted = _format_heading_text(atx.group(1))
            if formatted:
                out.append(formatted)
            continue
        bold = re.match(r"^[ \t]*\*\*([^*\n]{1,120}?)\*\*[:.]?[ \t]*$", line)
        if bold:
            formatted = _format_heading_text(bold.group(1))
            if formatted:
                out.append(formatted)
            continue
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Slashes
# ---------------------------------------------------------------------------

_UNIT_SLASH_EXACT: list[tuple[str, str]] = [
    ("m/s", "meters per second"),
    ("km/h", "kilometers per hour"),
    ("km/hr", "kilometers per hour"),
    ("km/s", "kilometers per second"),
    ("cm/s", "centimeters per second"),
    ("mm/s", "millimeters per second"),
    ("ft/s", "feet per second"),
    ("mi/h", "miles per hour"),
    ("tokens/s", "tokens per second"),
    ("tokens/sec", "tokens per second"),
    ("tok/s", "tokens per second"),
    ("samples/s", "samples per second"),
    ("samples/sec", "samples per second"),
    ("frames/s", "frames per second"),
    ("frames/sec", "frames per second"),
    ("cycles/s", "cycles per second"),
    ("cycles/sec", "cycles per second"),
    ("rad/s", "radians per second"),
    ("rad/sec", "radians per second"),
    ("deg/s", "degrees per second"),
    ("bits/s", "bits per second"),
    ("bytes/s", "bytes per second"),
    ("B/s", "bytes per second"),
    ("KB/s", "kilobytes per second"),
    ("kB/s", "kilobytes per second"),
    ("MB/s", "megabytes per second"),
    ("GB/s", "gigabytes per second"),
    ("TB/s", "terabytes per second"),
    ("Kb/s", "kilobits per second"),
    ("kb/s", "kilobits per second"),
    ("Mb/s", "megabits per second"),
    ("Gb/s", "gigabits per second"),
    ("Hz/s", "hertz per second"),
    ("dB/decade", "decibels per decade"),
    ("dB/octave", "decibels per octave"),
    ("V/m", "volts per meter"),
    ("J/s", "joules per second"),
    ("W/m", "watts per meter"),
    ("requests/s", "requests per second"),
    ("req/s", "requests per second"),
    ("queries/s", "queries per second"),
    ("ops/s", "operations per second"),
    ("words/min", "words per minute"),
]

_TIME_DENOM_MAP = {
    "s": "second",
    "sec": "second",
    "min": "minute",
    "hr": "hour",
    "hour": "hour",
    "day": "day",
    "week": "week",
    "month": "month",
    "year": "year",
}

_UNIT_SLASH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_/])("
    + "|".join(re.escape(k) for k, _ in sorted(_UNIT_SLASH_EXACT, key=lambda kv: -len(kv[0])))
    + r")(?![A-Za-z0-9_/])"
)
_UNIT_SLASH_LOOKUP = dict(_UNIT_SLASH_EXACT)


def _clean_slashes(text: str) -> str:
    """Convert and/or, unit slashes, and word pairs while protecting dates, fractions, and URLs."""
    # 1. and/or -> and or
    text = re.sub(
        r"\b([Aa]nd)\s*/\s*([Oo]r)\b",
        lambda m: f"{m.group(1)} {m.group(2).lower()}",
        text,
    )
    # 2. Known unit slashes -> "... per ..."
    text = _UNIT_SLASH_PATTERN.sub(lambda m: _UNIT_SLASH_LOOKUP[m.group(1)], text)
    # 3. Generic rate units like packets/s, pages/min, events/hr
    text = re.sub(
        r"(?<![:/\w])([A-Za-z]{2,})/(s|sec|min|hr|hour|day|week|month|year)(?![:/\w])",
        lambda m: f"{m.group(1)} per {_TIME_DENOM_MAP[m.group(2)]}",
        text,
    )
    # 4. Word pairs (Normal/Fault, category/class, input/output, train/test, yes/no).
    # Iteratively handles multi-way pairs like train/val/test while ignoring digits (12/06/2026, 3/5).
    for _ in range(3):
        updated = re.sub(
            r"(?<![:/\w])([A-Za-z][A-Za-z-]*)\s*/\s*([A-Za-z][A-Za-z-]*)(?![:/\w])",
            r"\1 or \2",
            text,
        )
        if updated == text:
            break
        text = updated
    return text


# ---------------------------------------------------------------------------
# Parentheses & Lists
# ---------------------------------------------------------------------------

_MATH_FUNC_PRECEDING_RE = re.compile(
    r"\b(?:sin|sine|cos|cosine|tan|tangent|arcsin|arccos|arctan|sinh|cosh|tanh|log|ln|exp|sqrt|abs|max|min|det|lim|mod|sum|prod)\s*$",
    re.IGNORECASE,
)


def _format_example_list(rest: str) -> str:
    """For 2+ comma-separated items, insert 'or' before the last item if missing."""
    if "," not in rest:
        return rest
    items = [part.strip() for part in rest.split(",") if part.strip()]
    if len(items) < 2:
        return rest
    if re.match(r"^(?:and|or)\b", items[-1], re.IGNORECASE):
        return ", ".join(items)
    return ", ".join(items[:-1]) + f", or {items[-1]}"


def _parens_to_clauses(text: str) -> str:
    """Convert body parenthetical asides into clean comma pauses without awkward 'which is'."""

    def repl(m: "re.Match[str]") -> str:
        inner = (m.group(2) or "").strip()
        following_char = m.group(3) or ""
        if not inner:
            return ""
        # Never touch math function calls like sin(...) or log(...).
        if _MATH_FUNC_PRECEDING_RE.search(text[: m.start()]):
            return m.group(0)

        lead = ""
        rest = inner
        is_example_list = False

        if re.match(r"^(?:e\.g\.|eg\.?|for example)\s*,?\s*", inner, re.IGNORECASE):
            lead = "for example, "
            rest = re.sub(r"^(?:e\.g\.|eg\.?|for example)\s*,?\s*", "", inner, flags=re.IGNORECASE).strip()
            is_example_list = True
        elif re.match(r"^such as\b\s*,?\s*", inner, re.IGNORECASE):
            lead = "such as "
            rest = re.sub(r"^such as\b\s*,?\s*", "", inner, flags=re.IGNORECASE).strip()
            is_example_list = True
        elif re.match(r"^(?:i\.e\.|ie\.?|that is)\s*,?\s*", inner, re.IGNORECASE):
            lead = "that is, "
            rest = re.sub(r"^(?:i\.e\.|ie\.?|that is)\s*,?\s*", "", inner, flags=re.IGNORECASE).strip()
        elif re.match(r"^(?:aka|a\.k\.a\.|also known as|also called)\b\s*,?\s*", inner, re.IGNORECASE):
            lead = "also known as "
            rest = re.sub(
                r"^(?:aka|a\.k\.a\.|also known as|also called)\b\s*,?\s*",
                "",
                inner,
                flags=re.IGNORECASE,
            ).strip()
        elif re.match(r"^(?:vs\.?|versus)\b\s*", inner, re.IGNORECASE):
            lead = "versus "
            rest = re.sub(r"^(?:vs\.?|versus)\b\s*", "", inner, flags=re.IGNORECASE).strip()

        if is_example_list and rest:
            rest = _format_example_list(rest)

        clause = f", {lead}{rest}".rstrip()
        continues = bool(following_char) and following_char not in ".!?;:,)"
        return f"{clause}," if continues else clause

    return re.sub(r"([ \t]+)\(([^()\n]{1,160})\)(?=[ \t]*(\S?))", repl, text)


# ---------------------------------------------------------------------------
# Units & Acronyms
# ---------------------------------------------------------------------------

# (unit_token, plural_form, singular_form)
_UNITS_AFTER_NUMBER: list[tuple[str, str, str]] = [
    ("THz", "terahertz", "terahertz"),
    ("GHz", "gigahertz", "gigahertz"),
    ("MHz", "megahertz", "megahertz"),
    ("kHz", "kilohertz", "kilohertz"),
    ("Hz", "hertz", "hertz"),
    ("dB", "decibels", "decibel"),
    ("ms", "milliseconds", "millisecond"),
    ("µs", "microseconds", "microsecond"),
    ("μs", "microseconds", "microsecond"),
    ("ns", "nanoseconds", "nanosecond"),
    ("kV", "kilovolts", "kilovolt"),
    ("mV", "millivolts", "millivolt"),
    ("µV", "microvolts", "microvolt"),
    ("μV", "microvolts", "microvolt"),
    ("mA", "milliamps", "milliamp"),
    ("µA", "microamps", "microamp"),
    ("μA", "microamps", "microamp"),
    ("MW", "megawatts", "megawatt"),
    ("kW", "kilowatts", "kilowatt"),
    ("mW", "milliwatts", "milliwatt"),
    ("km", "kilometers", "kilometer"),
    ("cm", "centimeters", "centimeter"),
    ("mm", "millimeters", "millimeter"),
    ("µm", "micrometers", "micrometer"),
    ("μm", "micrometers", "micrometer"),
    ("nm", "nanometers", "nanometer"),
    ("kg", "kilograms", "kilogram"),
    ("mg", "milligrams", "milligram"),
    ("TB", "terabytes", "terabyte"),
    ("GB", "gigabytes", "gigabyte"),
    ("MB", "megabytes", "megabyte"),
    ("KB", "kilobytes", "kilobyte"),
    ("Gbps", "gigabits per second", "gigabits per second"),
    ("Mbps", "megabits per second", "megabits per second"),
    ("Kbps", "kilobits per second", "kilobits per second"),
    ("kbps", "kilobits per second", "kilobits per second"),
    ("°C", "degrees Celsius", "degree Celsius"),
    ("°F", "degrees Fahrenheit", "degree Fahrenheit"),
]

_UNIT_LOOKUP = {u: (pl, sg) for u, pl, sg in _UNITS_AFTER_NUMBER}
_UNIT_AFTER_NUM_RE = re.compile(
    r"(\b\d+(?:\.\d+)?)\s*("
    + "|".join(re.escape(u) for u, _, _ in sorted(_UNITS_AFTER_NUMBER, key=lambda t: -len(t[0])))
    + r")(?=$|[\s.,;:!?)])"
)
_SECONDS_AFTER_NUM_RE = re.compile(
    r"(\b\d+(?:\.\d+)?)[ \t]+s(?=$|[\s.,;:!?)])"
)


def _expand_units(text: str) -> str:
    """Expand common measurement units after numbers (500 Hz -> 500 hertz, 30.69 dB -> 30.69 decibels)."""

    def _repl(m: "re.Match[str]") -> str:
        num, unit = m.group(1), m.group(2)
        plural, singular = _UNIT_LOOKUP[unit]
        word = singular if num in ("1", "1.0") else plural
        return f"{num} {word}"

    text = _UNIT_AFTER_NUM_RE.sub(_repl, text)
    text = _SECONDS_AFTER_NUM_RE.sub(
        lambda m: f"{m.group(1)} {'second' if m.group(1) in ('1', '1.0') else 'seconds'}",
        text,
    )
    return text


_PRONOUNCED_ACRONYMS = {
    "NASA", "SCUBA", "RADAR", "LASER", "NATO", "UNESCO", "OPEC", "FIFA", "UEFA",
    "SIM", "RAM", "ROM", "BLOB", "GPU", "CPU", "URL", "HTTP", "HTTPS", "API", "SQL",
}

_UPPERCASE_WORD_ALLOWLIST = {
    # Prompt-specified uppercase English words & Roman numerals
    "THE", "AND", "FOR", "NOT", "ALL", "OR", "IN", "ON", "TO", "OF", "IS", "IT",
    "IF", "AT", "BY", "AS", "NO", "SO", "UP", "OK", "YES", "OFF", "OUT", "MAX",
    "MIN", "NEW", "OLD", "END", "TOP", "RUN", "USE", "II", "III", "IV", "VI",
    # Additional common short uppercase English words & Roman numerals
    "AN", "BE", "DO", "GO", "HE", "ME", "MY", "WE", "AM",
    "ARE", "BUT", "CAN", "DID", "GET", "GOT", "HAS", "HAD", "HER", "HIM", "HIS",
    "HOW", "ITS", "LET", "MAY", "NOW", "ONE", "OUR", "OWN", "PUT", "SAY", "SEE",
    "SHE", "TOO", "TWO", "WAS", "WAY", "WHO", "WHY", "YOU", "ADD", "ANY", "BAD",
    "BIG", "DAY", "FAR", "FEW", "LOW", "PER", "RED", "SET", "SUM", "TRY", "WIN",
    "VII", "VIII", "IX", "XI", "XII",
}

_ACRONYM_ALLOWLIST = _PRONOUNCED_ACRONYMS | _UPPERCASE_WORD_ALLOWLIST


def _spell_acronyms(text: str) -> str:
    """Spell out technical acronyms letter-by-letter while keeping normal words and pronounced acronyms."""
    # 1. Mixed-case acronyms like sEMG -> S E M G, fMRI -> F M R I, mRNA -> M R N A.
    text = re.sub(
        r"\b([a-z])([A-Z]{2,4})\b",
        lambda m: " ".join(m.group(1).upper() + m.group(2)),
        text,
    )

    # 2. Plural acronyms like CNNs -> C N N s, PDFs -> P D F s, LLMs -> L L M s.
    def _plural_repl(m: "re.Match[str]") -> str:
        base = m.group(1)
        if base in _ACRONYM_ALLOWLIST:
            return m.group(0)
        return " ".join(base) + " s"

    text = re.sub(r"\b([A-Z]{2,5})s\b", _plural_repl, text)

    # 3. Standard uppercase acronyms (2-5 chars) not in allowlist.
    def _single_repl(m: "re.Match[str]") -> str:
        token = m.group(0)
        if token in _ACRONYM_ALLOWLIST:
            return token
        return " ".join(token)

    return re.sub(r"\b[A-Z]{2,5}\b", _single_repl, text)


# ---------------------------------------------------------------------------
# Main Cleaner Pipeline
# ---------------------------------------------------------------------------


def clean_text_for_speech(text: str) -> str:
    """Clean markdown, code, URLs, citations, LaTeX/math, slashes, parens, units, and acronyms for TTS."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")

    # 1. Remove fenced code blocks silently so code syntax is never read aloud.
    text = re.sub(r"```[\s\S]*?```", "", text)

    # 2. Remove markdown images, unwrap markdown links, and clean raw URLs.
    text = _clean_urls(text)

    # 3. Strip citations ([D1], [D1, D2], [D1–D3], [1], [1, 2], [1-3], 【1】).
    text = _strip_citations(text)

    # 4. Convert markdown tables into natural prose sentences.
    text = _table_to_prose(text)

    # 5. Clean inline code (`snr_in` -> snr in, `scipy.signal.filtfilt` -> scipy signal filtfilt).
    text = _clean_inline_code(text)

    # 6. Process LaTeX & math BEFORE stripping markdown *, _, and parentheses.
    text = _clean_latex_for_speech(text)

    # 7. Strip emojis, streaming cursor, and geometric/box-drawing noise.
    cleaned = _EMOJI_RE.sub("", text)
    cleaned = cleaned.replace("\u258c", "")
    cleaned = re.sub(r"[\u2500-\u25FF\u2B00-\u2BFF]+", "", cleaned)

    # 8. Remove table separator remnants, horizontal rules, blockquotes, and bullet markers.
    cleaned = re.sub(r"(?m)^[ \t]*\|?[\s:|-]*\|[\s:|-]*$", "", cleaned)
    cleaned = re.sub(r"(?m)^[ \t]*[-*_]{3,}[ \t]*$", "", cleaned)
    cleaned = re.sub(r"(?m)^[ \t]*>[ \t]?", "", cleaned)

    # 9. Process headings (# ... and standalone **...**) before stripping remaining markdown markers.
    cleaned = _process_headings(cleaned)

    # Strip bullet markers (- , * , + , • ) while preserving each bullet on its own line.
    cleaned = re.sub(r"(?m)^[ \t]*[-*+•][ \t]+", "", cleaned)

    # Strip remaining markdown emphasis/formatting symbols and stray pipes.
    cleaned = re.sub(r"\|\s*", " ", cleaned).replace("|", " ")
    cleaned = re.sub(r"[`*_~#>]+", "", cleaned)

    # 10. Clean slashes (and/or, unit slashes, word pairs; protect dates/fractions/URLs).
    cleaned = _clean_slashes(cleaned)

    # 11. Convert body parentheticals and example lists into natural comma clauses.
    cleaned = _parens_to_clauses(cleaned)

    # 12. Expand measurement units after numbers.
    cleaned = _expand_units(cleaned)

    # 13. Normalize spaces/punctuation while preserving line breaks and \n\n after headings.
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" +([.!?;:,])", r"\1", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    # Restore double newline after heading lines, then strip any trailing sentinel.
    cleaned = cleaned.replace(f"{_HEADING_SENTINEL}\n", "\n\n")
    cleaned = cleaned.replace(_HEADING_SENTINEL, "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    # 14. Spell out acronyms (sEMG, CNNs, PDFs, LLMs, SNR, EEG...) while respecting allowlist.
    cleaned = _spell_acronyms(cleaned)

    # If nothing but punctuation/symbols remain, return empty (caller skips it).
    if not re.search(r"[^\W\d_]", cleaned) and not re.search(r"\d", cleaned):
        return ""
    return cleaned


# ---------------------------------------------------------------------------
# Audio Helpers & Synthesizers
# ---------------------------------------------------------------------------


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


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_ABBREV_END_RE = re.compile(r"(?:\be\.g\.|\bi\.e\.|\bvs\.|\bDr\.|\bMr\.|\bMs\.|\bMrs\.|\bProf\.|\bSt\.)$", re.IGNORECASE)

KOKORO_MAX_CHUNK_CHARS = 320
KOKORO_SENTENCE_PAUSE_S = 0.18
KOKORO_LINE_PAUSE_S = 0.45
KOKORO_HEADING_PAUSE_S = 0.55


def _split_long_line(line: str, max_chars: int = KOKORO_MAX_CHUNK_CHARS) -> list[str]:
    """Split a long paragraph into sentence chunks <= max_chars without breaking decimals or abbreviations."""
    line = (line or "").strip()
    if not line or len(line) <= max_chars:
        return [line] if line else []

    # Split on sentence boundaries, re-joining any false split after common abbreviations (e.g., i.e., Dr.).
    raw_parts = _SENTENCE_SPLIT_RE.split(line)
    sentences: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if sentences and _ABBREV_END_RE.search(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)

    # Fallback: if a single sentence still exceeds max_chars, split at clause boundaries or spaces.
    bounded_units: list[str] = []
    for sent in sentences:
        if len(sent) <= max_chars:
            bounded_units.append(sent)
            continue
        clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sent) if c.strip()]
        buf = ""
        for clause in clauses:
            if not buf:
                buf = clause
            elif len(buf) + 1 + len(clause) <= max_chars:
                buf = f"{buf} {clause}"
            else:
                bounded_units.append(buf)
                buf = clause
            while len(buf) > max_chars:
                cut = buf.rfind(" ", 0, max_chars + 1)
                if cut <= 0:
                    cut = max_chars
                bounded_units.append(buf[:cut].strip())
                buf = buf[cut:].strip()
        if buf:
            bounded_units.append(buf)

    # Greedily pack consecutive short sentences up to max_chars.
    chunks: list[str] = []
    current = ""
    for unit in bounded_units:
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= max_chars:
            current = f"{current} {unit}"
        else:
            chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return chunks


def _plan_kokoro_segments(
    text: str,
    max_chars: int = KOKORO_MAX_CHUNK_CHARS,
) -> list[tuple[str, float]]:
    """Plan (chunk_text, pause_after_seconds) pairs for Kokoro synthesis.

    - Double newline (\\n\\n, e.g. after headings): 550 ms pause
    - Single newline (\\n, e.g. bullets/paragraphs): 450 ms pause
    - Sentence splits inside a long paragraph (> max_chars): 180 ms pause
    """
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    blocks = [b for b in re.split(r"\n{2,}", normalized) if b.strip()]
    segments: list[tuple[str, float]] = []

    for b_idx, block in enumerate(blocks):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        for l_idx, line in enumerate(lines):
            sub_chunks = _split_long_line(line, max_chars=max_chars)
            for c_idx, chunk in enumerate(sub_chunks):
                is_last_chunk_in_line = c_idx == len(sub_chunks) - 1
                is_last_line_in_block = l_idx == len(lines) - 1
                is_last_block = b_idx == len(blocks) - 1

                if not is_last_chunk_in_line:
                    pause_s = KOKORO_SENTENCE_PAUSE_S
                elif not is_last_line_in_block:
                    pause_s = KOKORO_LINE_PAUSE_S
                elif not is_last_block:
                    pause_s = KOKORO_HEADING_PAUSE_S
                else:
                    pause_s = 0.0
                segments.append((chunk, pause_s))

    return segments


def _synthesize_kokoro_sync(text: str, voice: Optional[str] = "af_heart") -> bytes:
    kokoro = _get_kokoro()
    segments = _plan_kokoro_segments(text)
    if not segments:
        segments = [(text, 0.0)]
    chunks = []
    sample_rate = DEFAULT_TTS_SAMPLE_RATE
    for chunk_text, pause_s in segments:
        samples, sr = kokoro.create(
            chunk_text,
            voice=voice or "af_heart",
            speed=1.0,
            lang="en-us",
        )
        sample_rate = int(sr)
        chunks.append(samples)
        if pause_s > 0:
            chunks.append(np.zeros(int(sample_rate * pause_s), dtype=np.float32))
    combined = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    pcm16 = (np.clip(combined, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    return _pcm16_to_wav(pcm16, sample_rate)


async def synthesize_kokoro_tts(text: str, voice: Optional[str] = "af_heart") -> bytes:
    """Synthesize natural speech 100% locally using Kokoro ONNX and return WAV bytes."""
    return await asyncio.to_thread(_synthesize_kokoro_sync, text, voice)
