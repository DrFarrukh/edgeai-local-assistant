"""Comprehensive unit tests for unified TTS cleaning and Kokoro segmentation."""

from app.backend.tts_client import (
    _plan_kokoro_segments,
    _split_long_line,
    clean_text_for_speech,
)


def test_currency_preserved_while_latex_unwrapped():
    s = "The kit costs $50 to $100, and the frequency is $f_s = 500\\text{ Hz}$."
    out = clean_text_for_speech(s)
    assert "$50" in out
    assert "$100" in out
    assert "\\" not in out
    assert "500 hertz" in out.lower()


def test_transpose_exponents_and_equations():
    out = clean_text_for_speech("The core equation is:\n$$y = w^T x + b$$\n(output = weights × input + bias).")
    low = out.lower()
    assert "transpose" in low
    assert "equals" in low
    assert "plus" in low
    assert "times" in low
    assert "$" not in out
    assert "\\" not in out
    assert "^" not in out

    out2 = clean_text_for_speech("Compute $x^2 + y^3 + A^{-1} + 10^{-3}$.")
    low2 = out2.lower()
    assert "squared" in low2
    assert "cubed" in low2
    assert "inverse" in low2
    assert "power of" in low2


def test_hat_and_subscripts_and_functions():
    out = clean_text_for_speech(
        "Compare $\\hat{s}(t)$ against $s(t)$ with $f_c = 30\\text{ Hz}$ and $\\text{SNR}_{\\text{in}} = 2.91\\text{ dB}$."
    )
    low = out.lower()
    assert "hat" in low
    assert "s of t" in low
    assert "30 hertz" in low
    assert "2.91 decibels" in low
    assert "$" not in out
    assert "\\" not in out


def test_slashes_words_vs_units_vs_dates_vs_fractions():
    out = clean_text_for_speech(
        "Classification predicts category/class (e.g., Normal/Fault) at 45 tokens/s on 12/06/2026 with ratio 3/5."
    )
    low = out.lower()
    assert "category or class" in low
    assert "normal or fault" in low
    assert "tokens per second" in low
    assert "12/06/2026" in out
    assert "3/5" in out


def test_example_lists_insert_or():
    out = clean_text_for_speech("Regression predicts a number (e.g., temperature, price).")
    low = out.lower()
    assert "for example" in low
    assert "temperature, or price" in low

    # Already has 'and' -> should not inject duplicate 'or'
    out2 = clean_text_for_speech("Items (e.g., cats, dogs, and birds).")
    assert "and birds" in out2
    assert "or and" not in out2.lower()


def test_heading_parentheses_and_newlines():
    text = "## 3. Example Calculation (Multi-Class Classification)\nFirst bullet.\nSecond bullet."
    out = clean_text_for_speech(text)
    assert "which is" not in out.lower()
    assert "Example Calculation: Multi-Class Classification" in out
    assert "multi-class" in out.lower()  # hyphenated word preserved, not "minus"
    assert "\n" in out


def test_rag_and_numeric_citations_stripped():
    out = clean_text_for_speech("E2CNN achieved 98.31% accuracy [D1, D2] and outperformed baselines [1, 2].")
    assert "[D1" not in out
    assert "D2]" not in out
    assert "[1" not in out
    assert "98.31%" in out


def test_fenced_code_skipped_and_inline_code_cleaned():
    md = "Use `scipy.signal.filtfilt` with `snr_in`.\n```python\nimport numpy as np\nx = 1\n```\nDone."
    out = clean_text_for_speech(md)
    assert "import numpy" not in out
    assert "filtfilt" in out
    assert "_" not in out
    assert "Done." in out


def test_acronyms_allowlist_plurals_and_mixed_case():
    out = clean_text_for_speech(
        "DO NOT use CNNs or PDFs for sEMG when OK in Phase II or III."
    )
    assert "N O T" not in out
    assert "D O" not in out
    assert "O K" not in out
    assert "I I" not in out
    assert "C N N" in out
    assert "P D F" in out
    assert "S E M G" in out


def test_kokoro_long_line_split_and_pauses():
    long_para = (
        "First sentence has decimal 2.91 dB and keeps going to add length. "
        "Second sentence mentions e.g. filtering and adds plenty of words to cross the threshold. "
        "Third sentence continues describing the Butterworth low-pass filter response cleanly. "
        "Fourth sentence wraps up the long paragraph so Kokoro never truncates audio output."
    )
    chunks = _split_long_line(long_para, max_chars=140)
    assert len(chunks) >= 2
    assert any("2.91" in c for c in chunks)

    cleaned = clean_text_for_speech("## Summary\nLine one.\nLine two.")
    segments = _plan_kokoro_segments(cleaned)
    assert len(segments) >= 3
    # Heading pause should be >= paragraph pause
    assert segments[0][1] >= 0.50
    assert segments[1][1] >= 0.40
    assert segments[-1][1] == 0.0
