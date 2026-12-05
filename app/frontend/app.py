import base64
from concurrent.futures import ThreadPoolExecutor
import html
import json
import os
import re
import time
import uuid

import httpx
import streamlit as st
import streamlit.components.v1 as components

BACKEND_URL = os.getenv("CHAT_BACKEND_URL", "http://localhost:8001").rstrip("/")

st.set_page_config(page_title="Local LLM Chatbot", layout="wide")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "model" not in st.session_state:
    st.session_state.model = None
if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = "You are a helpful assistant."
if "temperature" not in st.session_state:
    st.session_state.temperature = 0.7
if "context_window" not in st.session_state:
    st.session_state.context_window = 16384
if "thinking_enabled" not in st.session_state:
    st.session_state.thinking_enabled = True
if "think_level" not in st.session_state:
    st.session_state.think_level = "low"
if "think_levels" not in st.session_state:
    st.session_state.think_levels = []
if "web_search" not in st.session_state:
    st.session_state.web_search = True
if "deep_research" not in st.session_state:
    st.session_state.deep_research = False
if "show_all_models" not in st.session_state:
    st.session_state.show_all_models = False
if "search_provider" not in st.session_state:
    st.session_state.search_provider = "ddg"
if "enable_tavily" not in st.session_state:
    st.session_state.enable_tavily = False
if "tavily_api_key" not in st.session_state:
    st.session_state.tavily_api_key = ""
if "enable_vertex" not in st.session_state:
    st.session_state.enable_vertex = False
if "enable_cloud_models" not in st.session_state:
    st.session_state.enable_cloud_models = False
if "chat_layout" not in st.session_state:
    st.session_state.chat_layout = "wide"
if "last_ctx_used" not in st.session_state:
    st.session_state.last_ctx_used = 0
if "tts_enabled" not in st.session_state:
    st.session_state.tts_enabled = False
if "tts_voice" not in st.session_state:
    st.session_state.tts_voice = "af_heart"
if "model_capabilities" not in st.session_state:
    st.session_state.model_capabilities = []

# Sidebar Settings
with st.sidebar:
    st.header("Settings")
    tab_general, tab_advanced = st.tabs(["General", "Advanced"])

    with tab_advanced:
        st.toggle(
            "Show all models",
            key="show_all_models",
            help="By default only base models are listed. Toggle on to see all custom context tags.",
        )
        if st.button(
            "Offload all Ollama models",
            help="Unload every installed Ollama model from memory. Models load again when used.",
        ):
            try:
                unload_response = httpx.post(f"{BACKEND_URL}/models/unload-all", timeout=60)
                if unload_response.status_code == 200:
                    offloaded_models = unload_response.json().get("models", [])
                    st.success(f"Offloaded {len(offloaded_models)} Ollama model(s) from memory.")
                else:
                    st.error(f"Could not offload models: {unload_response.text}")
            except Exception as e:
                st.error(f"Backend connection error: {e}")

        st.session_state.temperature = st.slider("Temperature", 0.0, 2.0, st.session_state.temperature, 0.1)
        st.session_state.system_prompt = st.text_area("System Prompt", st.session_state.system_prompt)
        _LAYOUT_LABELS = {"compact": "Small / Centered (Gemini)", "wide": "Wide"}
        st.selectbox(
            "Chat width",
            options=list(_LAYOUT_LABELS.keys()),
            format_func=lambda m: _LAYOUT_LABELS[m],
            key="chat_layout",
        )
        st.divider()
        st.caption("Optional cloud providers (disabled by default for 100% local operation).")
        st.toggle(
            "Enable Tavily search",
            key="enable_tavily",
            help="Allow selecting Tavily web search (uses TAVILY_API_KEY, falls back to DuckDuckGo).",
        )
        if st.session_state.enable_tavily:
            st.session_state.tavily_api_key = st.text_input(
                "Tavily API key",
                value=st.session_state.tavily_api_key,
                type="password",
                help="Optional. Paste your Tavily key here to use it for this session. "
                "Leave blank to fall back to the backend TAVILY_API_KEY env var, then DuckDuckGo.",
            )
        st.toggle(
            "Enable Google Vertex AI",
            key="enable_vertex",
            help="Allow selecting Vertex AI Google Search grounding and Gemini TTS voices.",
        )
        st.toggle(
            "Enable Cloud Models",
            key="enable_cloud_models",
            help="Add Vertex Open-Source MaaS (DeepSeek, Llama, Qwen) and Google AI Studio (Gemini Flash-Lite) to Select Model.",
        )

    with tab_general:
        if st.button("＋ New Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.last_ctx_used = 0
            st.rerun()

        # Model Selection
        try:
            response = httpx.get(f"{BACKEND_URL}/models", timeout=5)
            if response.status_code == 200:
                available_models = response.json().get("models", [])
                if available_models:
                    if st.session_state.show_all_models:
                        displayed_models = list(available_models)
                    else:
                        _HIDDEN_SUFFIXES = ("-32k", "-48k", "-64k", "-128k", "-gpu", "embedding")
                        displayed_models = [
                            m for m in available_models
                            if "iq4xs" in m.lower() or not any(tag in m.lower() for tag in _HIDDEN_SUFFIXES)
                        ] or list(available_models)
                    if st.session_state.enable_cloud_models:
                        try:
                            _cloud = httpx.get(f"{BACKEND_URL}/models/cloud", timeout=5)
                            if _cloud.status_code == 200:
                                _cdata = _cloud.json()
                                displayed_models.extend(_cdata.get("vertex", []))
                                displayed_models.extend(_cdata.get("aistudio", []))
                        except Exception:
                            pass
                    if st.session_state.model not in displayed_models:
                        preferred = "qwen35-9b-128k-iq4xs:latest"
                        fallback = "gemma4:e4b"
                        st.session_state.model = (
                            preferred if preferred in displayed_models
                            else (fallback if fallback in displayed_models else displayed_models[0])
                        )
                    st.selectbox(
                        "Select Model", displayed_models,
                        key="model",
                    )
                    try:
                        caps_response = httpx.post(
                            f"{BACKEND_URL}/models/capabilities",
                            json={"model": st.session_state.model},
                            timeout=10,
                        )
                        st.session_state.model_capabilities = (
                            caps_response.json().get("capabilities", [])
                            if caps_response.status_code == 200 else []
                        )
                    except Exception:
                        st.session_state.model_capabilities = []
                    think_options_response = httpx.post(
                        f"{BACKEND_URL}/models/thinking-options",
                        json={"model": st.session_state.model},
                        timeout=10,
                    )
                    if think_options_response.status_code == 200:
                        thinking_options = think_options_response.json()
                        advertised_values = thinking_options.get("values", [False])
                        think_levels = [
                            value for value in advertised_values if isinstance(value, str)
                        ]
                        thinking_supported = any(
                            value is True or isinstance(value, str)
                            for value in advertised_values
                        )
                        st.session_state.think_levels = think_levels
                        if not thinking_supported:
                            st.session_state.thinking_enabled = False

                        st.toggle(
                            "Thinking",
                            key="thinking_enabled",
                            disabled=not thinking_supported,
                        )
                        if st.session_state.thinking_enabled and think_levels:
                            if st.session_state.think_level not in think_levels:
                                st.session_state.think_level = think_levels[0]
                            st.selectbox(
                                "Thinking level",
                                options=think_levels,
                                key="think_level",
                            )
                        elif not thinking_supported:
                            st.caption("Thinking is not supported by this model.")
                    else:
                        st.session_state.thinking_enabled = False
                        st.warning(f"Could not load thinking controls: {think_options_response.text}")
                else:
                    st.warning("No Ollama models found. Pull a model with `ollama pull <model>`. ")
            else:
                st.error("Could not fetch models from backend.")
        except Exception as e:
            st.error(f"Backend connection error: {e}")

        _CTX_OPTIONS = [4096, 8192, 12288, 14336, 16384, 32768, 65536, 131072]
        st.session_state.context_window = st.selectbox(
            "Context window",
            options=_CTX_OPTIONS,
            index=_CTX_OPTIONS.index(st.session_state.context_window),
            format_func=lambda tokens: f"{tokens // 1024}K tokens",
        )
        _ctx_used = st.session_state.last_ctx_used
        _ctx_total = st.session_state.context_window
        _ctx_pct = (_ctx_used / _ctx_total * 100.0) if _ctx_total else 0.0
        st.caption(f"Used: **{_ctx_used:,} / {_ctx_total:,}** tokens ({_ctx_pct:.1f}%)")
        st.session_state.web_search = st.toggle(
            "Web search",
            value=st.session_state.web_search,
            help="Search the web for this question and provide results to the model.",
        )
        st.session_state.deep_research = st.toggle(
            "Deep research",
            value=st.session_state.deep_research,
            help="Multi-step research: searches the web, opens webpages, and searches inside pages (also enables 128K IQ4_XS + automatic vision handoff).",
        )
        _SEARCH_PROVIDER_LABELS = {"ddg": "DuckDuckGo (no API key)"}
        if st.session_state.enable_tavily:
            _SEARCH_PROVIDER_LABELS["tavily"] = "Tavily (DuckDuckGo fallback)"
        if st.session_state.enable_vertex:
            _SEARCH_PROVIDER_LABELS["vertex"] = "Google Vertex AI (DuckDuckGo fallback)"
        if st.session_state.search_provider not in _SEARCH_PROVIDER_LABELS:
            st.session_state.search_provider = "ddg"
        if len(_SEARCH_PROVIDER_LABELS) > 1:
            st.selectbox(
                "Search provider",
                options=list(_SEARCH_PROVIDER_LABELS.keys()),
                format_func=lambda p: _SEARCH_PROVIDER_LABELS[p],
                key="search_provider",
                disabled=not st.session_state.web_search,
            )

        st.session_state.tts_enabled = st.toggle(
            "Auto-speak replies",
            value=st.session_state.tts_enabled,
            help="Automatically read new assistant replies aloud using the selected voice.",
        )
        _VOICE_LABELS = {
            "af_heart": "Heart (Warm female — Local Kokoro)",
            "af_bella": "Bella (Natural female — Local Kokoro)",
            "af_nova": "Nova (Clear female — Local Kokoro)",
            "af_sky": "Sky (Bright female — Local Kokoro)",
            "ollama": "Local Ollama (lfm3-omni)",
        }
        if st.session_state.enable_vertex:
            _VOICE_LABELS.update({
                "Aoede": "Aoede (Warm female — Gemini TTS)",
                "Kore": "Kore (Clear female — Gemini TTS)",
                "Leda": "Leda (Expressive female — Gemini TTS)",
                "Zephyr": "Zephyr (Friendly female — Gemini TTS)",
            })
        if st.session_state.tts_voice not in _VOICE_LABELS:
            st.session_state.tts_voice = "af_heart"
        st.selectbox(
            "Voice",
            options=list(_VOICE_LABELS.keys()),
            format_func=lambda v: _VOICE_LABELS[v],
            key="tts_voice",
        )


_WIDTH_CSS = (
    """
    [data-testid="stMainBlockContainer"] {
        max-width: 1050px;
        margin-left: auto;
        margin-right: auto;
    }
    """
    if st.session_state.chat_layout == "compact"
    else ""
)

st.markdown(
    f"""
    <style>
    [data-testid="stAppViewContainer"] {{
        background-image: radial-gradient(
            ellipse 60% 52% at 50% 56%,
            rgba(120, 185, 255, 0.22) 0%,
            rgba(160, 210, 255, 0.10) 40%,
            transparent 72%
        );
    }}
    [data-testid="stHeader"],
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {{
        background: transparent !important;
    }}
    [data-testid="stChatInput"] {{
        border-radius: 28px !important;
        box-shadow: 0 4px 24px rgba(0, 0, 0, 0.12) !important;
    }}
    [data-testid="stMainBlockContainer"] {{
        padding-top: 1.25rem !important;
    }}
    [data-testid="stElementContainer"]:has(#sticky-app-header) {{
        position: sticky;
        top: 0;
        z-index: 999;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        padding: 0.45rem 0 0.55rem 0;
        border-bottom: 1px solid rgba(128, 128, 128, 0.22);
    }}
    #sticky-app-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
    }}
    #sticky-app-header .app-title {{
        font-size: 1.15rem;
        font-weight: 600;
        margin: 0;
    }}
    #sticky-app-header .app-meta {{
        font-size: 0.85rem;
        opacity: 0.8;
    }}
    [data-testid="stBottomBlockContainer"] {{
        max-width: 960px;
        margin-left: auto;
        margin-right: auto;
    }}
    {_WIDTH_CSS}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
        flex-direction: row-reverse;
        margin-left: auto;
        width: fit-content;
        max-width: 75%;
        background-color: rgba(96, 165, 250, 0.16);
        border-radius: 18px;
        padding: 0.75rem 1rem;
    }}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
        width: auto;
    }}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {{
        max-width: 85%;
    }}
    [data-testid="stFullScreenFrame"] img {{
        width: auto !important;
        max-width: 90vw !important;
        max-height: 85vh !important;
        object-fit: contain !important;
    }}

    /* Gemini-style animated gradient on the active search status line */
    @keyframes llm-gradient-move {{
        0%   {{ background-position: 0% 50%; }}
        100% {{ background-position: 200% 50%; }}
    }}
    @keyframes llm-search-pulse {{
        0%, 100% {{ opacity: 0.35; transform: scale(0.85); }}
        50%      {{ opacity: 1; transform: scale(1.2); }}
    }}
    @keyframes llm-dot-bounce {{
        0%, 80%, 100% {{ transform: translateY(0); opacity: 0.4; }}
        40%           {{ transform: translateY(-4px); opacity: 1; }}
    }}
    .llm-search-line {{
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-weight: 600;
        background-image: linear-gradient(
            90deg,
            #4285f4, #9b72cb, #d96570, #f5a623, #9b72cb, #4285f4
        );
        background-size: 200% auto;
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        -webkit-text-fill-color: transparent;
        animation: llm-gradient-move 2.2s linear infinite;
    }}
    .llm-search-line .llm-spark {{
        display: inline-block;
        width: 0.6rem;
        height: 0.6rem;
        border-radius: 50%;
        background: radial-gradient(circle, #4285f4 0%, #9b72cb 60%, #d96570 100%);
        box-shadow: 0 0 8px rgba(155, 114, 203, 0.85);
        animation: llm-search-pulse 1.1s ease-in-out infinite;
        flex: 0 0 auto;
    }}
    .llm-search-dots {{
        display: inline-flex;
        gap: 2px;
        margin-left: 2px;
    }}
    .llm-search-dots i {{
        width: 4px;
        height: 4px;
        border-radius: 50%;
        background: currentColor;
        color: #9b72cb;
        animation: llm-dot-bounce 1.2s infinite ease-in-out;
    }}
    .llm-search-dots i:nth-child(2) {{ animation-delay: 0.15s; }}
    .llm-search-dots i:nth-child(3) {{ animation-delay: 0.3s; }}
    .llm-search-step {{
        opacity: 0.72;
        border-left: 2px solid rgba(155, 114, 203, 0.35);
        padding-left: 0.6rem;
        margin: 0.15rem 0;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


_attach_caps = {"vision": "images", "audio": "audio"}
_st_supported = [
    label for cap, label in _attach_caps.items() if cap in st.session_state.model_capabilities
]
_att_text = (
    f"Attachments: {', '.join(_st_supported)}"
    if _st_supported
    else "No attachments"
)
_model_label = html.escape(st.session_state.model or "No model selected")
st.markdown(
    f"""
    <div id="sticky-app-header">
        <div class="app-title">🤖 Local LLM Chatbot</div>
        <div class="app-meta">Model: <strong>{_model_label}</strong> · {html.escape(_att_text)}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

def _encode_attachment(file_bytes: bytes) -> str:
    return base64.b64encode(file_bytes).decode("ascii")


def _tts_request_payload(text: str) -> dict:
    voice = st.session_state.tts_voice
    if voice == "ollama":
        return {"provider": "ollama", "model": "lfm3-omni:latest", "input": text[:4096]}
    if voice.startswith("af_"):
        return {"provider": "kokoro", "voice": voice, "input": text[:4096]}
    return {"provider": "vertex", "voice": voice, "input": text[:4096]}


def _synthesize_speech(text: str) -> bytes | None:
    payload = _tts_request_payload(text)
    try:
        resp = httpx.post(f"{BACKEND_URL}/speech", json=payload, timeout=180)
        if resp.status_code == 200:
            return resp.content
        st.error(f"Speech failed: {resp.text}")
    except Exception as e:
        st.error(f"Speech connection error: {e}")
    return None


def _pop_complete_sentences(buffer: str) -> tuple[list[str], str]:
    sentences: list[str] = []
    while True:
        match = re.search(r"(?<=[.!?])\s+|\n+", buffer)
        if not match:
            break
        head = buffer[: match.start()].strip()
        rest = buffer[match.end() :]
        if len(head) < 12 and not head.endswith((".", "!", "?")):
            break
        if head:
            sentences.append(head)
        buffer = rest
    return sentences, buffer


def _enqueue_tts_chunk(stream_id: str, voice: str, text: str = "", done: bool = False) -> None:
    provider = "ollama" if voice == "ollama" else ("kokoro" if voice.startswith("af_") else "vertex")
    payload = {
        "stream_id": stream_id,
        "text": text[:4096],
        "done": done,
        "provider": provider,
        "model": "lfm3-omni:latest" if provider == "ollama" else "gemini-2.5-flash-preview-tts",
        "voice": voice,
    }
    try:
        httpx.post(f"{BACKEND_URL}/speech/enqueue", json=payload, timeout=60)
    except Exception:
        pass


def _render_streaming_audio_player(stream_url: str) -> None:
    escaped_url = json.dumps(stream_url)
    components.html(
        f"""
        <div style="display:flex;align-items:center;gap:10px;font-family:sans-serif;font-size:13px;padding:4px 2px;">
          <button id="toggleBtn" style="border:none;border-radius:16px;padding:5px 12px;cursor:pointer;background:#3b82f6;color:#fff;font-weight:600;">⏸ Pause</button>
          <span id="status" style="color:#888;">Streaming voice...</span>
        </div>
        <script>
          const streamUrl = {escaped_url};
          const btn = document.getElementById('toggleBtn');
          const status = document.getElementById('status');
          const queue = [];
          let currentAudio = null;
          let playing = false;
          let paused = false;
          let streamDone = false;

          btn.onclick = () => {{
            if (!currentAudio) return;
            if (paused) {{
              currentAudio.play();
              paused = false;
              btn.textContent = '⏸ Pause';
              status.textContent = 'Speaking...';
            }} else {{
              currentAudio.pause();
              paused = true;
              btn.textContent = '▶ Play';
              status.textContent = 'Paused';
            }}
          }};

          function playNext() {{
            if (playing || paused) return;
            const nextB64 = queue.shift();
            if (!nextB64) {{
              if (streamDone) {{
                status.textContent = 'Finished';
                btn.style.display = 'none';
              }}
              return;
            }}
            playing = true;
            status.textContent = 'Speaking...';
            currentAudio = new Audio('data:audio/wav;base64,' + nextB64);
            currentAudio.onended = () => {{
              playing = false;
              playNext();
            }};
            currentAudio.onerror = () => {{
              playing = false;
              playNext();
            }};
            currentAudio.play().catch(() => {{
              paused = true;
              playing = false;
              btn.textContent = '▶ Play';
              status.textContent = 'Click Play to listen';
            }});
          }}

          (async () => {{
            try {{
              const resp = await fetch(streamUrl);
              const reader = resp.body.getReader();
              const decoder = new TextDecoder();
              let buf = '';
              while (true) {{
                const {{ value, done }} = await reader.read();
                if (done) break;
                buf += decoder.decode(value, {{ stream: true }});
                let idx;
                while ((idx = buf.indexOf('\\n')) >= 0) {{
                  const line = buf.slice(0, idx).trim();
                  buf = buf.slice(idx + 1);
                  if (!line) continue;
                  const msg = JSON.parse(line);
                  if (msg.audio_b64) {{
                    queue.push(msg.audio_b64);
                    playNext();
                  }}
                }}
              }}
            }} catch (e) {{
              status.textContent = 'Voice stream error';
            }} finally {{
              streamDone = true;
              if (!playing && queue.length === 0) {{
                status.textContent = 'Finished';
                btn.style.display = 'none';
              }}
            }}
          }})();
        </script>
        """,
        height=44,
    )


def _format_stats_caption(stats: tuple, ctx_total: int) -> str:
    ctx_u = stats[3]
    ctx_p = (ctx_u / ctx_total * 100.0) if ctx_total else 0.0
    return (
        f"Generation: {stats[0]:.2f}s · Tokens: {stats[1]} · Speed: {stats[2]:.2f} tokens/s "
        f"· Context: {ctx_u:,} / {ctx_total:,} ({ctx_p:.1f}%)"
    )


def _html_escape(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _render_thinking_html(steps: list[str], active: bool, thinking_text: str) -> str:
    """Build the thinking panel HTML: colorful animated search lines + plain reasoning text."""
    parts: list[str] = []
    if steps:
        parts.append("<div style='margin:0.1rem 0 0.35rem 0;'>")
        for i, step in enumerate(steps):
            is_active = active and i == len(steps) - 1
            safe = _html_escape(step)
            if is_active:
                parts.append(
                    "<div class='llm-search-line'>"
                    "<span class='llm-spark'></span>"
                    f"<span>{safe}</span>"
                    "<span class='llm-search-dots'><i></i><i></i><i></i></span>"
                    "</div>"
                )
            else:
                parts.append(f"<div class='llm-search-step'>{safe}</div>")
        parts.append("</div>")
    if thinking_text:
        parts.append(thinking_text)
    return "\n".join(parts)


# Chat Interface
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message.get("thinking"):
            with st.expander("Model thinking"):
                st.markdown(message["thinking"])
        if message.get("content"):
            st.markdown(message["content"])
        for media in message.get("media", []):
            raw = base64.b64decode(media["data"])
            if media.get("kind") == "audio":
                st.audio(raw, width=280)
            else:
                st.image(raw, caption=media.get("name", "attachment"), width=260)
        if message.get("sources"):
            with st.expander("Web sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"[{source['title']}]({source['url']})  \n{source['snippet']}"
                    )
        if message.get("stats"):
            st.caption(_format_stats_caption(message["stats"], st.session_state.context_window))
        if message.get("role") == "assistant" and message.get("content"):
            if message.get("tts_audio"):
                st.audio(
                    base64.b64decode(message["tts_audio"]),
                    format="audio/wav",
                    autoplay=bool(message.pop("tts_autoplay", False)),
                    width=280,
                )
            elif st.button("🔊 Speak", key=f"speak_hist_{idx}"):
                with st.spinner("Generating voice..."):
                    audio_bytes = _synthesize_speech(message["content"])
                if audio_bytes:
                    message["tts_audio"] = _encode_attachment(audio_bytes)
                    message["tts_autoplay"] = True
                    st.rerun()

_chat_value = st.chat_input(
    "Type your message, or attach an image / audio clip...",
    accept_file="multiple",
    file_type=["png", "jpg", "jpeg", "webp", "gif", "wav", "mp3", "m4a", "ogg"],
    accept_audio=True,
    audio_sample_rate=None,
    disabled=not st.session_state.model,
)

if _chat_value:
    # chat_input returns an object with .text plus .files/.audio when attachments exist.
    prompt = _chat_value.text if hasattr(_chat_value, "text") else str(_chat_value)
    attached = []
    if hasattr(_chat_value, "files") and _chat_value.files:
        attached.extend(_chat_value.files)
    # `audio` is a single UploadedFile (or None), never a list.
    _audio = getattr(_chat_value, "audio", None)
    audio_objs = [_audio] if _audio is not None else []
    attached.extend(audio_objs)

    if prompt or attached:
        images_b64 = []
        shown = []
        _AUDIO_EXT = {"wav", "mp3", "m4a", "ogg", "flac", "aac", "opus", "webm"}

        def _is_audio_item(item) -> bool:
            # Anything that came from the audio input is audio, regardless of metadata.
            if any(item is a for a in audio_objs):
                return True
            mime = getattr(item, "type", "") or ""
            if mime.startswith("audio"):
                return True
            if mime.startswith("image"):
                return False
            fname = (getattr(item, "name", "") or "").lower()
            ext = fname.rsplit(".", 1)[-1] if "." in fname else ""
            return ext in _AUDIO_EXT

        def _read_bytes(item) -> bytes:
            if isinstance(item, (bytes, bytearray)):
                return bytes(item)
            if hasattr(item, "getvalue"):
                return item.getvalue()
            if hasattr(item, "read"):
                try:
                    item.seek(0)
                except Exception:
                    pass
                return item.read()
            return b""

        for item in attached:
            try:
                raw = _read_bytes(item)
            except Exception as _diag_err:
                print(f"[attach-diag] read failed: {type(item)} err={_diag_err}", flush=True)
                continue
            print(
                f"[attach-diag] item={type(item).__name__} "
                f"name={getattr(item, 'name', None)!r} "
                f"type={getattr(item, 'type', None)!r} "
                f"len={len(raw) if raw else 0}",
                flush=True,
            )
            if not raw:
                continue
            images_b64.append(_encode_attachment(raw))
            name = getattr(item, "name", "") or "attachment"
            shown.append((name, _is_audio_item(item), raw))

        needs = []
        if attached:
            # Verify capabilities for the current model at send time, so a switch
            # made just before this submission cannot leave stale state behind.
            try:
                _live = httpx.post(
                    f"{BACKEND_URL}/models/capabilities",
                    json={"model": st.session_state.model},
                    timeout=10,
                )
                caps = _live.json().get("capabilities", []) if _live.status_code == 200 else []
                st.session_state.model_capabilities = caps
            except Exception:
                caps = st.session_state.model_capabilities
            has_audio_att = any(is_audio for _, is_audio, _ in shown)
            has_image_att = any(not is_audio for _, is_audio, _ in shown)
            if has_audio_att and not prompt.strip():
                first_audio = next(raw for _, is_audio, raw in shown if is_audio)
                try:
                    with st.spinner("Transcribing audio..."):
                        stt_resp = httpx.post(
                            f"{BACKEND_URL}/transcribe",
                            json={"audio_b64": _encode_attachment(first_audio)},
                            timeout=60,
                        )
                    if stt_resp.status_code == 200:
                        transcript = (stt_resp.json().get("text") or "").strip()
                        if transcript:
                            prompt = transcript
                except Exception:
                    pass
            # Non-vision Ollama models automatically use qwen3.5:4b vision handoff on the backend.
            if has_image_att and "vision" not in caps and st.session_state.model.startswith(("vertex:", "aistudio:")):
                needs.append("vision")
            if has_audio_att and "audio" not in caps:
                if prompt.strip():
                    # Model lacks native audio support, so forward only images + transcribed text.
                    images_b64 = [
                        _encode_attachment(raw)
                        for _, is_audio, raw in shown
                        if not is_audio
                    ]
                else:
                    needs.append("audio")

        if attached and not shown:
            st.warning("Could not read the attached file.")
        elif needs:
            st.warning(
                f"Model **{st.session_state.model}** cannot process "
                f"{' and '.join(needs)} input. Pick a model with that capability "
                "(e.g. gemma4:e4b for images, lfm3-omni for audio)."
            )
        else:
            # Add user message to chat (media kept for replay; images forwarded to the model)
            media = [
                {"kind": "audio" if is_audio else "image", "name": name,
                 "data": _encode_attachment(raw)}
                for name, is_audio, raw in shown
            ]
            st.session_state.messages.append(
                {"role": "user", "content": prompt, "images": images_b64, "media": media}
            )
            with st.chat_message("user"):
                st.markdown(prompt or "_(attachment only)_")
                for name, is_audio, raw in shown:
                    if is_audio:
                        st.audio(raw, width=280)
                    else:
                        st.image(raw, caption=name, width=260)

            # Generate assistant response
            with st.chat_message("assistant"):
                full_response = ""
                full_thinking = ""
                full_sources = []
                stats = None
                tts_stream_id = uuid.uuid4().hex if st.session_state.tts_enabled else None
                tts_executor = ThreadPoolExecutor(max_workers=1) if tts_stream_id else None
                tts_buffer = ""

                with st.status(":shimmer[Model thinking]", type="compact") as thinking_status:
                    thinking_placeholder = st.empty()

                response_placeholder = st.empty()
                if tts_stream_id:
                    _render_streaming_audio_player(f"{BACKEND_URL}/speech/stream/{tts_stream_id}")

                if True:
                    try:
                        with httpx.stream("POST", f"{BACKEND_URL}/chat", json={
                            "model": st.session_state.model,
                            "messages": st.session_state.messages,
                            "temperature": st.session_state.temperature,
                            "context_window": st.session_state.context_window,
                            "think": (
                                st.session_state.think_level
                                if st.session_state.think_levels else True
                            ) if st.session_state.thinking_enabled else False,
                            "web_search": st.session_state.web_search,
                            "deep_research": st.session_state.deep_research,
                            "search_provider": st.session_state.search_provider,
                            "tavily_api_key": st.session_state.tavily_api_key or None,
                            "system_prompt": st.session_state.system_prompt
                        }, timeout=None) as response:
                            if response.status_code != 200:
                                st.error(f"Error: {response.text}")
                            else:
                                start_time = time.perf_counter()
                                for line in response.iter_lines():
                                    if line:
                                        chunk = json.loads(line)
                                        if "search_status" in chunk:
                                            _step = chunk["search_status"]
                                            thinking_status.update(label=_step)
                                            full_thinking += f"\n\n> **{_step}**\n\n"
                                            thinking_placeholder.markdown(full_thinking)
                                        if "search_results" in chunk:
                                            seen_urls = {s["url"] for s in full_sources}
                                            for src in chunk["search_results"]:
                                                if src.get("url") and src["url"] not in seen_urls:
                                                    full_sources.append(src)
                                                    seen_urls.add(src["url"])
                                            thinking_status.update(label=":shimmer[Model thinking]")
                                        if "search_error" in chunk:
                                            st.warning(chunk["search_error"])
                                        if "error" in chunk:
                                            st.error(chunk["error"])
                                            break
                                        if "message" in chunk:
                                            model_message = chunk["message"]
                                            thought = model_message.get("thinking", "")
                                            if thought:
                                                full_thinking += thought
                                                thinking_placeholder.markdown(full_thinking)
                                            content = model_message.get("content", "")
                                            if content:
                                                full_response += content
                                                response_placeholder.markdown(full_response + "▌")
                                                if tts_executor and tts_stream_id:
                                                    tts_buffer += content
                                                    ready_sents, tts_buffer = _pop_complete_sentences(tts_buffer)
                                                    for sent in ready_sents:
                                                        tts_executor.submit(
                                                            _enqueue_tts_chunk,
                                                            tts_stream_id,
                                                            st.session_state.tts_voice,
                                                            sent,
                                                            False,
                                                        )

                                        if chunk.get("done"):
                                            elapsed = time.perf_counter() - start_time
                                            total_duration_sec = chunk.get("total_duration", 0) / 1e9 or elapsed
                                            tps = 0
                                            if "eval_count" in chunk and "eval_duration" in chunk:
                                                eval_count = chunk["eval_count"]
                                                eval_duration = chunk["eval_duration"] / 1e9
                                                tps = eval_count / eval_duration if eval_duration > 0 else 0
                                            ctx_used = (chunk.get("prompt_eval_count") or 0) + (chunk.get("eval_count") or 0)
                                            if ctx_used:
                                                st.session_state.last_ctx_used = ctx_used
                                            stats = (total_duration_sec, chunk.get("eval_count", 0), tps, ctx_used)
                    except Exception as e:
                        st.error(f"Connection error: {e}")
                    thinking_status.update(
                        label=(
                            "Model thinking" if full_thinking
                            else "No thinking output returned" if st.session_state.thinking_enabled
                            else "Thinking disabled"
                        ),
                        state="complete",
                    )

                response_placeholder.markdown(full_response or "_(No response received.)_")
                if full_sources:
                    with st.expander("Web sources"):
                        for source in full_sources:
                            st.markdown(
                                f"[{source['title']}]({source['url']})  \n{source['snippet']}"
                            )
                if stats:
                    st.caption(_format_stats_caption(stats, st.session_state.context_window))

            if tts_executor and tts_stream_id:
                tail = tts_buffer.strip()
                tts_executor.submit(
                    _enqueue_tts_chunk,
                    tts_stream_id,
                    st.session_state.tts_voice,
                    tail,
                    True,
                )
                tts_executor.shutdown(wait=False)

            if full_response:
                assistant_message = {"role": "assistant", "content": full_response}
                if full_thinking:
                    assistant_message["thinking"] = full_thinking
                if full_sources:
                    assistant_message["sources"] = full_sources
                if stats:
                    assistant_message["stats"] = stats
                st.session_state.messages.append(assistant_message)
                if not st.session_state.tts_enabled:
                    st.rerun()
