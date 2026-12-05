import json

import httpx
import pytest
import pytest_asyncio

from app.backend.main import app
from app.backend.ollama_client import _is_selectable_model


@pytest_asyncio.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as test_client:
        yield test_client


def test_non_coder_models_are_selectable():
    assert _is_selectable_model({"name": "qwen3:8b", "details": {"parent_model": ""}})
    assert not _is_selectable_model({"name": "qwen3:8b-claude-coder", "details": {}})
    # Derived tags (e.g. custom context lengths) remain selectable.
    assert _is_selectable_model({
        "name": "custom-assistant:latest",
        "details": {"parent_model": "qwen3:8b"},
    })
    assert not _is_selectable_model({"name": "", "details": {}})


@pytest.mark.asyncio
async def test_models_are_returned_dynamically(client, monkeypatch):
    async def models():
        return ["gemma4:e4b", "qwen2.5:7b"]

    monkeypatch.setattr("app.backend.main.ollama.get_models", models)
    response = await client.get("/models")
    assert response.status_code == 200
    assert response.json() == {"models": ["gemma4:e4b", "qwen2.5:7b"]}


@pytest.mark.asyncio
async def test_models_report_unavailable_ollama_as_service_unavailable(client, monkeypatch):
    async def unavailable():
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("app.backend.main.ollama.get_models", unavailable)
    response = await client.get("/models")
    assert response.status_code == 503
    assert "Ollama is unavailable" in response.json()["detail"]


@pytest.mark.asyncio
async def test_model_can_be_offloaded(client, monkeypatch):
    captured = {}

    async def unload(model):
        captured["model"] = model

    monkeypatch.setattr("app.backend.main.ollama.unload_model", unload)
    response = await client.post("/models/unload", json={"model": "qwen2.5:7b"})

    assert response.status_code == 200
    assert response.json() == {"status": "unloaded", "model": "qwen2.5:7b"}
    assert captured["model"] == "qwen2.5:7b"


@pytest.mark.asyncio
async def test_all_models_can_be_offloaded(client, monkeypatch):
    async def unload_all():
        return ["qwen3:8b", "custom-coder:latest"]

    monkeypatch.setattr("app.backend.main.ollama.unload_all_models", unload_all)
    response = await client.post("/models/unload-all")

    assert response.status_code == 200
    assert response.json() == {
        "status": "unloaded",
        "models": ["qwen3:8b", "custom-coder:latest"],
    }


@pytest.mark.asyncio
async def test_model_thinking_options_are_returned(client, monkeypatch):
    async def options(model):
        assert model == "qwen3:8b"
        return {"values": [False, "low", "max"], "default": "low"}

    monkeypatch.setattr("app.backend.main.ollama.get_thinking_options", options)
    response = await client.post(
        "/models/thinking-options", json={"model": "qwen3:8b"}
    )

    assert response.status_code == 200
    assert response.json() == {"values": [False, "low", "max"], "default": "low"}


@pytest.mark.asyncio
async def test_web_search_results_are_sent_to_model_and_returned_as_sources(client, monkeypatch):
    captured = {}

    async def search(query, max_results=25, **kwargs):
        assert query == "Latest local weather"
        return [{
            "title": "Weather report",
            "url": "https://example.com/weather",
            "snippet": "Sunny today.",
        }]

    calls = 0

    async def stream(**kwargs):
        nonlocal calls
        calls += 1
        captured.update(kwargs)
        if calls == 1:
            yield {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": "Latest local weather"}}}],
                },
                "done": True,
            }
        else:
            yield {"message": {"role": "assistant", "content": "It is sunny."}, "done": True}

    monkeypatch.setattr("app.backend.main.search_web", search)
    monkeypatch.setattr("app.backend.main.ollama.chat_stream", stream)
    response = await client.post("/chat", json={
        "model": "qwen3:8b",
        "messages": [{"role": "user", "content": "Latest local weather"}],
        "web_search": True,
    })

    chunks = [json.loads(line) for line in response.text.splitlines()]
    assert response.status_code == 200
    search_chunk = next(c for c in chunks if "search_results" in c)
    assert search_chunk["search_results"][0]["url"] == "https://example.com/weather"
    assert chunks[-1]["message"]["content"] == "It is sunny."
    assert any(m.get("role") == "tool" and "Sunny today." in m.get("content", "") for m in captured["messages"])


@pytest.mark.asyncio
async def test_chat_streams_chunks_and_final_statistics(client, monkeypatch):
    captured = {}

    async def stream(**kwargs):
        captured.update(kwargs)
        yield {"message": {"role": "assistant", "content": "Hello"}, "done": False}
        yield {"message": {"role": "assistant", "content": " there"}, "done": True,
               "eval_count": 2, "eval_duration": 1_000_000_000}

    monkeypatch.setattr("app.backend.main.ollama.chat_stream", stream)
    response = await client.post("/chat", json={
        "model": "qwen2.5:7b",
        "messages": [{"role": "user", "content": "Hi"}],
        "system_prompt": "Be helpful.", "temperature": 0.4, "context_window": 14336,
        "think": "max",
    })

    assert response.status_code == 200
    chunks = [json.loads(line) for line in response.text.splitlines()]
    assert [chunk["message"]["content"] for chunk in chunks] == ["Hello", " there"]
    assert chunks[-1]["eval_count"] == 2
    assert captured["model"] == "qwen2.5:7b"
    assert captured["temperature"] == 0.4
    assert captured["context_window"] == 14336
    assert captured["think"] == "max"
    assert captured["system_prompt"].startswith("Be helpful.")
    assert "Operational notes" in captured["system_prompt"]


@pytest.mark.asyncio
async def test_chat_stream_reports_backend_errors_without_server_crash(client, monkeypatch):
    async def broken_stream(**kwargs):
        raise httpx.ConnectError("connection refused")
        yield  # Make this an async generator.

    monkeypatch.setattr("app.backend.main.ollama.chat_stream", broken_stream)
    response = await client.post("/chat", json={
        "model": "missing", "messages": [{"role": "user", "content": "Hi"}],
    })
    assert response.status_code == 200
    assert "Ollama chat failed" in json.loads(response.text)["error"]


@pytest.mark.asyncio
async def test_chat_rejects_invalid_temperature(client):
    response = await client.post("/chat", json={
        "model": "model", "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 3,
    })
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_search_web_uses_tavily_when_api_key_set(monkeypatch):
    from app.backend import search_client

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")

    async def fake_tavily(query, api_key, max_results=25):
        assert query == "python 3.13"
        assert api_key == "tvly-test-key"
        return [{"title": "Tavily", "url": "https://tavily.com", "snippet": "Result"}]

    def fail_ddg(query, max_results=25):
        raise AssertionError("DuckDuckGo should not be called when Tavily succeeds")

    monkeypatch.setattr(search_client, "_search_tavily", fake_tavily)
    monkeypatch.setattr(search_client, "_search_ddg_sync", fail_ddg)

    results = await search_client.search_web("python 3.13", provider="tavily")
    assert results == [{"title": "Tavily", "url": "https://tavily.com", "snippet": "Result"}]


@pytest.mark.asyncio
async def test_search_web_uses_per_request_tavily_key(monkeypatch):
    from app.backend import search_client

    # Env var absent: the per-request key must still be used.
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    async def fake_tavily(query, api_key, max_results=25):
        assert api_key == "tvly-request-key"
        return [{"title": "Tavily", "url": "https://tavily.com", "snippet": "Result"}]

    def fail_ddg(query, max_results=25):
        raise AssertionError("DuckDuckGo should not be called when a Tavily key is provided")

    monkeypatch.setattr(search_client, "_search_tavily", fake_tavily)
    monkeypatch.setattr(search_client, "_search_ddg_sync", fail_ddg)

    results = await search_client.search_web(
        "python 3.13", provider="tavily", tavily_api_key="tvly-request-key"
    )
    assert results == [{"title": "Tavily", "url": "https://tavily.com", "snippet": "Result"}]


@pytest.mark.asyncio
async def test_search_web_uses_ddg_without_api_key(monkeypatch):
    from app.backend import search_client

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(
        search_client,
        "_search_ddg_sync",
        lambda q, max_results=25: [{"title": "DDG", "url": "https://duckduckgo.com", "snippet": q}],
    )

    results = await search_client.search_web("ollama")
    assert results == [{"title": "DDG", "url": "https://duckduckgo.com", "snippet": "ollama"}]


@pytest.mark.asyncio
async def test_search_web_falls_back_to_ddg_if_tavily_fails(monkeypatch):
    from app.backend import search_client

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-bad-key")

    async def broken_tavily(query, api_key, max_results=25):
        raise httpx.ConnectError("tavily unreachable")

    monkeypatch.setattr(search_client, "_search_tavily", broken_tavily)
    monkeypatch.setattr(
        search_client,
        "_search_ddg_sync",
        lambda q, max_results=25: [{"title": "DDG Fallback", "url": "https://ddg.gg", "snippet": q}],
    )

    results = await search_client.search_web("fallback test", provider="tavily")
    assert results == [{"title": "DDG Fallback", "url": "https://ddg.gg", "snippet": "fallback test"}]


@pytest.mark.asyncio
async def test_search_web_uses_vertex_when_selected(monkeypatch):
    from app.backend import search_client

    async def fake_vertex(query, max_results=25):
        assert query == "vertex query"
        return [{"title": "Vertex", "url": "https://cloud.google.com", "snippet": "Grounded"}]

    async def fake_vertex_available():
        return True

    monkeypatch.setattr(search_client, "_search_vertex_ai", fake_vertex)
    monkeypatch.setattr(search_client, "vertex_available", fake_vertex_available)
    monkeypatch.setattr(
        search_client,
        "_search_ddg_sync",
        lambda q, max_results=25: [],
    )
    results = await search_client.search_web("vertex query", provider="vertex")
    assert results == [{"title": "Vertex", "url": "https://cloud.google.com", "snippet": "Grounded"}]


@pytest.mark.asyncio
async def test_search_web_vertex_falls_back_to_ddg_on_error(monkeypatch):
    from app.backend import search_client

    async def broken_vertex(query, max_results=25):
        raise RuntimeError("vertex unavailable")

    async def fake_vertex_available():
        return True

    monkeypatch.setattr(search_client, "_search_vertex_ai", broken_vertex)
    monkeypatch.setattr(search_client, "vertex_available", fake_vertex_available)
    monkeypatch.setattr(
        search_client,
        "_search_ddg_sync",
        lambda q, max_results=25: [{"title": "DDG", "url": "https://ddg.gg", "snippet": q}],
    )

    results = await search_client.search_web("vertex fallback", provider="vertex")
    assert results == [{"title": "DDG", "url": "https://ddg.gg", "snippet": "vertex fallback"}]


@pytest.mark.asyncio
async def test_chat_passes_selected_search_provider(client, monkeypatch):
    captured = {}

    async def search(query, provider="tavily", max_results=25, **kwargs):
        captured["provider"] = provider
        return [{"title": "Vertex", "url": "https://cloud.google.com", "snippet": "Grounded"}]

    calls = 0

    async def stream(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": "Search with vertex"}}}],
                },
                "done": True,
            }
        else:
            yield {"message": {"role": "assistant", "content": "Done."}, "done": True}

    monkeypatch.setattr("app.backend.main.search_web", search)
    monkeypatch.setattr("app.backend.main.ollama.chat_stream", stream)

    response = await client.post("/chat", json={
        "model": "qwen3:8b",
        "messages": [{"role": "user", "content": "Search with vertex"}],
        "web_search": True,
        "search_provider": "vertex",
    })
    assert response.status_code == 200
    assert captured["provider"] == "vertex"


@pytest.mark.asyncio
async def test_chat_tool_call_handles_followup_query(client, monkeypatch):
    captured = {}

    async def search(query, max_results=15, **kwargs):
        captured["query"] = query
        return [{"title": "Karachi Weather", "url": "https://example.com/khi", "snippet": "28C sunny"}]

    calls = 0

    async def stream(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": "weather today in Karachi"}}}],
                },
                "done": True,
            }
        else:
            yield {"message": {"role": "assistant", "content": "It is 28C in Karachi."}, "done": True}

    monkeypatch.setattr("app.backend.main.search_web", search)
    monkeypatch.setattr("app.backend.main.ollama.chat_stream", stream)

    response = await client.post("/chat", json={
        "model": "gemma4:e4b",
        "messages": [
            {"role": "user", "content": "weather today in karachi?"},
            {"role": "assistant", "content": "I don't have real-time access."},
            {"role": "user", "content": "try again"},
        ],
        "web_search": True,
    })
    assert response.status_code == 200
    assert captured["query"] == "weather today in Karachi"


@pytest.mark.asyncio
async def test_speech_uses_vertex_tts_by_default(client, monkeypatch):
    captured = {}

    async def fake_vertex_tts(text, voice="Aoede"):
        captured["text"] = text
        captured["voice"] = voice
        return b"RIFFfakewav"

    monkeypatch.setattr("app.backend.main.synthesize_vertex_tts", fake_vertex_tts)

    response = await client.post("/speech", json={"input": "Hello world", "voice": "Kore"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content == b"RIFFfakewav"
    assert captured == {"text": "Hello world", "voice": "Kore"}


@pytest.mark.asyncio
async def test_speech_supports_ollama_provider(client, monkeypatch):
    captured = {}

    async def fake_ollama_tts(model, text, voice=None):
        captured["model"] = model
        captured["text"] = text
        return b"RIFFollamawav"

    monkeypatch.setattr("app.backend.main.ollama.synthesize_speech", fake_ollama_tts)

    response = await client.post(
        "/speech",
        json={"provider": "ollama", "model": "lfm3-omni:latest", "input": "Hi"},
    )
    assert response.status_code == 200
    assert response.content == b"RIFFollamawav"
    assert captured == {"model": "lfm3-omni:latest", "text": "Hi"}


@pytest.mark.asyncio
async def test_speech_supports_kokoro_provider(client, monkeypatch):
    captured = {}

    async def fake_kokoro_tts(text, voice="af_heart"):
        captured["text"] = text
        captured["voice"] = voice
        return b"RIFFkokorowav"

    monkeypatch.setattr("app.backend.main.synthesize_kokoro_tts", fake_kokoro_tts)

    response = await client.post(
        "/speech",
        json={"provider": "kokoro", "voice": "af_bella", "input": "Local voice"},
    )
    assert response.status_code == 200
    assert response.content == b"RIFFkokorowav"
    assert captured == {"text": "Local voice", "voice": "af_bella"}


@pytest.mark.asyncio
async def test_speech_strips_emojis_and_markdown(client, monkeypatch):
    captured = {}

    async def fake_kokoro_tts(text, voice="af_heart"):
        captured["text"] = text
        return b"RIFFclean"

    monkeypatch.setattr("app.backend.main.synthesize_kokoro_tts", fake_kokoro_tts)

    response = await client.post(
        "/speech",
        json={
            "provider": "kokoro",
            "input": "## Hello! 😊 **How** can I help [you](https://example.com)? ☀️",
        },
    )
    assert response.status_code == 200
    # Heading is now its own sentence (trailing period) so TTS pauses after it.
    assert captured["text"] == "Hello! How can I help you."


def test_clean_text_turns_table_into_natural_sentence():
    from app.backend.tts_client import clean_text_for_speech

    md = (
        "| Feature | Traditional EMG | Streaming EMG |\n"
        "|---|---|---|\n"
        "| Timing | Recorded first, analyzed later | Captured and analyzed instantly |\n"
        "| Latency | High delay | Minimal to zero delay [1] |\n"
    )
    spoken = clean_text_for_speech(md)
    assert "|" not in spoken
    # Each row is its own line so the speaker can pause between them.
    rows = spoken.split("\n")
    assert len(rows) == 2
    assert rows[0].startswith("Timing:")
    assert "Recorded first, analyzed later" in rows[0]
    assert "whereas Streaming EMG" in rows[0]
    assert "Captured and analyzed instantly" in rows[0]
    assert "Latency:" in rows[1]
    assert "[1]" not in spoken


@pytest.mark.asyncio
async def test_speech_rejects_emoji_only_without_synth(client, monkeypatch):
    called = {"n": 0}

    async def fake_kokoro_tts(text, voice="af_heart"):
        called["n"] += 1
        return b"RIFF"

    monkeypatch.setattr("app.backend.main.synthesize_kokoro_tts", fake_kokoro_tts)

    response = await client.post(
        "/speech",
        json={"provider": "kokoro", "input": "😄 😊 🎉 **"},
    )
    assert response.status_code == 422
    assert called["n"] == 0


@pytest.mark.asyncio
async def test_speech_enqueue_skips_emoji_only_chunks(client, monkeypatch):
    calls = []

    async def fake_kokoro_tts(text, voice="af_heart"):
        calls.append(text)
        return b"RIFFok"

    monkeypatch.setattr("app.backend.main.synthesize_kokoro_tts", fake_kokoro_tts)
    await client.post("/speech/enqueue", json={"stream_id": "emoji-skip", "text": "😄 🙂"})
    await client.post("/speech/enqueue", json={"stream_id": "emoji-skip", "text": "Real words.", "done": True})
    assert calls == ["Real words."]


@pytest.mark.asyncio
async def test_search_web_skips_empty_query():
    from app.backend import search_client

    assert await search_client.search_web("") == []
    assert await search_client.search_web("   ") == []


@pytest.mark.asyncio
async def test_transcribe_returns_text(client, monkeypatch):
    import base64

    async def fake_transcribe(audio_bytes):
        assert audio_bytes == b"RIFFtest"
        return "Hello from Whisper"

    monkeypatch.setattr("app.backend.main.transcribe_audio", fake_transcribe)

    response = await client.post(
        "/transcribe",
        json={"audio_b64": base64.b64encode(b"RIFFtest").decode("ascii")},
    )
    assert response.status_code == 200
    assert response.json() == {"text": "Hello from Whisper"}


@pytest.mark.asyncio
async def test_speech_enqueue_and_stream_yields_audio_chunks(client, monkeypatch):
    async def fake_kokoro(text, voice="af_heart"):
        return f"WAV:{text}".encode("ascii")

    monkeypatch.setattr("app.backend.main.synthesize_kokoro_tts", fake_kokoro)

    r1 = await client.post("/speech/enqueue", json={
        "stream_id": "teststream1",
        "text": "First sentence.",
        "provider": "kokoro",
        "voice": "af_heart",
    })
    assert r1.status_code == 200
    r2 = await client.post("/speech/enqueue", json={
        "stream_id": "teststream1",
        "text": "",
        "done": True,
        "provider": "kokoro",
    })
    assert r2.status_code == 200

    stream_resp = await client.get("/speech/stream/teststream1")
    assert stream_resp.status_code == 200
    lines = [json.loads(line) for line in stream_resp.text.splitlines() if line]
    import base64
    assert len(lines) == 1
    assert base64.b64decode(lines[0]["audio_b64"]) == b"WAV:First sentence."


@pytest.mark.asyncio
async def test_cloud_models_exclude_vertex_gemini(client):
    response = await client.get("/models/cloud")
    assert response.status_code == 200
    data = response.json()
    assert all("gemini" not in m.lower() for m in data["vertex"])
    assert any("deepseek" in m.lower() for m in data["vertex"])
    assert any("gemini" in m.lower() for m in data["aistudio"])


@pytest.mark.asyncio
async def test_chat_routes_vertex_maas_and_aistudio(client, monkeypatch):
    async def fake_vertex(**kwargs):
        assert kwargs["model"] == "vertex:deepseek-ai/deepseek-v4.1-flash-1017-maas"
        yield {"message": {"role": "assistant", "content": "From Vertex MaaS"}, "done": True}

    async def fake_aistudio(**kwargs):
        assert kwargs["model"] == "aistudio:gemini-2.5-flash-lite"
        yield {"message": {"role": "assistant", "content": "From AI Studio"}, "done": True}

    monkeypatch.setattr("app.backend.main.stream_vertex_maas", fake_vertex)
    monkeypatch.setattr("app.backend.main.stream_aistudio", fake_aistudio)

    r1 = await client.post("/chat", json={
        "model": "vertex:deepseek-ai/deepseek-v4.1-flash-1017-maas",
        "messages": [{"role": "user", "content": "Hi"}],
    })
    assert r1.status_code == 200
    assert json.loads(r1.text)["message"]["content"] == "From Vertex MaaS"

    r2 = await client.post("/chat", json={
        "model": "aistudio:gemini-2.5-flash-lite",
        "messages": [{"role": "user", "content": "Hi"}],
    })
    assert r2.status_code == 200
    assert json.loads(r2.text)["message"]["content"] == "From AI Studio"


@pytest.mark.asyncio
async def test_chat_skips_web_search_when_model_does_not_call_tool(client, monkeypatch):
    async def fail_search(query):
        raise AssertionError("search_web should not run when model does not call tool")

    async def stream(**kwargs):
        yield {"message": {"role": "assistant", "content": "Explained."}, "done": True}

    monkeypatch.setattr("app.backend.main.search_web", fail_search)
    monkeypatch.setattr("app.backend.main.ollama.chat_stream", stream)

    response = await client.post("/chat", json={
        "model": "qwen3.5:9b",
        "messages": [{"role": "user", "content": "explain concisely", "images": ["abc"]}],
        "web_search": True,
    })
    assert response.status_code == 200
    chunks = [json.loads(line) for line in response.text.splitlines()]
    assert chunks[0]["message"]["content"] == "Explained."


@pytest.mark.asyncio
async def test_extract_html_and_search_in_page(monkeypatch):
    from app.backend import search_client

    sample_html = (
        "<html><head><title>Test Docs</title></head><body>"
        "<nav>Menu</nav>"
        "<h1>Overview</h1>"
        "<p>EdgeAI runs locally on RTX 5050.</p>"
        "<p>Kokoro TTS uses 24kHz audio.</p>"
        "<a href='/details'>More details</a>"
        "</body></html>"
    )
    extracted = search_client._extract_html_sync(sample_html, "https://example.com/docs", 5000)
    assert extracted["title"] == "Test Docs"
    assert "EdgeAI runs locally" in extracted["text"]
    assert "Menu" not in extracted["text"]
    assert extracted["links"][0]["url"] == "https://example.com/details"

    async def fake_fetch(url, max_chars=40000):
        return extracted

    monkeypatch.setattr(search_client, "fetch_page", fake_fetch)
    res = await search_client.search_in_page("https://example.com/docs", "RTX 5050")
    assert any("RTX 5050" in m for m in res["matches"])


@pytest.mark.asyncio
async def test_chat_vision_handoff_for_non_vision_model(client, monkeypatch):
    captured = {}

    async def fake_caps(model):
        return ["completion", "tools", "thinking"]

    async def fake_describe(images, user_prompt="", vision_model="qwen3.5:4b"):
        assert images == ["base64img"]
        return "Receipt total: $42.00"

    async def stream(**kwargs):
        captured["messages"] = kwargs["messages"]
        yield {"message": {"role": "assistant", "content": "Total is $42.00."}, "done": True}

    monkeypatch.setattr("app.backend.main.ollama.get_capabilities", fake_caps)
    monkeypatch.setattr("app.backend.main.ollama.describe_images", fake_describe)
    monkeypatch.setattr("app.backend.main.ollama.chat_stream", stream)

    response = await client.post("/chat", json={
        "model": "qwen35-9b-128k-iq4xs:latest",
        "messages": [{"role": "user", "content": "What is the total?", "images": ["base64img"]}],
        "deep_research": True,
    })
    assert response.status_code == 200
    assert "Receipt total: $42.00" in captured["messages"][0]["content"]
    assert captured["messages"][0]["images"] == []


@pytest.mark.asyncio
async def test_chat_vision_extraction_is_cached_across_turns(client, monkeypatch):
    from app.backend import main as backend_main

    backend_main._image_extraction_cache.clear()
    describe_calls = {"n": 0}
    captured = {}

    async def fake_caps(model):
        return ["completion"]

    async def fake_describe(images, user_prompt="", vision_model="qwen3.5:4b"):
        describe_calls["n"] += 1
        return "Extracted: a chart titled Revenue"

    async def stream(**kwargs):
        captured["messages"] = kwargs["messages"]
        yield {"message": {"role": "assistant", "content": "ok"}, "done": True}

    monkeypatch.setattr("app.backend.main.ollama.get_capabilities", fake_caps)
    monkeypatch.setattr("app.backend.main.ollama.describe_images", fake_describe)
    monkeypatch.setattr("app.backend.main.ollama.chat_stream", stream)

    img = "samebase64image"
    payload = {
        "model": "qwen35-9b-128k-iq4xs:latest",
        "messages": [{"role": "user", "content": "what is this?", "images": [img]}],
    }
    await client.post("/chat", json=payload)
    # Second turn resends the same image; the vision model must NOT run again.
    await client.post("/chat", json=payload)

    assert describe_calls["n"] == 1
    assert "Extracted: a chart titled Revenue" in captured["messages"][0]["content"]
    assert captured["messages"][0]["images"] == []
