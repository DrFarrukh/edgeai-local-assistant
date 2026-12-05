# Local LLM Chat

A local, multi-turn chatbot with a Streamlit UI, FastAPI service, and Ollama's native streaming API. Models are discovered from Ollama at runtime. The app prefers `gemma4:e4b` when installed, otherwise it selects the first locally available model. Optional web search uses DDGS and does not require an API key, but does require internet access.

## Hardware notes (8 GB VRAM)

This build is tuned for a machine with **8 GB of VRAM**, which constrains context sizes and how many models can be resident at once:

- **Context windows below 16k are removed** from the picker — they are too small for real conversations plus tool output.
- **`qwen3.5:9b` is hard-capped to a 32k context window** (auto-selected for that model). Larger windows do not fit reliably in 8 GB on this build, so the picker shows only 32k for it.
- **One large model at a time:** with each model taking ~100% of VRAM, only a single model can be resident. When a different model is needed (e.g. verifying a plot with the vision model `lfm3-vl`), the current one is offloaded first. Offloading also discards Ollama's prompt (KV) cache, so the next turn re-processes the prompt (slower first token — the conversation itself is never lost).

## Fedora / Linux setup

### 1. Install system prerequisites

On Fedora:

```bash
sudo dnf install -y python3 python3-pip python3-devel gcc
```

Install Ollama using its official Linux installer (or your distribution's supported package):

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Start Ollama. If the system service was installed:

```bash
sudo systemctl enable --now ollama
```

For a user-managed service instead, run `ollama serve` in its own terminal. Download at least one model; for example:

```bash
ollama pull gemma4:e4b
```

Ollama should be reachable at `http://localhost:11434`.

### 2. Install the Python app

From the project directory:

```bash
cd ~/Desktop/Local_LLM
python3 -m venv ~/lla
source ~/lla/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `~/lla` is already your virtual environment, skip the `venv` creation command and activate it.

### 3. Run the application

In terminal 1, start the backend:

```bash
cd ~/Desktop/Local_LLM
source ~/lla/bin/activate
uvicorn app.backend.main:app --host 127.0.0.1 --port 8001
```

In terminal 2, start the frontend:

```bash
cd ~/Desktop/Local_LLM
source ~/lla/bin/activate
streamlit run app/frontend/app.py
```

Open the URL printed by Streamlit (normally `http://localhost:8501`). The backend defaults to `http://localhost:8001`; override it with `CHAT_BACKEND_URL` if needed. Ollama defaults to `http://localhost:11434`.

### Modern React web UI (recommended)

A modern React + Vite + Tailwind single-page app lives in `app/web/`. It talks to the same FastAPI backend and includes animated, Gemini-style search status, streaming chat, sources, thinking panel, attachments, and voice. Requires Node 20+.

Either run it in one shot:

```bash
cd ~/Desktop/Local_LLM
./run-web.sh            # starts backend (:8001) + web UI (:8502)
```

Or start the two pieces manually:

```bash
# terminal 1 — backend
uvicorn app.backend.main:app --host 127.0.0.1 --port 8001

# terminal 2 — web UI
cd app/web
npm install
npm run dev             # http://127.0.0.1:8502
```

The web UI proxies `/api/*` to the backend (see `app/web/vite.config.ts`; set `BACKEND_URL` to change it). The original Streamlit UI remains available as a fallback.

## Tests

With `~/lla` activated, from the project directory run:

```bash
pytest -q
```

Backend tests exercise API responses and streaming without requiring a running Ollama server. Actual inference requires Ollama and a downloaded model.

## Project structure

```text
app/
  backend/
    main.py          FastAPI routes and NDJSON streaming
    ollama_client.py Ollama tags/chat API adapter
    search_client.py No-API-key web search
    schemas.py       Validated API request/response models
  frontend/
    app.py           Streamlit interface and session conversation
  web/               React + Vite + Tailwind web UI (modern alternative)
    src/
      App.tsx        Layout, streaming orchestration, TTS/STT
      components/    Sidebar, Composer, MessageBubble, ThinkingPanel, SearchLine
      lib/           API client, types, settings, utils
run-web.sh           Launches backend + web UI together
tests/
  test_backend.py    Backend API tests
```

The Ollama adapter boundary and stateless chat endpoint keep the app straightforward to extend with persistence, retrieval, tools, or model routing later.
