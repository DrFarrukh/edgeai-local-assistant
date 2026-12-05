# Local LLM Chat — Web UI

React + Vite + Tailwind single-page frontend for the Local LLM Chat FastAPI backend.

```bash
npm install
npm run dev            # http://127.0.0.1:8502, proxies /api -> http://127.0.0.1:8001
```

Set `BACKEND_URL` to point the dev proxy at another backend, or `VITE_BACKEND_URL` to call an absolute API base.

Features: streaming NDJSON chat, animated Gemini-style search status, thinking panel, sources, image/audio attachments, auto-transcribe (STT), and streaming text-to-speech.
