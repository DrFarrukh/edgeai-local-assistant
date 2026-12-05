# Local LLM Chat

A local, multi-turn chatbot with a Streamlit UI, FastAPI service, and Ollama's native streaming API. Models are discovered from Ollama at runtime. The app prefers `gemma4:e4b` when installed, otherwise it selects the first locally available model. Optional web search uses DDGS and does not require an API key, but does require internet access.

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
tests/
  test_backend.py    Backend API tests
```

The Ollama adapter boundary and stateless chat endpoint keep the app straightforward to extend with persistence, retrieval, tools, or model routing later.
