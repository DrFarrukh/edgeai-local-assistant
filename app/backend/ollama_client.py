"""Small asynchronous client for Ollama's native HTTP API."""

import json
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

OLLAMA_URL = "http://localhost:11434"


def _is_selectable_model(model: Dict[str, Any]) -> bool:
    name = model.get("name", "")
    return bool(name) and "coder" not in name.casefold()


class OllamaClient:
    def __init__(self, base_url: str = OLLAMA_URL, timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def get_all_models(self) -> List[str]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            data = response.json()
            return [model["name"] for model in data.get("models", []) if model.get("name")]

    async def get_models(self) -> List[str]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            return [
                model["name"]
                for model in response.json().get("models", [])
                if _is_selectable_model(model)
            ]

    async def unload_model(self, model: str) -> None:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/api/generate",
                json={"model": model, "keep_alive": 0, "stream": False},
            )
            response.raise_for_status()

    async def unload_all_models(self) -> List[str]:
        models = await self.get_all_models()
        for model in models:
            await self.unload_model(model)
        return models

    async def get_thinking_options(self, model: str) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/api/show",
                json={"model": model},
            )
            response.raise_for_status()
            data = response.json()

        thinking = data.get("thinking") or {}
        values = thinking.get("values")
        if not values:
            values = [False, True] if "thinking" in data.get("capabilities", []) else [False]
        elif False not in values:
            values = [False, *values]

        default = thinking.get("default", False)
        if default not in values:
            default = False
        return {"values": values, "default": default}

    async def get_capabilities(self, model: str) -> List[str]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/api/show", json={"model": model})
            response.raise_for_status()
            return list(response.json().get("capabilities", []))

    async def synthesize_speech(self, model: str, text: str, voice: Optional[str] = None) -> bytes:
        payload: Dict[str, Any] = {"model": model, "input": text}
        if voice:
            payload["voice"] = voice
        async with httpx.AsyncClient(timeout=None) as client:
            response = await client.post(f"{self.base_url}/v1/audio/speech", json=payload)
            response.raise_for_status()
            return response.content

    async def chat_stream(
        self, 
        model: str, 
        messages: List[Dict[str, Any]], 
        temperature: float = 0.7,
        context_window: int = 8192,
        think: Any = False,
        system_prompt: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        
        # Keep caller-owned history untouched and apply the current prompt exactly once.
        messages = [message.copy() for message in messages if message.get("role") != "system"]
        if system_prompt and system_prompt.strip():
            messages.insert(0, {"role": "system", "content": system_prompt.strip()})

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": think,
            "options": {
                "temperature": temperature,
                "num_ctx": context_window,
            }
        }
        if tools:
            payload["tools"] = tools

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line:
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise RuntimeError("Ollama returned invalid streaming data") from exc

    async def rewrite_search_query(
        self,
        model: str,
        messages: List[Dict[str, Any]],
    ) -> Optional[str]:
        """Decide if web search is needed and return a standalone query, or None if not needed."""
        recent = [
            {
                "role": m["role"],
                "content": (
                    m.get("content", "")[:300]
                    if m.get("role") == "assistant"
                    else m.get("content", "")
                ),
                "has_images": bool(m.get("images")),
            }
            for m in messages[-6:]
            if m.get("role") in ("user", "assistant") and (m.get("content") or m.get("images"))
        ]
        if not recent:
            return None
        history_text = "\n".join(
            f"{m['role'].capitalize()}: "
            f"{'[attached image/audio] ' if m['has_images'] else ''}{m['content']}"
            for m in recent
        )
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Decide if the user's latest message needs a live web search. "
                        "If it is a greeting, a request to explain/summarize an attached image or audio, "
                        "creative writing, or general conversation that does NOT need external/current web facts, "
                        "output ONLY: NONE\n"
                        "Otherwise, write a concise standalone web search query resolving any follow-up context "
                        "(e.g. 'try again' or 'rain tomorrow?'). Output ONLY the query or NONE."
                    ),
                },
                {"role": "user", "content": history_text},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 64},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        query = ((data.get("message") or {}).get("content") or "").strip().strip('"\'')
        if not query or query.upper() == "NONE":
            return None
        if len(query) <= 200:
            return query
        return ""

    async def describe_images(
        self,
        images: List[str],
        user_prompt: str = "",
        vision_model: str = "qwen3.5:4b",
    ) -> str:
        """Extract thorough OCR and visual details using a vision model, then offload it."""
        instruction = (
            "Extract all text (exact OCR), numbers, dates, names, entities, tables, "
            "and key visual details from the attached image(s) so another model can "
            "research and answer the user's request accurately."
        )
        if user_prompt.strip():
            instruction += f"\n\nUser request: {user_prompt.strip()}"
        payload = {
            "model": vision_model,
            "messages": [{"role": "user", "content": instruction, "images": images}],
            "stream": False,
            "think": False,
            "keep_alive": 0,
            "options": {"temperature": 0.1, "num_ctx": 16384},
        }
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
            return ((data.get("message") or {}).get("content") or "").strip()
        finally:
            try:
                await self.unload_model(vision_model)
            except Exception:
                pass
