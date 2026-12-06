"""Small asynchronous client for Ollama's native HTTP API."""

import json
import logging
import os
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434"

# How long Ollama keeps a chat model resident after a request. A long keep_alive
# keeps models like the IQ4_XS variant loaded between turns instead of reloading.
DEFAULT_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")


def _is_selectable_model(model: Dict[str, Any]) -> bool:
    name = model.get("name", "")
    return bool(name) and "coder" not in name.casefold()


def _sampling_options(model: str, temperature: float, think: Any) -> Dict[str, Any]:
    """Return per-model sampling defaults (using recommended temp when slider is at 0.7)."""
    m = (model or "").lower()
    is_default_temp = abs(temperature - 0.7) < 1e-6
    thinking_on = bool(think) and str(think).lower() not in ("false", "0", "off", "none")

    if "qwen3.5" in m or "qwen35" in m:
        return {
            "temperature": (0.6 if thinking_on else 0.7) if is_default_temp else temperature,
            "top_p": 0.95 if thinking_on else 0.80,
            "top_k": 20,
            # Keep presence_penalty low so coding retries aren't penalized for rewriting lines.
            "presence_penalty": 0.3,
        }
    if "gemma4" in m:
        return {
            "temperature": 1.0 if is_default_temp else temperature,
            "top_p": 0.95,
            "top_k": 64,
        }
    if "lfm3" in m:
        return {
            "temperature": 0.1 if is_default_temp else temperature,
            "top_k": 50,
            "repeat_penalty": 1.1,
        }
    return {"temperature": temperature}


class OllamaClient:
    def __init__(self, base_url: str = OLLAMA_URL, timeout: float = 10.0, keep_alive: str = DEFAULT_KEEP_ALIVE):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive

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
        force_cpu: bool = False,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        
        # Keep caller-owned history untouched and apply the current prompt exactly once.
        messages = [message.copy() for message in messages if message.get("role") != "system"]
        if system_prompt and system_prompt.strip():
            messages.insert(0, {"role": "system", "content": system_prompt.strip()})

        options = _sampling_options(model, temperature, think)
        options["num_ctx"] = context_window
        options["num_predict"] = -1
        if force_cpu:
            options["num_gpu"] = 0

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": think,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        if tools:
            payload["tools"] = tools
        logger.info(
            "chat_stream model=%s num_ctx=%s temp=%s top_k=%s top_p=%s keep_alive=%s think=%s tools=%d msgs=%d",
            model,
            options.get("num_ctx"),
            options.get("temperature"),
            options.get("top_k"),
            options.get("top_p"),
            payload.get("keep_alive"),
            think,
            len(tools or []),
            len(messages),
        )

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
            "You are a meticulous image analyst. Describe the image(s) exhaustively so "
            "another text-only model can answer follow-up questions without seeing them:\n"
            "1. What it is: the overall subject, scene, product, document, chart, diagram, "
            "screenshot, photo, or UI — and its likely purpose.\n"
            "2. All visible text (exact OCR): transcribe every word, number, label, caption, "
            "button, heading, and code snippet verbatim, preserving structure.\n"
            "3. Layout & structure: sections, tables (rows/columns and their values), lists, "
            "menus, panels, and spatial relationships.\n"
            "4. Important features & details: objects, people, colors, quantities, data "
            "values, trends in charts, states, and anything notable or unusual.\n"
            "5. If it is a document/form: all fields, filled values, dates, names, and "
            "signatures. If a chart/table: axis labels, units, and key data points.\n"
            "Do not speculate about unseen content. Be complete and precise."
        )
        if user_prompt.strip():
            instruction += f"\n\nUser request (for focus): {user_prompt.strip()}"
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

    async def verify_plot(
        self,
        image_b64: str,
        request_text: str,
        vision_model: str = "lfm3-vl:latest",
        unload_after: bool = True,
        num_ctx: int = 8192,
        stdout_text: str = "",
    ) -> str:
        """Look at a generated figure and judge whether it matches the request.

        Returns a short verdict, e.g. 'OK: correct circle with shaded region' or
        'ISSUE: the circle looks elliptical (aspect not equal); region unshaded'.
        """
        stdout_note = ""
        if stdout_text.strip():
            stdout_note = (
                "\n(5) If the figure title/labels display computed numbers, verify they match the "
                "script's printed stdout below — if the plot shows different/hardcoded numbers, "
                "flag ISSUE: and tell it to interpolate the variables with rf'...':\n"
                f"{stdout_text.strip()[:400]}"
            )
        instruction = (
            "You are a strict reviewer of a generated math/data figure. Compare the image "
            "to the user's request and report VISUAL/PLOTTING problems (do not invent data, "
            "and do NOT re-solve the math yourself).\n"
            "Check figure quality: (1) are the curves/shapes recognizable and complete "
            "(e.g. a circle must be round AND fully drawn, not a half-circle unless asked)? "
            "(2) is the specific region the user asked to shade actually shaded? (3) are points/"
            "labels/legend/title present and placed as asked (not floating off the curve)? "
            "(4) is the figure readable (sensible limits, equal aspect) and complete?"
            f"{stdout_note}\n"
            "Reply in two lines max. Start with 'OK:' if it looks correct, or 'ISSUE:' followed "
            "by the concrete PLOTTING problem(s) and a one-line plotting fix. Never suggest "
            "re-deriving a verified stdout number."
            f"\n\nUser request: {request_text[:600]}"
        )
        payload = {
            "model": vision_model,
            "messages": [{"role": "user", "content": instruction, "images": [image_b64]}],
            "stream": False,
            "think": False,
            "keep_alive": 0 if unload_after else self.keep_alive,
            "options": {"temperature": 0.1, "num_ctx": num_ctx},
        }
        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                response = await client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
            return ((data.get("message") or {}).get("content") or "").strip()
        except Exception:
            return ""
        finally:
            if unload_after:
                try:
                    await self.unload_model(vision_model)
                except Exception:
                    pass
