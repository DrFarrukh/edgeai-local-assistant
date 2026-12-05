"""Streaming clients for Vertex AI Open-Source MaaS and Google AI Studio."""

import asyncio
import json
import os
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from .search_client import _get_vertex_access_token, _get_vertex_project

VERTEX_MAAS_MODELS = [
    "vertex:deepseek-ai/deepseek-v4.1-flash-1017-maas",
    "vertex:meta/llama-4-scout-17b-16e-instruct-maas",
    "vertex:qwen/qwen3-235b-a22b-instruct-2507-maas",
]
AISTUDIO_MODELS = [
    "aistudio:gemini-2.5-flash-lite",
]


def _get_aistudio_key() -> str:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(var, "").strip()
        if val:
            return val
    env_file = Path(__file__).resolve().parents[2] / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                val = v.strip().strip("'\"")
                if val:
                    return val
    return ""


async def stream_vertex_maas(
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float = 0.7,
    system_prompt: Optional[str] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """Stream chat completions from Vertex AI Open-Source MaaS (non-Gemini)."""
    clean_model = model.removeprefix("vertex:")
    if "gemini" in clean_model.lower():
        raise ValueError("Gemini models are disabled on Vertex AI MaaS")

    project = await asyncio.to_thread(_get_vertex_project)
    location = (
        os.getenv("VERTEX_LOCATION", "").strip()
        or os.getenv("GOOGLE_CLOUD_LOCATION", "").strip()
        or "global"
    )
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    url = f"https://{host}/v1/projects/{project}/locations/{location}/endpoints/openapi/chat/completions"

    oai_messages: List[Dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        oai_messages.append({"role": "system", "content": system_prompt.strip()})
    for m in messages:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            oai_messages.append({"role": m["role"], "content": m["content"]})

    payload = {
        "model": clean_model,
        "messages": oai_messages,
        "temperature": temperature,
        "stream": True,
    }

    token = await asyncio.to_thread(_get_vertex_access_token, False)
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream(
            "POST",
            url,
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    yield {"message": {"role": "assistant", "content": ""}, "done": True}
                    return
                chunk = json.loads(data_str)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or ""
                if content:
                    yield {"message": {"role": "assistant", "content": content}, "done": False}
    yield {"message": {"role": "assistant", "content": ""}, "done": True}


async def stream_aistudio(
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float = 0.7,
    system_prompt: Optional[str] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """Stream chat completions from Google AI Studio (GEMINI_API_KEY)."""
    api_key = _get_aistudio_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY is not set for Google AI Studio")

    clean_model = model.removeprefix("aistudio:")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{clean_model}:streamGenerateContent?alt=sse&key={api_key}"
    )

    contents = []
    for m in messages:
        role = m.get("role")
        text = m.get("content", "")
        if role in ("user", "assistant") and text:
            contents.append({
                "role": "model" if role == "assistant" else "user",
                "parts": [{"text": text}],
            })

    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {"temperature": temperature},
    }
    if system_prompt and system_prompt.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_prompt.strip()}]}

    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                chunk = json.loads(data_str)
                for cand in chunk.get("candidates") or []:
                    for part in (cand.get("content") or {}).get("parts") or []:
                        text = part.get("text") or ""
                        if text:
                            yield {"message": {"role": "assistant", "content": text}, "done": False}
    yield {"message": {"role": "assistant", "content": ""}, "done": True}
