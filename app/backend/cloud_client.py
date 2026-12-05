"""Streaming clients for Vertex AI Open-Source MaaS and Google AI Studio."""

import asyncio
import json
import os
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from .search_client import _get_vertex_access_token, _get_vertex_project

VERTEX_MAAS_MODELS = []  # Local-only by default; Vertex is kept only as a search engine.
# One-off cloud chat experiments, served via Vertex (ADC token), NOT the ?key= path.
VERTEX_GEMINI_MODELS = [
    "vertexgemini:gemini-4-hydrogen",     # "Hydrogen"
    "vertexgemini:gemini-3.5-flash-lite",  # Gemini 3.5 Flash-Lite
]
AISTUDIO_MODELS = [
    "aistudio:gemini-3.5-flash-lite",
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


async def stream_vertex_gemini(
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float = 0.7,
    system_prompt: Optional[str] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """Stream a Vertex AI Gemini model via the publisher generateContent API.

    Uses Application Default Credentials (Bearer token), NOT the ?key= path.
    Model id is the bare name, e.g. 'gemini-4-hydrogen'.
    """
    clean_model = model.removeprefix("vertexgemini:")
    project = await asyncio.to_thread(_get_vertex_project)
    location = (
        os.getenv("VERTEX_LOCATION", "").strip()
        or os.getenv("GOOGLE_CLOUD_LOCATION", "").strip()
        or "global"
    )
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    url = (
        f"https://{host}/v1/projects/{project}/locations/{location}/publishers/google/models/"
        f"{clean_model}:streamGenerateContent?alt=sse"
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

    token = await asyncio.to_thread(_get_vertex_access_token, False)
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream(
            "POST", url, json=payload, headers={"Authorization": f"Bearer {token}"}
        ) as response:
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


def _to_gemini_tools(tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    """Convert OpenAI-style tool schemas to Gemini functionDeclarations."""
    if not tools:
        return None
    decls = []
    for t in tools:
        fn = t.get("function") or {}
        params = fn.get("parameters") or {"type": "object", "properties": {}}
        decls.append({"name": fn.get("name"), "description": fn.get("description", ""), "parameters": params})
    return [{"functionDeclarations": decls}]


async def vertex_gemini_turn(
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.7,
    system_prompt: Optional[str] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    """One Vertex Gemini turn supporting tool calls.

    Message dicts may carry Gemini-native parts under '_parts' (used to replay
    functionCall + thoughtSignature and functionResponse). Streams text chunks
    as {'message': {'content': ...}} and tool calls as Ollama-style
    {'message': {'tool_calls': [{'function': {...}, '_sig': ...}]}}.
    """
    import base64 as _b64  # noqa: F401  (signatures are strings; kept for parity)

    clean_model = model.removeprefix("vertexgemini:")
    project = await asyncio.to_thread(_get_vertex_project)
    location = (
        os.getenv("VERTEX_LOCATION", "").strip()
        or os.getenv("GOOGLE_CLOUD_LOCATION", "").strip()
        or "global"
    )
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    url = (
        f"https://{host}/v1/projects/{project}/locations/{location}/publishers/google/models/"
        f"{clean_model}:streamGenerateContent?alt=sse"
    )

    contents: List[Dict[str, Any]] = []
    extra_system: List[str] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            # Fold any per-turn system context (RAG evidence, math result) into
            # the system instruction so it isn't dropped for cloud models.
            if m.get("content"):
                extra_system.append(m["content"])
            continue
        if m.get("_parts"):
            contents.append({"role": m.get("_gemini_role", "user"), "parts": m["_parts"]})
            continue
        text = m.get("content") or ""
        if role in ("user", "assistant") and text:
            contents.append({"role": "model" if role == "assistant" else "user", "parts": [{"text": text}]})

    sys_text = (system_prompt or "").strip()
    if extra_system:
        sys_text = (sys_text + "\n\n" + "\n\n".join(extra_system)).strip()
    payload: Dict[str, Any] = {"contents": contents, "generationConfig": {"temperature": temperature}}
    if sys_text:
        payload["systemInstruction"] = {"parts": [{"text": sys_text}]}
    gtools = _to_gemini_tools(tools)
    if gtools:
        payload["tools"] = gtools

    token = await asyncio.to_thread(_get_vertex_access_token, False)
    text_acc: List[str] = []
    calls: List[Dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", url, json=payload, headers={"Authorization": f"Bearer {token}"}) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                ds = line[5:].strip()
                if not ds or ds == "[DONE]":
                    continue
                chunk = json.loads(ds)
                for cand in chunk.get("candidates") or []:
                    for part in (cand.get("content") or {}).get("parts") or []:
                        if part.get("text"):
                            text_acc.append(part["text"])
                            yield {"message": {"role": "assistant", "content": part["text"]}, "done": False}
                        if part.get("functionCall"):
                            fc = part["functionCall"]
                            calls.append({
                                "function": {"name": fc.get("name"), "arguments": fc.get("args") or {}},
                                "_sig": part.get("thoughtSignature", ""),
                                "_fc": fc,
                            })
    if calls:
        yield {"message": {"role": "assistant", "content": "", "tool_calls": calls}, "done": False}
    yield {"message": {"role": "assistant", "content": ""}, "done": True}
