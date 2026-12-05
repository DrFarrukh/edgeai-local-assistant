"""Web search supporting Tavily, Google Vertex AI Search Grounding, and DuckDuckGo fallback."""

import asyncio
import logging
import os
import subprocess
import time
from typing import Dict, List

import httpx

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
DEFAULT_VERTEX_SEARCH_MODEL = "gemini-3-flash-preview"
_VERTEX_TOKEN_TTL_SECONDS = 45 * 60
_vertex_token_cache: Dict[str, object] = {"token": "", "expires_at": 0.0}


def _search_ddg_sync(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    from ddgs import DDGS

    results = DDGS(timeout=10).text(query, max_results=max_results)
    return [
        {
            "title": result.get("title", "Untitled result"),
            "url": result.get("href", ""),
            "snippet": result.get("body", ""),
        }
        for result in results
        if result.get("href")
    ]


async def _search_tavily(query: str, api_key: str, max_results: int = 5) -> List[Dict[str, str]]:
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.post(
            TAVILY_SEARCH_URL,
            json={
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "basic",
            },
        )
        response.raise_for_status()
        data = response.json()

    return [
        {
            "title": result.get("title") or "Untitled result",
            "url": result.get("url", ""),
            "snippet": result.get("content", ""),
        }
        for result in data.get("results", [])
        if result.get("url")
    ]


def _get_vertex_project() -> str:
    for var in ("VERTEX_PROJECT", "GOOGLE_CLOUD_PROJECT", "GCP_PROJECT"):
        val = os.getenv(var, "").strip()
        if val:
            return val
    out = subprocess.check_output(
        ["gcloud", "config", "get-value", "project"],
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=5,
    ).strip()
    if out and out != "(unset)":
        return out
    raise RuntimeError("No GCP project configured for Vertex AI")


def _get_vertex_access_token(force_refresh: bool = False) -> str:
    env_tok = os.getenv("VERTEX_ACCESS_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if not force_refresh and _vertex_token_cache["token"] and time.time() < float(_vertex_token_cache["expires_at"]):
        return str(_vertex_token_cache["token"])
    token = subprocess.check_output(
        ["gcloud", "auth", "application-default", "print-access-token"],
        stderr=subprocess.PIPE,
        text=True,
        timeout=15,
    ).strip()
    if not token:
        raise RuntimeError("Empty Vertex AI access token from gcloud ADC")
    _vertex_token_cache["token"] = token
    _vertex_token_cache["expires_at"] = time.time() + _VERTEX_TOKEN_TTL_SECONDS
    return token


async def _search_vertex_ai(query: str) -> List[Dict[str, str]]:
    project = await asyncio.to_thread(_get_vertex_project)
    location = (
        os.getenv("VERTEX_LOCATION", "").strip()
        or os.getenv("GOOGLE_CLOUD_LOCATION", "").strip()
        or "global"
    )
    model = os.getenv("VERTEX_SEARCH_MODEL", "").strip() or DEFAULT_VERTEX_SEARCH_MODEL
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    url = (
        f"https://{host}/v1/projects/{project}/locations/{location}"
        f"/publishers/google/models/{model}:generateContent"
    )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Search Google and provide current factual information "
                            f"for: {query}"
                        )
                    }
                ],
            }
        ],
        "tools": [{"google_search": {}}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 1024,
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
        },
    }

    token = await asyncio.to_thread(_get_vertex_access_token, False)
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.post(
            url,
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
        )
        if response.status_code == 401:
            token = await asyncio.to_thread(_get_vertex_access_token, True)
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
            )
        response.raise_for_status()
        data = response.json()

    candidates = data.get("candidates") or []
    if not candidates:
        return []

    candidate = candidates[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    summary_text = " ".join(p.get("text", "") for p in parts if p.get("text")).strip()

    grounding = candidate.get("groundingMetadata") or {}
    chunks = grounding.get("groundingChunks") or []
    supports = grounding.get("groundingSupports") or []

    chunk_snippets: Dict[int, List[str]] = {}
    for support in supports:
        seg_text = ((support.get("segment") or {}).get("text") or "").strip()
        if not seg_text:
            continue
        for idx in support.get("groundingChunkIndices") or []:
            chunk_snippets.setdefault(idx, []).append(seg_text)

    results: List[Dict[str, str]] = []
    for idx, chunk in enumerate(chunks[:5]):
        web = chunk.get("web") or {}
        chunk_url = web.get("uri", "")
        if not chunk_url:
            continue
        snippets = chunk_snippets.get(idx)
        results.append(
            {
                "title": web.get("title") or "Google Search result",
                "url": chunk_url,
                "snippet": " ".join(snippets) if snippets else summary_text,
            }
        )

    if not results and summary_text:
        results.append(
            {
                "title": "Google Vertex AI Search Summary",
                "url": "https://www.google.com",
                "snippet": summary_text,
            }
        )

    return results


async def search_web(
    query: str,
    provider: str = "ddg",
    site: str | None = None,
    max_results: int = 5,
) -> List[Dict[str, str]]:
    """Search the web using the selected provider ('ddg', 'tavily', or 'vertex') with DDG fallback."""
    if not query or not query.strip():
        return []
    full_query = f"site:{site.strip()} {query.strip()}" if site and site.strip() else query.strip()
    chosen = (provider or "ddg").strip().lower()

    ddg_args = (full_query,) if max_results == 5 else (full_query, max_results)
    tavily_args = (full_query, tavily_key) if "tavily_key" in locals() else ()

    if chosen == "vertex":
        try:
            return await _search_vertex_ai(full_query)
        except Exception as exc:
            logger.warning("Vertex AI search failed, falling back to DuckDuckGo: %s", exc)
            return await asyncio.to_thread(_search_ddg_sync, *ddg_args)

    if chosen == "tavily":
        tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
        if tavily_key:
            try:
                if max_results == 5:
                    return await _search_tavily(full_query, tavily_key)
                return await _search_tavily(full_query, tavily_key, max_results)
            except Exception as exc:
                logger.warning("Tavily search failed, falling back to DuckDuckGo: %s", exc)

    return await asyncio.to_thread(_search_ddg_sync, *ddg_args)


def _extract_html_sync(html_text: str, base_url: str, max_chars: int) -> Dict[str, object]:
    from urllib.parse import urljoin
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html_text, "html.parser")
    title = (soup.title.string or "").strip() if soup.title and soup.title.string else base_url
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside"]):
        tag.decompose()

    links: List[Dict[str, str]] = []
    seen_hrefs = set()
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"].strip())
        label = " ".join(a.get_text(" ", strip=True).split())
        if href.startswith(("http://", "https://")) and label and href not in seen_hrefs:
            seen_hrefs.add(href)
            links.append({"title": label[:80], "url": href})
            if len(links) >= 15:
                break

    raw_text = soup.get_text("\n")
    lines = [" ".join(line.split()) for line in raw_text.splitlines()]
    clean_text = "\n".join(line for line in lines if line)
    if len(clean_text) > max_chars:
        clean_text = clean_text[:max_chars] + "\n...[truncated]"
    return {"title": title, "url": base_url, "text": clean_text, "links": links}


async def fetch_page(url: str, max_chars: int = 8000) -> Dict[str, object]:
    """Fetch a webpage and extract clean readable text and key links."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
    }
    async with httpx.AsyncClient(timeout=15, follow_redirects=True, headers=headers) as client:
        response = await client.get(url)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        if "html" not in content_type and "text" not in content_type:
            return {"title": url, "url": str(response.url), "text": f"Unsupported content-type: {content_type}", "links": []}
        if "html" in content_type:
            return await asyncio.to_thread(_extract_html_sync, response.text, str(response.url), max_chars)
        text = response.text[:max_chars]
        return {"title": url, "url": str(response.url), "text": text, "links": []}


async def search_in_page(url: str, query: str, max_matches: int = 6) -> Dict[str, object]:
    """Search inside a webpage for lines matching keywords and return surrounding context."""
    page = await fetch_page(url, max_chars=40000)
    text = str(page.get("text") or "")
    lines = text.splitlines()
    terms = [t.lower() for t in query.split() if len(t) >= 2]
    matches: List[str] = []
    used_indices = set()

    for idx, line in enumerate(lines):
        low = line.lower()
        if terms and any(term in low for term in terms):
            start = max(0, idx - 1)
            end = min(len(lines), idx + 2)
            snippet_lines = [lines[i] for i in range(start, end) if i not in used_indices]
            if snippet_lines:
                used_indices.update(range(start, end))
                matches.append("\n".join(snippet_lines))
                if len(matches) >= max_matches:
                    break

    return {
        "title": page.get("title", url),
        "url": page.get("url", url),
        "matches": matches,
    }
