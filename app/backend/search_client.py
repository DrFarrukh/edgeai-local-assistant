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
DEFAULT_MAX_RESULTS = 25
_VERTEX_TOKEN_TTL_SECONDS = 45 * 60
_vertex_token_cache: Dict[str, object] = {"token": "", "expires_at": 0.0}


def _dedupe_results(results: List[Dict[str, str]], max_results: int) -> List[Dict[str, str]]:
    """Drop duplicate URLs and cap the list, preserving order."""
    seen: set[str] = set()
    unique: List[Dict[str, str]] = []
    for result in results:
        url = (result.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        unique.append(result)
        if len(unique) >= max_results:
            break
    return unique


def _search_ddg_sync(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> List[Dict[str, str]]:
    from ddgs import DDGS

    # ddgs returns up to `max_results` in a single call. Request a generous
    # over-fetch (it also pages internally) and de-dupe down to the cap.
    fetch_count = max(1, min(max_results, 100))
    results = DDGS(timeout=10).text(query, max_results=fetch_count)
    mapped = [
        {
            "title": result.get("title") or "Untitled result",
            "url": result.get("href", ""),
            "snippet": result.get("body", ""),
        }
        for result in results
        if result.get("href")
    ]
    return _dedupe_results(mapped, max_results)


async def _search_tavily(query: str, api_key: str, max_results: int = DEFAULT_MAX_RESULTS) -> List[Dict[str, str]]:
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.post(
            TAVILY_SEARCH_URL,
            json={
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "advanced",
                "include_raw_content": False,
            },
        )
        response.raise_for_status()
        data = response.json()

    mapped = [
        {
            "title": result.get("title") or "Untitled result",
            "url": result.get("url", ""),
            "snippet": result.get("content", ""),
        }
        for result in data.get("results", [])
        if result.get("url")
    ]
    return _dedupe_results(mapped, max_results)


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


async def vertex_available() -> bool:
    """Return True if a GCP project and access token can be resolved for Vertex grounding."""
    try:
        await asyncio.to_thread(_get_vertex_project)
        await asyncio.to_thread(_get_vertex_access_token, False)
        return True
    except Exception as exc:
        logger.info("Vertex AI grounding unavailable: %s", exc)
        return False


_VERTEX_REDIRECT_HOST = "vertexaisearch.cloud.google.com"


def _resolve_vertex_url(uri: str, title: str) -> str:
    """Vertex grounding returns opaque redirect URLs; expose the real domain when we can.

    The `title` field from grounding chunks is usually the bare source domain
    (e.g. "nust.edu.pk"). Prefer that so downstream fetch_page and the UI show a
    meaningful, clickable domain instead of a long grounding-api-redirect link.
    """
    title = (title or "").strip()
    domain_guess = title if title and "/" not in title and " " not in title else ""

    if _VERTEX_REDIRECT_HOST not in uri:
        return uri

    # Best effort: resolve the redirect to its final URL without downloading the body.
    try:
        with httpx.Client(timeout=6, follow_redirects=True) as client:
            response = client.head(uri)
            final = str(response.url)
            if final.startswith(("http://", "https://")) and _VERTEX_REDIRECT_HOST not in final:
                return final
    except Exception:
        pass

    if domain_guess:
        return f"https://{domain_guess}"
    return uri


async def _search_vertex_ai(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> List[Dict[str, str]]:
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
                            "Search Google and cite as many distinct, credible sources as possible "
                            f"while gathering current factual information for: {query}"
                        )
                    }
                ],
            }
        ],
        "tools": [{"google_search": {}}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": max(1024, max_results * 96),
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
        },
    }

    token = await asyncio.to_thread(_get_vertex_access_token, False)
    async with httpx.AsyncClient(timeout=30) as client:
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
    for idx, chunk in enumerate(chunks):
        if len(results) >= max_results:
            break
        web = chunk.get("web") or {}
        chunk_url = web.get("uri", "")
        if not chunk_url:
            continue
        snippets = chunk_snippets.get(idx)
        results.append(
            {
                "title": web.get("title") or "Google Search result",
                "url": _resolve_vertex_url(chunk_url, web.get("title") or ""),
                "snippet": " ".join(snippets) if snippets else summary_text,
            }
        )
    results = _dedupe_results(results, max_results)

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
    max_results: int = DEFAULT_MAX_RESULTS,
    tavily_api_key: str | None = None,
) -> List[Dict[str, str]]:
    """Search the web with provider preference and graceful fallbacks.

    - 'vertex': uses Google Vertex grounding when a GCP project/token is available,
      and always merges in DuckDuckGo results for extra coverage; falls back to
      DuckDuckGo only if Vertex is unavailable or errors.
    - 'tavily': uses Tavily when a key is provided (per-request or TAVILY_API_KEY),
      else DuckDuckGo.
    - 'ddg' (default): DuckDuckGo.
    """
    if not query or not query.strip():
        return []
    full_query = f"site:{site.strip()} {query.strip()}" if site and site.strip() else query.strip()
    chosen = (provider or "ddg").strip().lower()
    max_results = max(1, int(max_results))

    if chosen == "vertex":
        vertex_results: List[Dict[str, str]] = []
        if await vertex_available():
            try:
                vertex_results = await _search_vertex_ai(full_query, max_results)
            except Exception as exc:
                logger.warning("Vertex AI search failed, falling back to DuckDuckGo: %s", exc)
        if not vertex_results:
            return await asyncio.to_thread(_search_ddg_sync, full_query, max_results)
        # Merge DuckDuckGo for broader coverage (e.g. niche academic pages Vertex skips).
        try:
            ddg_results = await asyncio.to_thread(_search_ddg_sync, full_query, max_results)
        except Exception as exc:
            logger.warning("DuckDuckGo merge failed, using Vertex results only: %s", exc)
            ddg_results = []
        return _dedupe_results(vertex_results + ddg_results, max_results)

    if chosen == "tavily":
        tavily_key = (tavily_api_key or os.getenv("TAVILY_API_KEY", "")).strip()
        if tavily_key:
            try:
                return await _search_tavily(full_query, tavily_key, max_results)
            except Exception as exc:
                logger.warning("Tavily search failed, falling back to DuckDuckGo: %s", exc)

    return await asyncio.to_thread(_search_ddg_sync, full_query, max_results)


def _extract_html_sync(html_text: str, base_url: str, max_chars: int) -> Dict[str, object]:
    from urllib.parse import urljoin
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html_text, "html.parser")
    title = (soup.title.string or "").strip() if soup.title and soup.title.string else base_url

    # Collect candidate images BEFORE removing markup (og:image, <img>).
    images: List[Dict[str, str]] = []
    seen_imgs = set()

    def _add_image(url: str, alt: str = "") -> None:
        if not url:
            return
        absolute = urljoin(base_url, url.strip())
        if not absolute.startswith(("http://", "https://")):
            return
        lower = absolute.lower().split("?")[0]
        if lower.endswith((".svg", ".ico")):
            return
        if absolute in seen_imgs:
            return
        seen_imgs.add(absolute)
        images.append({"url": absolute, "alt": (alt or "").strip()[:120]})

    for meta in soup.find_all("meta"):
        prop = (meta.get("property") or meta.get("name") or "").lower()
        if prop in ("og:image", "twitter:image", "og:image:url"):
            _add_image(meta.get("content") or "")

    for img in soup.find_all("img"):
        _add_image(img.get("src") or img.get("data-src") or "", img.get("alt") or "")
        if len(images) >= 8:
            break

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside"]):
        tag.decompose()
    # Images are surfaced separately; drop them from the text pass.
    for img in soup.find_all("img"):
        img.decompose()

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
    return {"title": title, "url": base_url, "text": clean_text, "links": links, "images": images[:8]}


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
            return {"title": url, "url": str(response.url), "text": f"Unsupported content-type: {content_type}", "links": [], "images": []}
        if "html" in content_type:
            return await asyncio.to_thread(_extract_html_sync, response.text, str(response.url), max_chars)
        text = response.text[:max_chars]
        return {"title": url, "url": str(response.url), "text": text, "links": [], "images": []}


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
