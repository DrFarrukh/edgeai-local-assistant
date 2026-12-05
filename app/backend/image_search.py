"""Web image search: Unsplash (needs UNSPLASH_ACCESS_KEY), then Wikimedia Commons
(no key — great for places, landmarks, objects, people), then Openverse (CC images).

Returns a small list of {url, alt, source, credit} dicts for inline display in replies.
"""

import logging
import os
from typing import Dict, List

import httpx

logger = logging.getLogger(__name__)

UNSPLASH_SEARCH_URL = "https://api.unsplash.com/search/photos"
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_SEARCH_URL = "https://api.openverse.org/v1/images/"


async def _search_unsplash(query: str, access_key: str, max_results: int) -> List[Dict[str, str]]:
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(
            UNSPLASH_SEARCH_URL,
            params={"query": query, "per_page": max_results, "orientation": "landscape"},
            headers={"Authorization": f"Client-ID {access_key}"},
        )
        resp.raise_for_status()
        data = resp.json()
    results: List[Dict[str, str]] = []
    for item in data.get("results", []):
        url = (item.get("urls") or {}).get("regular") or (item.get("urls") or {}).get("small")
        if not url:
            continue
        results.append(
            {
                "url": url,
                "alt": (item.get("alt_description") or item.get("description") or query).strip()[:140],
                "source": item.get("links", {}).get("html") or "https://unsplash.com",
                "credit": f"Photo by {item.get('user', {}).get('name', 'Unsplash')} on Unsplash",
            }
        )
    return results


async def _search_commons(query: str, max_results: int) -> List[Dict[str, str]]:
    """Wikimedia Commons via the MediaWiki API — no key required.

    Strong coverage for real subjects (cities, landmarks, people, objects).
    """
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": "6",  # File namespace
        "gsrlimit": str(max(1, max_results)),
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime",
        "iiurlwidth": "1024",
    }
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(COMMONS_API_URL, params=params, headers={"User-Agent": "LocalLLM/1.0 (image search)"})
        resp.raise_for_status()
        data = resp.json()
    pages = (data.get("query") or {}).get("pages") or {}
    results: List[Dict[str, str]] = []
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime") or ""
        if mime and not mime.startswith("image/"):
            continue
        if mime == "image/svg+xml":  # often icons/logos, skip
            continue
        title = page.get("title") or ""
        if any(w in title.lower() for w in ("logo", "icon", "seal", "crest")):
            continue
        url = info.get("thumburl") or info.get("url")
        if not url:
            continue
        meta = info.get("extmetadata") or {}
        raw_title = title.removeprefix("File:").rsplit(".", 1)[0]
        desc = meta.get("ImageDescription", {}).get("value") or raw_title
        # Strip any HTML from the description, fall back to a clean title.
        alt = " ".join(str(desc).split())[:140] or raw_title
        results.append(
            {
                "url": url,
                "alt": alt,
                "source": info.get("descriptionurl") or page.get("title") or "https://commons.wikimedia.org",
                "credit": "Wikimedia Commons",
            }
        )
    return results


async def _search_openverse(query: str, max_results: int) -> List[Dict[str, str]]:
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(
            OPENVERSE_SEARCH_URL,
            params={"q": query, "page_size": max_results, "license_type": "all-cc"},
        )
        resp.raise_for_status()
        data = resp.json()
    results: List[Dict[str, str]] = []
    for item in data.get("results", []):
        url = item.get("url") or item.get("thumbnail")
        if not url:
            continue
        results.append(
            {
                "url": url,
                "alt": (item.get("title") or query).strip()[:140],
                "source": item.get("foreign_landing_url") or item.get("detail_url") or url,
                "credit": f"{item.get('title', 'Image')} — {item.get('source', 'Openverse')}",
            }
        )
    return results


async def search_images(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Search for a few illustrative images for the given query."""
    if not query or not query.strip():
        return []
    query = query.strip()
    key = os.getenv("UNSPLASH_ACCESS_KEY", "").strip()
    if key:
        try:
            results = await _search_unsplash(query, key, max_results)
            if results:
                return results
        except Exception as exc:  # pragma: no cover - network dependent
            logger.warning("Unsplash image search failed, trying Wikimedia Commons: %s", exc)
    try:
        results = await _search_commons(query, max_results)
        if results:
            return results
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("Wikimedia Commons image search failed, trying Openverse: %s", exc)
    try:
        return await _search_openverse(query, max_results)
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("Openverse image search failed: %s", exc)
        return []
