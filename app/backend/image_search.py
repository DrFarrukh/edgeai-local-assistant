"""Web image search: Unsplash (needs UNSPLASH_ACCESS_KEY) with an Openverse fallback.

Returns a small list of {url, alt, source} dicts for inline display in replies.
"""

import logging
import os
from typing import Dict, List

import httpx

logger = logging.getLogger(__name__)

UNSPLASH_SEARCH_URL = "https://api.unsplash.com/search/photos"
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
            logger.warning("Unsplash image search failed, trying Openverse: %s", exc)
    try:
        return await _search_openverse(query, max_results)
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("Openverse image search failed: %s", exc)
        return []
