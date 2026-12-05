"""Keyless weather via met.no (the same source GNOME Weather uses).

Flow: Open-Meteo geocoding (free, keyless) -> met.no locationforecast/2.0.
Returns a compact dict the frontend renders as a Gemini-style weather card.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

UA = "LocalLLM/1.0 (local-llm weather; +https://github.com/DrFarrukh/edgeai-local-assistant)"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
METNO_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"


async def geocode(place: str) -> Optional[Dict[str, Any]]:
    """Resolve a place name to {name, country, lat, lon} via Open-Meteo (keyless)."""
    place = (place or "").strip()
    if not place:
        return None
    try:
        async with httpx.AsyncClient(timeout=12, headers={"User-Agent": UA}) as client:
            resp = await client.get(GEOCODE_URL, params={"name": place, "count": 1, "language": "en"})
            resp.raise_for_status()
            results = resp.json().get("results") or []
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("Geocoding failed for %r: %s", place, exc)
        return None
    if not results:
        return None
    r = results[0]
    return {
        "name": r.get("name") or place,
        "country": r.get("country") or "",
        "admin1": r.get("admin1") or "",
        "lat": r.get("latitude"),
        "lon": r.get("longitude"),
        "timezone": r.get("timezone") or "UTC",
    }


def _symbol_to_condition(code: str) -> Tuple[str, str]:
    """Map a met.no symbol_code to (human condition, emoji group key).

    Groups: clear, partly, cloudy, fog, rain, drizzle, snow, sleet, thunder.
    """
    c = (code or "").lower()
    night = c.endswith("_night")
    if "thunder" in c:
        return ("Thunderstorm", "thunder")
    if "sleet" in c:
        return ("Sleet", "sleet")
    if "snow" in c:
        return ("Snow", "snow")
    if "heavyrain" in c:
        return ("Heavy rain", "rain")
    if "rainshowers" in c or "rain" in c:
        return ("Rain", "rain")
    if "drizzle" in c:
        return ("Drizzle", "drizzle")
    if "fog" in c:
        return ("Fog", "fog")
    if "cloudy" in c:
        # "partlycloudy" contains "cloudy"
        return ("Partly cloudy", "partly") if "partly" in c else ("Cloudy", "cloudy")
    if "fair" in c:
        return ("Fair" if not night else "Fair (night)", "partly")
    if "clearsky" in c or "clear" in c:
        return ("Clear" if not night else "Clear night", "clear")
    return ("—", "cloudy")


def _hour_label(iso: str, tz: timezone) -> str:
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        local = dt.astimezone(tz)
        return local.strftime("%-I%p").lower()
    except Exception:
        return ""


async def get_weather(place: str) -> Optional[Dict[str, Any]]:
    """Return a compact weather card payload for `place`, or None on failure."""
    loc = await geocode(place)
    if not loc or loc.get("lat") is None:
        return None
    try:
        async with httpx.AsyncClient(timeout=15, headers={"User-Agent": UA}) as client:
            resp = await client.get(
                METNO_URL, params={"lat": round(loc["lat"], 4), "lon": round(loc["lon"], 4)}
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("met.no forecast failed for %r: %s", place, exc)
        return None

    series: List[Dict[str, Any]] = data.get("properties", {}).get("timeseries") or []
    if not series:
        return None

    # Timezone from the geocoder (met.no returns UTC only).
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(loc.get("timezone") or "UTC")
    except Exception:
        tz = timezone.utc

    now = series[0]
    now_d = now["data"]["instant"]["details"]
    temp = now_d.get("air_temperature")
    symbol = (
        now["data"].get("next_1_hours", {}).get("summary", {}).get("symbol_code")
        or now["data"].get("next_6_hours", {}).get("summary", {}).get("symbol_code")
        or ""
    )
    condition, group = _symbol_to_condition(symbol)

    # High/low from the next ~24h of hourly temps.
    temps: List[float] = []
    hourly: List[Dict[str, Any]] = []
    for slot in series:
        det = slot["data"]["instant"]["details"]
        t = det.get("air_temperature")
        if isinstance(t, (int, float)):
            temps.append(t)
        n1 = slot["data"].get("next_1_hours")
        if n1 and len(hourly) < 14:
            s_code = n1.get("summary", {}).get("symbol_code", "")
            _, s_group = _symbol_to_condition(s_code)
            hourly.append(
                {
                    "time": _hour_label(slot["time"], tz),
                    "temp": round(t) if isinstance(t, (int, float)) else None,
                    "group": s_group,
                    "precip": n1.get("details", {}).get("precipitation_amount"),
                }
            )
        # Stop once we have ~24h worth for the high/low window.
        if len(temps) >= 24 and len(hourly) >= 14:
            break

    if not temps:
        return None

    return {
        "place": loc["name"],
        "region": loc.get("admin1") or "",
        "country": loc.get("country") or "",
        "temp": round(temp) if isinstance(temp, (int, float)) else None,
        "high": round(max(temps)),
        "low": round(min(temps)),
        "condition": condition,
        "group": group,
        "humidity": round(now_d.get("relative_humidity", 0) or 0),
        "wind": round(now_d.get("wind_speed", 0) or 0),
        "precip_now": now["data"].get("next_1_hours", {}).get("details", {}).get("precipitation_amount"),
        "hourly": hourly,
        "attribution": "met.no",
    }
