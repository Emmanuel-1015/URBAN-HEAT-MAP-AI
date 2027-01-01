"""City search through the Open-Meteo geocoding API."""

import requests

from uhp.config import HTTP_HEADERS

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"


class GeocodeError(RuntimeError):
    """The place search could not be completed."""


def search_places(name: str, count: int = 5) -> list[dict]:
    """Return matching places with coordinates. An empty name returns nothing."""
    query = name.strip()
    if not query:
        return []
    try:
        response = requests.get(
            GEOCODE_URL,
            params={"name": query, "count": count, "language": "en", "format": "json"},
            headers=HTTP_HEADERS,
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise GeocodeError("Place search did not respond.") from exc
    except ValueError as exc:
        raise GeocodeError("Place search returned an unreadable response.") from exc
    places = []
    for result in payload.get("results") or []:
        latitude = result.get("latitude")
        longitude = result.get("longitude")
        if latitude is None or longitude is None:
            continue
        place_name = result.get("name") or "Unknown place"
        admin = result.get("admin1") or ""
        country = result.get("country") or ""
        label_parts = [place_name]
        if admin and admin != place_name:
            label_parts.append(admin)
        if country:
            label_parts.append(country)
        places.append(
            {
                "name": place_name,
                "label": ", ".join(label_parts),
                "latitude": float(latitude),
                "longitude": float(longitude),
                "country": country,
                "admin1": admin,
            }
        )
    return places
