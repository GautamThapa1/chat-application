"""Weather from Open-Meteo, put into words by code: no model call.

Open-Meteo needs no key. Free use is for non-commercial apps only and asks for
credit, which the citation gives. Only a place name is sent.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from datetime import date

import httpx

from backend.llm import web_search

PLACES_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT_SECONDS = 8
FORECAST_DAYS = 16  # the most the service gives
MAX_PLACE_CHARS = 100

UNAVAILABLE = "I couldn't get the weather right now. Try again in a little while."
NO_PLACE = "Which city should I check the weather for?"
CREDIT = '[1](<https://open-meteo.com/> "Open-Meteo weather forecast")'

# WMO weather codes: how each reads after "looks".
_SKY = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "foggy",
    **dict.fromkeys((51, 53, 55), "drizzly"), **dict.fromkeys((56, 57, 66, 67), "icy and wet"),
    **dict.fromkeys((61, 63, 80, 81), "rainy"), **dict.fromkeys((65, 82), "very rainy"),
    **dict.fromkeys((71, 73, 77, 85), "snowy"), **dict.fromkeys((75, 86), "very snowy"),
    **dict.fromkeys((95, 96, 99), "stormy"),
}
_ASKS_RAIN = re.compile(r"\b(?:rain\w*|umbrella|wet|dry)\b", re.IGNORECASE)
_WINDY_KMH = 30
_transport = None  # tests put a fake one here


def _without_query(record: logging.LogRecord) -> bool:
    """httpx logs every address it asks for; the place is in the query."""
    if isinstance(record.args, tuple):
        record.args = tuple(
            str(arg).split("?")[0] if isinstance(arg, httpx.URL) else arg for arg in record.args)
    return True


logging.getLogger("httpx").addFilter(_without_query)


class WeatherError(Exception):
    """The service could not be used."""


class OutOfRange(Exception):
    """A day the forecast does not cover."""


@dataclass(frozen=True)
class Place:
    name: str
    latitude: float
    longitude: float


def enabled() -> bool:
    return os.getenv("WEATHER_ENABLED", "0").strip() == "1"


async def _get(url: str, params: dict) -> dict:
    try:
        async with httpx.AsyncClient(transport=_transport, timeout=TIMEOUT_SECONDS) as client:
            response = await client.get(url, params=params)
        data = response.json() if response.status_code == 200 else None
    except (httpx.HTTPError, ValueError) as exc:
        raise WeatherError(type(exc).__name__) from exc
    if not isinstance(data, dict):
        raise WeatherError(f"HTTP {response.status_code}")
    return data


async def find_place(name: str) -> Place | None:
    """The best match; without what follows the comma if nothing matches it all."""
    for attempt in dict.fromkeys((name, name.split(",")[0].strip())):
        data = await _get(PLACES_URL, {"name": attempt, "count": 1, "language": "en"})
        try:
            found = (data.get("results") or [])[0]
            words = [web_search.clean_text(re.sub(r"\(.*?\)|[\[\]<>*_`]", "", str(found[key])))
                     for key in ("name", "country") if found.get(key)]
            return Place(", ".join(dict.fromkeys(w for w in words if w)),
                         float(found["latitude"]), float(found["longitude"]))
        except IndexError:
            continue
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise WeatherError(type(exc).__name__) from exc
    return None


async def report(place: Place, day: str, question: str) -> str:
    """The weather there on `day` (today, tomorrow, week or YYYY-MM-DD), by the
    place's own calendar."""
    unit = "F" if re.search(r"(?i)fahrenheit|°\s?F\b", question) else "C"
    data = await _get(FORECAST_URL, {
        "latitude": place.latitude, "longitude": place.longitude, "timezone": "auto",
        "forecast_days": FORECAST_DAYS,
        "temperature_unit": "fahrenheit" if unit == "F" else "celsius",
        "current": "temperature_2m,weather_code",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                 "precipitation_probability_max,wind_speed_10m_max"})
    try:
        daily, now = data["daily"], data["current"]
        days = [date.fromisoformat(text) for text in daily["time"]]
        rows = [{key: daily[key][n] for key in daily} for n in range(len(days))]
        if day == "week":
            return _week(place, days, rows, unit)
        index = {"today": 0, "tomorrow": 1}.get(day)
        if index is None:
            wanted = date.fromisoformat(day)
            if wanted not in days:
                raise OutOfRange
            index = days.index(wanted)
        text = _today(place, now, rows[0], unit) if index == 0 else _later(
            place, "Tomorrow" if index == 1 else f"{days[index]:%A} {days[index].day} "
            f"{days[index]:%B}", rows[index], unit)
        return f"{_rain_answer(question, rows[index])}{text} {CREDIT}"
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        raise WeatherError(type(exc).__name__) from exc


def _sky(code) -> str:
    return _SKY.get(code, "mixed")


def _rain_answer(question: str, row: dict) -> str:
    chance = row["precipitation_probability_max"]
    if chance is None or not _ASKS_RAIN.search(question):
        return ""
    if re.search(r"\bdry\b", question, re.IGNORECASE):
        return ""  # "yes" would mean the opposite
    return ("Yes, most likely. " if chance >= 60 else "Maybe. " if chance >= 30
            else "Probably not. ")


def _wet(row: dict) -> str:
    kind = "snow" if "snowy" in _sky(row["weather_code"]) else "rain"
    chance = row["precipitation_probability_max"]
    if chance is None:
        return ""
    return f"{chance}% chance of {kind}" if chance >= 20 else ""


def _windy(row: dict) -> str:
    wind = row["wind_speed_10m_max"]
    return f"windy, up to {round(wind)} km/h" if wind is not None and wind >= _WINDY_KMH else ""


def _today(place: Place, now: dict, row: dict, unit: str) -> str:
    text = (f"It's {round(now['temperature_2m'])}°{unit} and {_sky(now['weather_code'])} in "
            f"{place.name} right now. Expect a high of {round(row['temperature_2m_max'])}°{unit} "
            f"and a low of {round(row['temperature_2m_min'])}°{unit} today")
    if _wet(row):
        text += f", with a {_wet(row)}"
    elif row["precipitation_probability_max"] is not None:
        text += ", and rain is unlikely"
    return text + (f". It will be {_windy(row)}." if _windy(row) else ".")


def _later(place: Place, when: str, row: dict, unit: str) -> str:
    text = (f"{when} in {place.name} looks {_sky(row['weather_code'])}, with a high of "
            f"{round(row['temperature_2m_max'])}°{unit} and a low of "
            f"{round(row['temperature_2m_min'])}°{unit}.")
    extra = [f"there's a {_wet(row)}" if _wet(row) else "",
             f"it will be {_windy(row)}" if _windy(row) else ""]
    said = ", and ".join(part for part in extra if part)
    return f"{text} {said[0].upper()}{said[1:]}." if said else text


def _week(place: Place, days: list[date], rows: list[dict], unit: str) -> str:
    lines = [f"Here's the week ahead in {place.name}:", ""]
    for day, row in list(zip(days, rows))[:7]:
        parts = [_sky(row["weather_code"]), f"{round(row['temperature_2m_min'])} to "
                 f"{round(row['temperature_2m_max'])}°{unit}", _wet(row), _windy(row)]
        lines.append(f"- **{day:%a} {day.day} {day:%b}:** {', '.join(p for p in parts if p)}")
    lines[-1] += f" {CREDIT}"
    return "\n".join(lines)
