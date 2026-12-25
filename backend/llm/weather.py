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
from shared_common.common import spans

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
_ASKS_NOW = re.compile(r"\b(?:now|currently|raining|at the moment)\b", re.IGNORECASE)
_WET = ("drizzly", "icy and wet", "rainy", "very rainy", "stormy")
_WINDY_KMH = 30
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
DAY_WORDS = ("today", "tomorrow", "week", *_WEEKDAYS)
_COUNTRIES = {"usa": "united states", "us": "united states", "america": "united states",
              "uk": "united kingdom", "great britain": "united kingdom",
              "uae": "united arab emirates", "turkey": "tr", "czech republic": "czechia",
              "holland": "netherlands", "the netherlands": "netherlands"}
_STATES = dict(pair.split(":") for pair in """
al:alabama ak:alaska az:arizona ar:arkansas ca:california co:colorado ct:connecticut de:delaware
fl:florida ga:georgia hi:hawaii id:idaho il:illinois in:indiana ia:iowa ks:kansas ky:kentucky
la:louisiana me:maine md:maryland ma:massachusetts mi:michigan mn:minnesota ms:mississippi
mo:missouri mt:montana ne:nebraska nv:nevada oh:ohio ok:oklahoma or:oregon pa:pennsylvania
tn:tennessee tx:texas ut:utah vt:vermont va:virginia wa:washington wi:wisconsin wy:wyoming
nh:new_hampshire nj:new_jersey nm:new_mexico ny:new_york nc:north_carolina nd:north_dakota
ri:rhode_island sc:south_carolina sd:south_dakota wv:west_virginia dc:district_of_columbia
""".replace("\n", " ").split())
_STATES = {code: name.replace("_", " ") for code, name in _STATES.items()}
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
    with spans.step("weather_request"):
        try:
            async with httpx.AsyncClient(transport=_transport, timeout=TIMEOUT_SECONDS) as client:
                response = await client.get(url, params=params)
            data = response.json() if response.status_code == 200 else None
        except (httpx.HTTPError, ValueError) as exc:
            raise WeatherError(type(exc).__name__) from exc
        if not isinstance(data, dict):
            raise WeatherError(f"HTTP {response.status_code}")
        return data


def _same_place(found: dict, parts: list[str]) -> bool:
    """Whether every part after the comma ("Alabama", "USA") is where this is."""
    where = {str(found.get(key) or "").casefold()
             for key in ("country", "country_code", "admin1", "admin2")} - {""}
    country = str(found.get("country") or "").casefold()  # may be "Republic of Türkiye"
    return all({part, _COUNTRIES.get(part), _STATES.get(part)} & where
               or country.endswith(f" {part}") for part in parts)


async def find_place(name: str) -> Place | None:
    """The best match, in the country or state named after the comma if one is:
    the service drops nothing it does not know, so a wrong one must not pass."""
    city, *rest = [part.strip() for part in name.split(",")]
    rest = [part.casefold().replace(".", "") for part in rest if part]
    data = await _get(PLACES_URL, {"name": city, "count": 50 if rest else 1, "language": "en"})
    try:
        found = next((f for f in data.get("results") or [] if _same_place(f, rest)), None)
        if found is None:
            return None
        words = [web_search.clean_text(re.sub(r"\(.*?\)|[\[\]<>*_`]", "", str(found[key])))
                 for key in ("name", "country") if found.get(key)]
        return Place(", ".join(dict.fromkeys(w for w in words if w)),
                     float(found["latitude"]), float(found["longitude"]))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise WeatherError(type(exc).__name__) from exc


async def report(place: Place, day: str, question: str) -> str:
    """The weather there on `day` (one of DAY_WORDS or YYYY-MM-DD), by the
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
        if day in _WEEKDAYS:
            index = next(n for n, d in enumerate(days) if d.weekday() == _WEEKDAYS.index(day))
        if index is None:
            wanted = date.fromisoformat(day)
            if wanted not in days:
                raise OutOfRange
            index = days.index(wanted)
        text = _today(place, now, rows[0], unit) if index == 0 else _later(
            place, "Tomorrow" if index == 1 else f"{days[index]:%A} {days[index].day} "
            f"{days[index]:%B}", rows[index], unit)
        return f"{_rain_answer(question, rows[index], now if index == 0 else None)}{text} {CREDIT}"
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        raise WeatherError(type(exc).__name__) from exc


def _sky(code) -> str:
    return _SKY.get(code, "mixed")


def _rain_answer(question: str, row: dict, now: dict | None) -> str:
    """The first words for a question about rain; `now` is given for today."""
    if not _ASKS_RAIN.search(question) or re.search(r"\bdry\b", question, re.IGNORECASE):
        return ""  # for "dry", a "yes" would mean the opposite
    if now and _ASKS_NOW.search(question):
        return "Yes. " if _sky(now["weather_code"]) in _WET else "No, not right now. "
    chance = row["precipitation_probability_max"]
    if chance is None:
        return ""
    if chance >= 30 and "snowy" in _sky(row["weather_code"]):
        return "It looks like snow rather than rain. "
    return ("Yes, most likely. " if chance >= 60 else "Maybe. " if chance >= 30
            else "Probably not. ")


def _wet(row: dict) -> str:
    kind = "snow" if "snowy" in _sky(row["weather_code"]) else "rain"
    chance = row["precipitation_probability_max"]
    if chance is None:
        return ""
    return f"{chance}% chance of {kind}" if chance >= 20 else ""


def _a(phrase: str) -> str:
    return f"{'an' if phrase.startswith('8') else 'a'} {phrase}"


def _windy(row: dict) -> str:
    wind = row["wind_speed_10m_max"]
    return f"windy, up to {round(wind)} km/h" if wind is not None and wind >= _WINDY_KMH else ""


def _today(place: Place, now: dict, row: dict, unit: str) -> str:
    text = (f"It's {round(now['temperature_2m'])}°{unit} and {_sky(now['weather_code'])} in "
            f"{place.name} right now. Expect a high of {round(row['temperature_2m_max'])}°{unit} "
            f"and a low of {round(row['temperature_2m_min'])}°{unit} today")
    if _wet(row):
        text += f", with {_a(_wet(row))}"
    elif row["precipitation_probability_max"] is not None and not (
            {_sky(now["weather_code"]), _sky(row["weather_code"])} & set(_WET)):
        text += ", and rain is unlikely"
    return text + (f". It will be {_windy(row)}." if _windy(row) else ".")


def _later(place: Place, when: str, row: dict, unit: str) -> str:
    text = (f"{when} in {place.name} looks {_sky(row['weather_code'])}, with a high of "
            f"{round(row['temperature_2m_max'])}°{unit} and a low of "
            f"{round(row['temperature_2m_min'])}°{unit}.")
    extra = [f"there's {_a(_wet(row))}" if _wet(row) else "",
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
