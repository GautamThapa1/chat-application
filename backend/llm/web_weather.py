"""Weather data pages, rewritten as sentences the web reader can cite.

A weather site may answer a search with raw JSON, where units live in key names
and no phrase is long enough to prove anything. Only numbers and short plain
strings from known fields are copied; the page stays untrusted.
"""

import json
import math
import re

MAX_FIELD_CHARS = 60
_PLAIN = re.compile(r"[\w ,.'()-]+")
_TIME = re.compile(r"\d{4}-\d\d-\d\d \d{1,2}:\d\d")


def _text(value) -> str:
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if len(value) > MAX_FIELD_CHARS or not _PLAIN.fullmatch(value):
        return ""
    return value


def _number(value) -> str:
    if type(value) not in (int, float) or not math.isfinite(value):
        return ""
    return str(value)


def readable(content: str) -> str:
    """`content` as weather sentences if it is weather JSON, else unchanged."""
    try:
        data = json.loads(content)
        place, now = data["location"], data["current"]
        name = _text(place.get("name"))
        value = {key: _number(now.get(key)) for key in (
            "temp_c", "temp_f", "feelslike_c", "humidity", "wind_kph", "chance_of_rain")}
        condition, direction = _text(now.get("condition")), _text(now.get("wind_dir"))
        country, seen = _text(place.get("country")), now.get("last_updated")
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return content
    if not name:
        return content
    lines = []
    if value["temp_c"]:
        fahrenheit = f" ({value['temp_f']} degrees Fahrenheit)" if value["temp_f"] else ""
        lines.append(
            f"The temperature in {name} is {value['temp_c']} degrees Celsius{fahrenheit}.")
    if value["feelslike_c"]:
        lines.append(f"It feels like {value['feelslike_c']} degrees Celsius in {name}.")
    if condition:
        lines.append(f"The condition in {name} is {condition.lower()}.")
    if value["humidity"]:
        lines.append(f"The humidity in {name} is {value['humidity']} percent.")
    if value["wind_kph"]:
        source = f" from the {direction}" if direction else ""
        lines.append(f"The wind in {name} is {value['wind_kph']} kph{source}.")
    if value["chance_of_rain"]:
        lines.append(f"The chance of rain in {name} is {value['chance_of_rain']} percent.")
    if not lines:
        return content
    header = f"Weather in {name}" + (f", {country}" if country else "")
    if isinstance(seen, str) and _TIME.fullmatch(seen):
        header += f", observed at {seen} local time"
    return "\n".join([f"{header}.", *lines])
