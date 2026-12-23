"""The weather specialist: Open-Meteo, no model call and no web search."""

import json
import logging
from types import SimpleNamespace

import httpx
import pytest

from backend.chat import db
from backend.chat.grpc_test_support import make_user
from backend.llm import weather, web_search
from backend.llm.graph import supervisor
from tests.chat.test_web_agent import Models, call, response, run, writing

KATHMANDU = {"name": "Kathmandu", "latitude": 27.7, "longitude": 85.3, "country": "Nepal",
             "admin1": "Bagmati Province", "timezone": "Asia/Kathmandu"}
DAYS = [f"2026-12-{day}" for day in range(23, 32)] + [f"2027-01-0{day}" for day in range(1, 8)]


def forecast(**daily):
    count = len(DAYS)
    return {
        "current": {"time": "2026-12-23T12:15", "temperature_2m": 16.6,
                    "apparent_temperature": 14.1, "weather_code": 3, "wind_speed_10m": 6.4},
        "daily": {"time": DAYS, "weather_code": [3, 61] + [0] * (count - 2),
                  "temperature_2m_max": [17.4, 20.8] + [19] * (count - 2),
                  "temperature_2m_min": [8.4, 7.9] + [6] * (count - 2),
                  "precipitation_probability_max": [0, 70] + [5] * (count - 2),
                  "wind_speed_10m_max": [6.6, 32] + [8] * (count - 2), **daily}}


@pytest.fixture
def user(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "weather.db"))
    monkeypatch.setenv("DATABASE_KEY", "weather-key")
    monkeypatch.setenv("WEATHER_ENABLED", "1")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    db.init_db()
    return make_user("weather_user", "correct-horse")


@pytest.fixture
def service(monkeypatch):
    """Open-Meteo: `.places` by search name, `.forecast`, or `.down`."""
    box = SimpleNamespace(places={"Kathmandu": [KATHMANDU]}, forecast=forecast(), down=False,
                          asked=[])

    def handle(request):
        box.asked.append(dict(request.url.params) | {"host": request.url.host})
        if box.down:
            return httpx.Response(503)
        if request.url.host == "geocoding-api.open-meteo.com":
            found = box.places.get(request.url.params["name"])
            return httpx.Response(200, json={"results": found} if found else {})
        return httpx.Response(200, json=box.forecast)

    monkeypatch.setattr(weather, "_transport", httpx.MockTransport(handle))
    return box


def ask(user, place="Kathmandu", day="today", instruction="Weather in Kathmandu", message="weather?"):
    models = Models([response(call("transfer_to_weather", instruction=instruction,
                                   place=place, day=day))])
    text, _ = run(user, models, message=message)
    assert len(models.calls) == 1  # the router only
    return text


CREDIT = '[1](<https://open-meteo.com/> "Open-Meteo weather forecast")'


def test_today_says_now_and_the_day(user, service):
    assert ask(user) == (
        "It's 17°C and overcast in Kathmandu, Nepal right now. Expect a high of 17°C and a low "
        f"of 8°C today, and rain is unlikely. {CREDIT}")
    assert service.asked[1]["timezone"] == "auto"


def test_tomorrow_uses_the_places_own_days(user, service):
    assert ask(user, day="tomorrow") == (
        "Tomorrow in Kathmandu, Nepal looks rainy, with a high of 21°C and a low of 8°C. There's "
        f"a 70% chance of rain, and it will be windy, up to 32 km/h. {CREDIT}")


def test_a_question_about_rain_is_answered_first(user, service):
    assert ask(user, day="tomorrow", instruction="Will it rain in Kathmandu tomorrow?").startswith(
        "Yes, most likely. Tomorrow in Kathmandu")
    assert ask(user, instruction="Is it going to rain today?").startswith("Probably not. It's 17")


def test_a_date_and_a_week(user, service):
    assert ask(user, day="2026-12-26").startswith("Saturday 26 December in Kathmandu, Nepal looks clear")
    text = ask(user, day="week")
    assert text.startswith("Here's the week ahead in Kathmandu, Nepal:")
    assert text.count("\n- ") == 7 and "- **Thu 24 Dec:** rainy, 8 to 21°C, 70% chance of rain" in text
    assert CREDIT in text


def test_fahrenheit_when_asked(user, service):
    ask(user, instruction="Weather in Kathmandu in fahrenheit")
    assert service.asked[1]["temperature_unit"] == "fahrenheit"


def test_no_place_asks_which_city(user, service):
    assert ask(user, place="") == "Which city should I check the weather for?"
    assert service.asked == []


def test_unknown_place_asks_for_a_city(user, service):
    assert ask(user, place="Zorvanthe") == (
        "I couldn't find a place called \"Zorvanthe\". Which city is it in or near?")


BIRMINGHAM = [
    KATHMANDU | {"name": "Birmingham", "country": "United Kingdom", "admin1": "England",
                 "country_code": "GB"},
    KATHMANDU | {"name": "Birmingham", "country": "United States", "admin1": "Alabama",
                 "country_code": "US"}]


@pytest.mark.parametrize("place,country", [
    ("Birmingham", "United Kingdom"), ("Birmingham, USA", "United States"),
    ("Birmingham, Alabama, US", "United States"), ("Birmingham, UK", "United Kingdom"),
    ("Birmingham, England", "United Kingdom"), ("Birmingham, AL", "United States")])
def test_the_country_or_state_named_decides(user, service, place, country):
    service.places["Birmingham"] = BIRMINGHAM
    assert f"Birmingham, {country}" in ask(user, place=place)


def test_a_country_with_a_formal_name(user, service):
    service.places["Istanbul"] = [KATHMANDU | {
        "name": "Istanbul", "country": "Republic of Türkiye", "country_code": "TR"}]
    for place in ("Istanbul, Turkey", "Istanbul, Türkiye"):
        assert "in Istanbul, Republic of Türkiye" in ask(user, place=place)


def test_a_city_that_is_not_in_the_country_named_is_asked_about(user, service):
    service.places["Birmingham"] = BIRMINGHAM
    assert ask(user, place="Birmingham, Peru").startswith("I couldn't find a place called")


def test_raining_now_is_answered_from_now(user, service):
    service.forecast = forecast(precipitation_probability_max=[85] * len(DAYS))
    text = ask(user, instruction="Is it raining in Kathmandu right now?")
    assert text.startswith("No, not right now. It's 17°C and overcast")
    assert "with an 85% chance of rain" in text
    service.forecast = forecast(precipitation_probability_max=[10] * len(DAYS))
    service.forecast["current"]["weather_code"] = 61
    text = ask(user, instruction="Is it raining in Kathmandu right now?")
    assert text.startswith("Yes. It's 17°C and rainy") and "unlikely" not in text


def test_snow_is_not_called_rain(user, service):
    service.forecast = forecast(weather_code=[73] * len(DAYS),
                                precipitation_probability_max=[80] * len(DAYS))
    text = ask(user, day="tomorrow", instruction="Will it rain tomorrow?")
    assert text.startswith("It looks like snow rather than rain. Tomorrow")
    assert "an 80% chance of snow" in text


def test_a_weekday_and_an_unknown_day(user, service):
    assert ask(user, day="friday").startswith("Friday 25 December in Kathmandu")
    assert ask(user, day="this weekend").startswith("Here's the week ahead")


def test_service_down_gives_a_fixed_reply(user, service):
    service.down = True
    assert ask(user) == weather.UNAVAILABLE
    service.down, service.forecast = False, {"daily": "junk"}
    assert ask(user) == weather.UNAVAILABLE


def test_missing_values_are_left_out(user, service):
    count = len(DAYS)
    service.forecast = forecast(precipitation_probability_max=[None] * count,
                                wind_speed_10m_max=[None] * count)
    assert "rain is" not in ask(user) and "None" not in ask(user, day="tomorrow")


@pytest.mark.parametrize("day", ["2027-03-01", "2025-12-01"])
def test_date_past_the_forecast_goes_to_web(user, service, monkeypatch, day):
    seen = []

    async def search(question, *args, **kwargs):
        seen.append(question)
        return [web_search.Result("Climate", "https://c.example/", "March is mild.")]

    async def extract(*args, **kwargs):
        return {}

    monkeypatch.setattr(web_search, "search", search)
    monkeypatch.setattr(web_search, "extract", extract)
    models = Models([response(call("transfer_to_weather", instruction="Weather for Ramesh Karki's wedding?",
                                   place="Kathmandu", day=day))], writing("March is mild. [1]"))
    assert run(user, models)[0].startswith("March is mild.") and (
        seen == [f"Kathmandu weather {'1 March 2027' if day > '2027' else '1 December 2025'}"])


def test_off_means_not_offered(user, monkeypatch):
    def names(config):
        return [d.name for tool in config.tools for d in tool.function_declarations]
    on = supervisor.router_config(False)
    assert "transfer_to_weather" in names(on) and "transfer_to_weather" in on.system_instruction
    monkeypatch.setenv("WEATHER_ENABLED", "0")
    off = supervisor.router_config(False)
    assert "transfer_to_weather" not in names(off)
    assert "transfer_to_weather" not in off.system_instruction


def test_the_log_has_no_place(user, service, caplog):
    service.places["Zebra-7731"] = [KATHMANDU | {"name": "Zebra-7731"}]
    with caplog.at_level(logging.DEBUG):
        ask(user, place="Zebra-7731", instruction="zebra-7731", message="zebra-7731")
    ours = [r.getMessage() for r in caplog.records]
    assert "Weather outcome=answered" in " ".join(ours)
    assert "zebra-7731" not in " ".join(ours).lower()


def test_a_place_name_cannot_make_a_link(user, service):
    service.places["X"] = [KATHMANDU | {"name": "[x](https://evil.example)"}]
    assert "evil" not in ask(user, place="X") and json.dumps(service.asked)
