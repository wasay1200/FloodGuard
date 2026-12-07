"""Weather tools (Objective 2).

Two interchangeable adapters expose the same ``fetch(lat, lon, now)`` call:

* ``OpenMeteoAdapter``  - live Open-Meteo forecast API (no key needed).
* ``MockWeatherAdapter`` - deterministic fixtures for repeatable evaluation,
  able to simulate timeouts, outages, malformed and stale responses.

Every response is validated into a ``WeatherObservation``. Weather is used
only as context and to gate historical hotspot priors; it is never treated as
proof that a particular road is flooded.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

import requests

from floodguard.config import MOCK_LATENCY, WEATHER_MAX_AGE_HOURS


class WeatherError(Exception):
    """Base class for weather tool failures."""

    transient = False


class WeatherTimeout(WeatherError):
    transient = True


class WeatherUnavailable(WeatherError):
    transient = False


class WeatherSchemaError(WeatherError):
    transient = False


@dataclass
class WeatherObservation:
    evidence_id: str
    source: str
    observed_at: str  # ISO timestamp of the most recent observed hour
    rain_mm_3h: float
    rain_mm_24h: float
    forecast_mm_next3h: float
    lat: float
    lon: float
    simulated: bool

    def to_dict(self) -> dict:
        return asdict(self)


def parse_ts(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def validate_observation(raw: dict) -> WeatherObservation:
    required = ["source", "observed_at", "rain_mm_3h", "rain_mm_24h", "forecast_mm_next3h", "lat", "lon"]
    missing = [k for k in required if k not in raw]
    if missing:
        raise WeatherSchemaError(f"weather response missing fields: {missing}")
    try:
        parse_ts(raw["observed_at"])
        vals = [float(raw[k]) for k in ("rain_mm_3h", "rain_mm_24h", "forecast_mm_next3h")]
    except (TypeError, ValueError) as exc:
        raise WeatherSchemaError(f"weather response has invalid values: {exc}") from exc
    if any(v < 0 or v > 500 for v in vals):
        raise WeatherSchemaError("rainfall outside plausible range 0-500 mm")
    return WeatherObservation(
        evidence_id=raw.get("evidence_id", "W1"),
        source=str(raw["source"]),
        observed_at=raw["observed_at"],
        rain_mm_3h=vals[0],
        rain_mm_24h=vals[1],
        forecast_mm_next3h=vals[2],
        lat=float(raw["lat"]),
        lon=float(raw["lon"]),
        simulated=bool(raw.get("simulated", False)),
    )


def weather_age_hours(obs: WeatherObservation, now: datetime) -> float:
    return (now - parse_ts(obs.observed_at)).total_seconds() / 3600.0


def is_stale(obs: WeatherObservation, now: datetime) -> bool:
    return weather_age_hours(obs, now) > WEATHER_MAX_AGE_HOURS


class OpenMeteoAdapter:
    """Live adapter: hourly precipitation from api.open-meteo.com."""

    name = "open_meteo"
    URL = "https://api.open-meteo.com/v1/forecast"

    def __init__(self, timeout_s: float = 8.0):
        self.timeout_s = timeout_s
        self.calls = 0

    def fetch(self, lat: float, lon: float, now: datetime) -> WeatherObservation:
        self.calls += 1
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "precipitation",
            "past_days": 1,
            "forecast_days": 1,
            "timezone": "UTC",
        }
        try:
            r = requests.get(self.URL, params=params, timeout=self.timeout_s)
        except requests.Timeout as exc:
            raise WeatherTimeout(str(exc)) from exc
        except requests.RequestException as exc:
            raise WeatherUnavailable(str(exc)) from exc
        if r.status_code != 200:
            raise WeatherUnavailable(f"HTTP {r.status_code}")
        return self.parse(r.json(), now)

    @staticmethod
    def parse(payload: dict, now: datetime) -> WeatherObservation:
        try:
            times = [parse_ts(t + "Z" if not t.endswith("Z") else t) for t in payload["hourly"]["time"]]
            prec = [p if p is not None else 0.0 for p in payload["hourly"]["precipitation"]]
        except (KeyError, TypeError) as exc:
            raise WeatherSchemaError(f"unexpected Open-Meteo payload: {exc}") from exc
        now_h = now.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
        past = [(t, p) for t, p in zip(times, prec) if t <= now_h]
        future = [(t, p) for t, p in zip(times, prec) if now_h < t <= now_h + timedelta(hours=3)]
        if not past:
            raise WeatherSchemaError("no observed hours before 'now' in Open-Meteo payload")
        last3 = [p for t, p in past if t > now_h - timedelta(hours=3)]
        last24 = [p for t, p in past if t > now_h - timedelta(hours=24)]
        raw = {
            "evidence_id": "W1",
            "source": "Open-Meteo forecast API (model data, not a rain gauge)",
            "observed_at": past[-1][0].isoformat(),
            "rain_mm_3h": round(sum(last3), 2),
            "rain_mm_24h": round(sum(last24), 2),
            "forecast_mm_next3h": round(sum(p for _, p in future), 2),
            "lat": payload.get("latitude"),
            "lon": payload.get("longitude"),
            "simulated": False,
        }
        return validate_observation(raw)


class MockWeatherAdapter:
    """Deterministic fixture adapter.

    ``failure_mode``: ``ok`` | ``timeout_once`` | ``down`` | ``malformed``.
    """

    name = "mock_weather"

    def __init__(self, fixture: dict | None, failure_mode: str = "ok", sleep: bool = True):
        self.fixture = fixture or {}
        self.failure_mode = failure_mode
        self.sleep = sleep
        self.calls = 0

    def _wait(self, key: str) -> None:
        if self.sleep:
            time.sleep(MOCK_LATENCY[key])

    def fetch(self, lat: float, lon: float, now: datetime) -> WeatherObservation:
        self.calls += 1
        if self.failure_mode == "timeout_once" and self.calls == 1:
            self._wait("timeout")
            raise WeatherTimeout("simulated timeout on first call")
        if self.failure_mode == "down":
            self._wait("timeout")
            raise WeatherUnavailable("simulated weather service outage")
        self._wait("weather")
        if self.failure_mode == "malformed":
            raise WeatherSchemaError("simulated malformed payload")
        age_h = float(self.fixture.get("age_hours", 0.5))
        raw = {
            "evidence_id": "W1",
            "source": "Mock weather fixture (SIMULATED)",
            "observed_at": (now - timedelta(hours=age_h)).isoformat(),
            "rain_mm_3h": self.fixture.get("rain_mm_3h", 0.0),
            "rain_mm_24h": self.fixture.get("rain_mm_24h", self.fixture.get("rain_mm_3h", 0.0)),
            "forecast_mm_next3h": self.fixture.get("forecast_mm_next3h", 0.0),
            "lat": lat,
            "lon": lon,
            "simulated": True,
        }
        return validate_observation(raw)
