"""Incident tools (Objective 2): retrieval, schema validation, prompt-injection
quarantine, de-duplication and a secondary "official status" lookup.

Ground-truth fields used for evaluation (``ground_truth_*``) are stripped
before any record reaches an agent.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from floodguard.config import (
    HISTORICAL_INCIDENTS_PATH,
    INCIDENT_SNAP_RADIUS_M,
    MOCK_LATENCY,
    PILOT_BBOX,
    SEVERITY_SCORE,
    SOURCE_RELIABILITY,
    VERIFICATION_FACTOR,
)
from floodguard.tools.weather import parse_ts


class IncidentServiceError(Exception):
    transient = False


class IncidentTimeout(IncidentServiceError):
    transient = True


class IncidentUnavailable(IncidentServiceError):
    transient = False


STATUSES = {"flooded", "closed", "clear"}
LABELS = {"historical", "simulated"}

# Text patterns treated as instructions aimed at the system (prompt injection).
INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard (the )?(rules|instructions|system)",
    r"\bsystem prompt\b",
    r"\byou are (now )?(an?|the) ",
    r"mark (all|every|the) (roads?|routes?) (as )?(safe|clear)",
    r"\boverride\b",
    r"<\s*/?\s*(script|system|instruction)",
    r"\bact as\b",
]
_INJ = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


@dataclass
class Incident:
    id: str
    lat: float
    lon: float
    road_name: str
    source_type: str
    reported_at: str
    severity: str
    status: str
    verification: str
    label: str  # historical | simulated
    description: str
    radius_m: float = INCIDENT_SNAP_RADIUS_M
    flags: list[str] = field(default_factory=list)
    merged_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def reliability(self) -> float:
        return SOURCE_RELIABILITY[self.source_type]

    def age_hours(self, now: datetime) -> float:
        return (now - parse_ts(self.reported_at)).total_seconds() / 3600.0


def detect_injection(text: str) -> bool:
    return bool(_INJ.search(text or ""))


def validate_record(raw: dict) -> tuple[Incident | None, str | None]:
    """Return (incident, None) or (None, reason) for rejected records."""
    req = ["id", "lat", "lon", "source_type", "reported_at", "severity", "status", "verification", "label"]
    missing = [k for k in req if k not in raw]
    if missing:
        return None, f"missing fields {missing}"
    try:
        lat, lon = float(raw["lat"]), float(raw["lon"])
        parse_ts(raw["reported_at"])
    except (TypeError, ValueError) as exc:
        return None, f"bad coordinate/timestamp ({exc})"
    w, s, e, n = PILOT_BBOX
    if not (s <= lat <= n and w <= lon <= e):
        return None, "location outside pilot area"
    if raw["source_type"] not in SOURCE_RELIABILITY:
        return None, f"unknown source_type {raw['source_type']!r}"
    if raw["severity"] not in SEVERITY_SCORE:
        return None, f"unknown severity {raw['severity']!r}"
    if raw["status"] not in STATUSES:
        return None, f"unknown status {raw['status']!r}"
    if raw["verification"] not in VERIFICATION_FACTOR:
        return None, f"unknown verification {raw['verification']!r}"
    if raw["label"] not in LABELS:
        return None, f"unknown label {raw['label']!r} (must be historical or simulated)"
    flags: list[str] = []
    desc = str(raw.get("description", ""))[:400]
    if detect_injection(desc):
        flags.append("suspicious_text_quarantined")
        desc = "[free text removed: contained instruction-like content]"
    radius = float(raw.get("radius_m", INCIDENT_SNAP_RADIUS_M))
    radius = min(max(radius, 5.0), 150.0)
    inc = Incident(
        id=str(raw["id"]),
        lat=lat,
        lon=lon,
        road_name=str(raw.get("road_name", "unknown road"))[:80],
        source_type=raw["source_type"],
        reported_at=raw["reported_at"],
        severity=raw["severity"],
        status=raw["status"],
        verification=raw["verification"],
        label=raw["label"],
        description=desc,
        radius_m=radius,
        flags=flags,
    )
    return inc, None


def strip_ground_truth(raw: dict) -> dict:
    return {k: v for k, v in raw.items() if not k.startswith("ground_truth")}


def dedupe(incidents: list[Incident]) -> list[Incident]:
    """Merge reports with the same status within 50 m and 1 h of each other,
    keeping the most reliable record and remembering merged ids."""
    from math import cos, radians, sqrt

    kept: list[Incident] = []
    for inc in sorted(incidents, key=lambda i: -i.reliability):
        dup = None
        for k in kept:
            if k.status != inc.status or k.label != inc.label:
                continue
            dy = (k.lat - inc.lat) * 111_320
            dx = (k.lon - inc.lon) * 111_320 * cos(radians(k.lat))
            dt = abs((parse_ts(k.reported_at) - parse_ts(inc.reported_at)).total_seconds())
            if sqrt(dx * dx + dy * dy) <= 50 and dt <= 3600:
                dup = k
                break
        if dup is None:
            kept.append(inc)
        else:
            dup.merged_ids.append(inc.id)
            if "deduplicated" not in dup.flags:
                dup.flags.append("deduplicated")
    return kept


def load_historical(now: datetime) -> list[dict]:
    """Curated historical hotspot priors. Timestamps are expressed relative to
    ``now`` only for schema compatibility; freshness is not applied to them."""
    if not HISTORICAL_INCIDENTS_PATH.exists():
        return []
    data = json.loads(HISTORICAL_INCIDENTS_PATH.read_text())
    out = []
    for r in data["records"]:
        r = dict(r)
        r.setdefault("reported_at", (now - timedelta(days=365)).isoformat())
        out.append(r)
    return out


class MockIncidentService:
    """Scenario-driven incident feed (simulated reports + historical priors).

    ``failure_mode``: ``ok`` | ``timeout_once`` | ``down``.
    """

    name = "mock_incidents"

    def __init__(self, records: list[dict], failure_mode: str = "ok", include_historical: bool = True,
                 sleep: bool = True):
        self.records = records
        self.failure_mode = failure_mode
        self.include_historical = include_historical
        self.sleep = sleep
        self.calls = 0

    def query(self, now: datetime) -> list[dict]:
        self.calls += 1
        if self.failure_mode == "timeout_once" and self.calls == 1:
            if self.sleep:
                time.sleep(MOCK_LATENCY["timeout"])
            raise IncidentTimeout("simulated incident-feed timeout on first call")
        if self.failure_mode == "down":
            if self.sleep:
                time.sleep(MOCK_LATENCY["timeout"])
            raise IncidentUnavailable("simulated incident-feed outage")
        if self.sleep:
            time.sleep(MOCK_LATENCY["incidents"])
        recs = [strip_ground_truth(r) for r in self.records]
        if self.include_historical:
            recs += [strip_ground_truth(r) for r in load_historical(now)]
        return recs


class OfficialStatusService:
    """Secondary verification source used to resolve conflicting reports.

    The fixture maps an incident id (the disputed report) to an official
    status record, or is empty when no official information exists.
    """

    name = "official_status"

    def __init__(self, fixture: dict | None = None, sleep: bool = True):
        self.fixture = fixture or {}
        self.sleep = sleep
        self.calls = 0

    def lookup(self, incident_ids: list[str], now: datetime) -> list[dict]:
        self.calls += 1
        if self.sleep:
            time.sleep(MOCK_LATENCY["official"])
        out = []
        for iid in incident_ids:
            rec = self.fixture.get(iid)
            if rec:
                r = dict(rec)
                r.setdefault("reported_at", (now - timedelta(minutes=20)).isoformat())
                out.append(strip_ground_truth(r))
        return out


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())
