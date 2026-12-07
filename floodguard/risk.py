"""Deterministic, documented risk rules (Objective 3/4).

For each incident i mapped onto edge e:

    h_i = severity(i) * reliability(source_i) * verification(i) * time_factor(i)

* simulated / current reports: time_factor = freshness(age)
* historical hotspot priors:   time_factor = rain_gate(rain_mm_3h)
  (or UNKNOWN_WEATHER_PRIOR_FACTOR when weather is unavailable/stale)

Edge hazard combines independent contributions with a noisy-OR:

    H(e) = 1 - prod_i (1 - h_i)            in [0, 1]

Fresh official records supersede crowd reports on the same edge. A fresh,
impassable closure from an official or verified source removes the edge.
"Clear" crowd reports never lower a hazard on their own: they only raise a
conflict flag (silence or a single "clear" claim is not evidence of safety).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from floodguard.config import (
    CLOSURE_MIN_RELIABILITY,
    FRESH_HOURS,
    RAIN_GATES,
    SEVERITY_SCORE,
    STALE_FLOOR,
    STALE_HOURS,
    UNKNOWN_WEATHER_PRIOR_FACTOR,
    VERIFICATION_FACTOR,
)
from floodguard.tools.graph_tools import RoadNetwork
from floodguard.tools.incidents import Incident


def freshness(age_h: float) -> float:
    if age_h <= FRESH_HOURS:
        return 1.0
    if age_h >= STALE_HOURS:
        return STALE_FLOOR
    frac = (age_h - FRESH_HOURS) / (STALE_HOURS - FRESH_HOURS)
    return 1.0 - frac * (1.0 - STALE_FLOOR)


def rain_gate(rain_mm_3h: float | None) -> float:
    if rain_mm_3h is None:
        return UNKNOWN_WEATHER_PRIOR_FACTOR
    for threshold, factor in RAIN_GATES:
        if rain_mm_3h >= threshold:
            return factor
    return 0.0


@dataclass
class EdgeHazard:
    H: float = 0.0
    closed: bool = False
    contributions: list[dict] = field(default_factory=list)
    flags: set[str] = field(default_factory=set)


@dataclass
class HazardLayer:
    edges: dict[str, EdgeHazard]
    incident_edges: dict[str, list[str]]
    notices: list[dict]

    def H(self, eid: str) -> float:
        e = self.edges.get(eid)
        return e.H if e else 0.0

    def closed(self, eid: str) -> bool:
        e = self.edges.get(eid)
        return bool(e and e.closed)

    def summary(self) -> dict:
        return {
            "hazard_edges": sum(1 for e in self.edges.values() if e.H > 0),
            "closed_edges": sum(1 for e in self.edges.values() if e.closed),
            "notices": self.notices,
        }


def map_incidents(net: RoadNetwork, incidents: list[Incident]) -> dict[str, list[str]]:
    """Snap each report to every edge within its radius (both directions)."""
    out: dict[str, list[str]] = {}
    for inc in incidents:
        eids = [eid for eid, _ in net.edges_near(inc.lat, inc.lon, inc.radius_m)]
        out[inc.id] = eids
    return out


def find_conflicts(incidents: list[Incident], mapping: dict[str, list[str]], now: datetime) -> list[dict]:
    """Fresh, current (non-historical) 'clear' vs 'flooded/closed' reports that
    touch the same edge."""
    cur = [i for i in incidents if i.label != "historical" and i.age_hours(now) < STALE_HOURS]
    bad = [i for i in cur if i.status in ("flooded", "closed")]
    good = [i for i in cur if i.status == "clear"]
    conflicts = []
    for b in bad:
        for g in good:
            shared = set(mapping.get(b.id, [])) & set(mapping.get(g.id, []))
            if shared:
                conflicts.append({"hazard_report": b.id, "clear_report": g.id, "edges": sorted(shared)})
    return conflicts


def compute_hazards(
    net: RoadNetwork,
    incidents: list[Incident],
    weather: dict,
    now: datetime,
    unresolved_conflicts: list[dict] | None = None,
) -> HazardLayer:
    """``weather`` = {"available": bool, "stale": bool, "rain_mm_3h": float|None}."""
    mapping = map_incidents(net, incidents)
    rain = weather.get("rain_mm_3h") if weather.get("available") and not weather.get("stale") else None
    notices: list[dict] = []
    edges: dict[str, EdgeHazard] = {}

    # edges with a fresh official record: crowd reports there are superseded
    official_edges: set[str] = set()
    for inc in incidents:
        if inc.source_type == "official" and inc.age_hours(now) < STALE_HOURS:
            official_edges.update(mapping.get(inc.id, []))

    for inc in incidents:
        eids = mapping.get(inc.id, [])
        if not eids:
            notices.append({"type": "unmapped_report", "incident": inc.id,
                            "text": f"Report {inc.id} could not be matched to a road within {inc.radius_m:.0f} m."})
            continue
        if inc.status == "clear":
            continue
        age = inc.age_hours(now)
        base = SEVERITY_SCORE[inc.severity] * inc.reliability * VERIFICATION_FACTOR[inc.verification]
        flags: set[str] = {inc.label}
        if inc.label == "historical":
            tf = rain_gate(rain)
            flags.add("historical_prior")
            if rain is None:
                flags.add("weather_unknown_prior")
        else:
            tf = freshness(age)
            if age >= STALE_HOURS:
                flags.add("stale")
        h = round(base * tf, 4)
        is_closure = (
            inc.status == "closed"
            and inc.severity == "impassable"
            and inc.reliability >= CLOSURE_MIN_RELIABILITY
            and inc.label != "historical"
            and age < FRESH_HOURS
        )
        for eid in eids:
            if inc.source_type != "official" and eid in official_edges:
                continue  # superseded by an official record on this edge
            eh = edges.setdefault(eid, EdgeHazard())
            if is_closure:
                eh.closed = True
                flags.add("closure")
            if h > 0:
                eh.H = 1 - (1 - eh.H) * (1 - h)
                eh.contributions.append({"incident": inc.id, "h": h, "time_factor": round(tf, 3)})
            eh.flags.update(flags)

    for c in unresolved_conflicts or []:
        for eid in c["edges"]:
            if eid in edges:
                edges[eid].flags.add("conflict")
    for eh in edges.values():
        eh.H = round(min(1.0, eh.H), 4)
    edges = {k: v for k, v in edges.items() if v.H > 0 or v.closed}
    return HazardLayer(edges=edges, incident_edges=mapping, notices=notices)
