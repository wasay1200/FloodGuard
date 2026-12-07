"""Specialist agents. Each is a function ``(state, toolbox) -> state update``.

Agents may only use allow-listed tools via the Toolbox; they cannot invent
hazards, change source metadata or override closure constraints - the risk
rules and the routing engine are deterministic code.
"""
from __future__ import annotations

from floodguard.config import PILOT_CENTER
from floodguard.grounding import numbers_for
from floodguard.risk import compute_hazards, find_conflicts, map_incidents
from floodguard.tools.incidents import dedupe, validate_record
from floodguard.tools.weather import WeatherError, is_stale, weather_age_hours


def _event(state: dict, agent: str, msg: str, **data) -> list[dict]:
    return state.get("trace", []) + [{"agent": agent, "msg": msg, **data}]


# ---------------------------------------------------------------- weather
def weather_agent(state: dict, tb) -> dict:
    attempts = dict(state.get("attempts", {}))
    attempts["weather"] = attempts.get("weather", 0) + 1
    lat, lon = PILOT_CENTER
    try:
        obs = tb.call("weather_agent", "weather.fetch", tb.weather.fetch, lat, lon, tb.now)
    except WeatherError as exc:
        status = "failed_transient" if exc.transient else "failed"
        return {"attempts": attempts, "weather_status": status,
                "trace": _event(state, "weather_agent", f"weather retrieval failed ({type(exc).__name__})",
                                transient=exc.transient)}
    age = round(weather_age_hours(obs, tb.now), 1)
    stale = is_stale(obs, tb.now)
    ev = dict(state.get("evidence", {}))
    ev[obs.evidence_id] = {"kind": "weather", **obs.to_dict(), "age_hours": age, "stale": stale,
                           "_numbers": numbers_for(obs.rain_mm_3h, obs.rain_mm_24h, obs.forecast_mm_next3h, age)}
    return {"attempts": attempts, "weather_status": "ok", "weather": {**obs.to_dict(), "age_hours": age, "stale": stale},
            "evidence": ev,
            "trace": _event(state, "weather_agent",
                            f"rain {obs.rain_mm_3h} mm/3h, observation age {age} h" + (" (STALE)" if stale else ""))}


# ---------------------------------------------------------------- incidents
def incident_agent(state: dict, tb) -> dict:
    from floodguard.tools.incidents import IncidentServiceError

    attempts = dict(state.get("attempts", {}))
    attempts["incidents"] = attempts.get("incidents", 0) + 1
    try:
        raw = tb.call("incident_agent", "incidents.query", tb.incidents.query, tb.now)
    except IncidentServiceError as exc:
        status = "failed_transient" if exc.transient else "failed"
        return {"attempts": attempts, "incident_status": status,
                "trace": _event(state, "incident_agent", f"incident retrieval failed ({type(exc).__name__})",
                                transient=exc.transient)}
    valid, rejected = [], []
    for r in raw:
        inc, why = validate_record(r)
        if inc is None:
            rejected.append({"id": r.get("id", "?"), "reason": why})
        else:
            valid.append(inc)
    merged = dedupe(valid)
    mapping = map_incidents(tb.net, merged)
    conflicts = find_conflicts(merged, mapping, tb.now)
    ev = dict(state.get("evidence", {}))
    for inc in merged:
        ev[inc.id] = {"kind": "incident", **inc.to_dict(), "age_hours": round(inc.age_hours(tb.now), 1),
                      "_numbers": numbers_for(round(inc.age_hours(tb.now), 1))}
    quarantined = [i.id for i in merged if "suspicious_text_quarantined" in i.flags]
    msg = (f"{len(raw)} records: {len(merged)} valid after de-duplication, {len(rejected)} rejected, "
           f"{len(conflicts)} conflicts, {len(quarantined)} quarantined text")
    return {"attempts": attempts, "incident_status": "ok", "incidents": [i.to_dict() for i in merged],
            "rejected_records": rejected, "conflicts": conflicts, "quarantined": quarantined, "evidence": ev,
            "trace": _event(state, "incident_agent", msg)}


def verification_step(state: dict, tb) -> dict:
    """Incident agent, second pass: ask the official-status source about the
    disputed reports. Official records supersede crowd reports."""
    disputed = sorted({c["hazard_report"] for c in state.get("conflicts", [])})
    try:
        recs = tb.call("incident_agent", "official.lookup", tb.official.lookup, disputed, tb.now)
    except Exception as exc:  # official source failure leaves conflict unresolved
        return {"verify_done": True, "unresolved_conflicts": state.get("conflicts", []),
                "trace": _event(state, "incident_agent", f"official lookup failed ({type(exc).__name__})")}
    new = []
    for r in recs:
        inc, _ = validate_record(r)
        if inc is not None:
            new.append(inc)
    incidents = state["incidents"] + [i.to_dict() for i in new]
    from floodguard.tools.incidents import Incident

    objs = [Incident(**d) for d in incidents]
    mapping = map_incidents(tb.net, objs)
    official_edges = {e for i in new for e in mapping.get(i.id, [])}
    unresolved = [c for c in state.get("conflicts", []) if not (set(c["edges"]) & official_edges)]
    ev = dict(state.get("evidence", {}))
    for inc in new:
        ev[inc.id] = {"kind": "incident", **inc.to_dict(), "age_hours": round(inc.age_hours(tb.now), 1),
                      "_numbers": numbers_for(round(inc.age_hours(tb.now), 1))}
    return {"verify_done": True, "incidents": incidents, "unresolved_conflicts": unresolved,
            "resolved_by_official": [i.id for i in new], "evidence": ev,
            "trace": _event(state, "incident_agent",
                            f"official lookup for {disputed}: {len(new)} records, {len(unresolved)} conflicts unresolved")}


# ---------------------------------------------------------------- risk
def weather_context(state: dict) -> dict:
    if state.get("weather_status") == "ok":
        w = state["weather"]
        return {"available": True, "stale": w["stale"], "rain_mm_3h": w["rain_mm_3h"]}
    return {"available": False, "stale": False, "rain_mm_3h": None}


def risk_agent(state: dict, tb) -> dict:
    from floodguard.tools.incidents import Incident

    incidents = [Incident(**d) for d in state.get("incidents", [])]
    layer = compute_hazards(tb.net, incidents, weather_context(state), tb.now,
                            unresolved_conflicts=state.get("unresolved_conflicts", state.get("conflicts", [])))
    return {"hazards": layer,
            "trace": _event(state, "risk_agent",
                            f"{len(layer.edges)} hazard edges ({sum(e.closed for e in layer.edges.values())} closed)")}
