"""Baselines (Section 7.4 of the proposal).

Baseline A - distance-only shortest route, no evidence at all.
Baseline B - the *same* adapters, validation, risk function and routing code
             as the multi-agent workflow, but a fixed sequential controller:
             each tool is called exactly once in a fixed order, any tool error
             is replaced by an empty default (0 mm rain / no reports), there
             is no conflict verification, no sufficiency assessment and the
             explanation is a fixed template.
"""
from __future__ import annotations

import time

from floodguard.agents.explanation import km, route_evidence
from floodguard.agents.specialists import incident_agent, risk_agent, weather_agent
from floodguard.agents.supervisor import validate_request
from floodguard.config import DEFAULT_LAMBDA, DISCLAIMER
from floodguard.grounding import grounding_score
from floodguard.routing import NoRouteError, plan_routes, solve
from floodguard.toolbox import Toolbox


def run_baseline_a(request: dict, tb: Toolbox) -> dict:
    t0 = time.perf_counter()
    v = validate_request({"request": request}, tb)
    if v.get("status") == "rejected":
        return {"pipeline": "baseline_a", "status": "rejected", "recommended": None, "routes": None,
                "explanation": {"claims": [], "text": f"Request not processed: {v['reject_reason']}.",
                                "grounding": {"claims": 0, "grounded": 0, "score": 1.0, "details": []}},
                "tool_log": tb.log, "outcomes": tb.outcomes(), "latency_s": time.perf_counter() - t0, "llm_usd": 0.0}
    try:
        r = tb.call("baseline_a", "routing.solve", solve, tb.net, v["origin_node"], v["dest_node"], None, 0.0,
                    "baseline_a", False)
    except NoRouteError:
        return {"pipeline": "baseline_a", "status": "error", "recommended": None, "routes": None,
                "explanation": None, "tool_log": tb.log, "outcomes": tb.outcomes(),
                "latency_s": time.perf_counter() - t0, "llm_usd": 0.0}
    ev = {"R-short": route_evidence(r)}
    claims = [{"id": "C1", "type": "route_summary", "text": f"Shortest route: {km(r.length_m)} km.",
               "evidence": ["R-short"], "names": [], "extra_numbers": []}]
    g = grounding_score(claims, ev, tb.outcomes())
    return {"pipeline": "baseline_a", "status": "ok", "recommended": "shortest",
            "routes": {"shortest": r, "risk_adjusted": r}, "evidence": ev,
            "explanation": {"claims": claims, "text": claims[0]["text"], "grounding": g},
            "tool_log": tb.log, "outcomes": tb.outcomes(), "latency_s": time.perf_counter() - t0, "llm_usd": 0.0}


def run_baseline_b(request: dict, tb: Toolbox, lam: float = DEFAULT_LAMBDA) -> dict:
    t0 = time.perf_counter()
    state: dict = {"request": request, "attempts": {}, "evidence": {}, "trace": []}
    state.update(validate_request(state, tb))
    if state.get("status") == "rejected":
        text = f"Request not processed: {state['reject_reason']}."
        return {"pipeline": "baseline_b", "status": "rejected", "recommended": None, "routes": None,
                "explanation": {"claims": [], "text": text,
                                "grounding": {"claims": 0, "grounded": 0, "score": 1.0, "details": []}},
                "tool_log": tb.log, "outcomes": tb.outcomes(), "latency_s": time.perf_counter() - t0, "llm_usd": 0.0}
    # fixed order, single attempt, silent defaults on failure
    state.update(weather_agent(state, tb))
    if state["weather_status"] != "ok":
        state["weather_status"] = "ok"
        state["weather"] = {"rain_mm_3h": 0.0, "forecast_mm_next3h": 0.0, "stale": False}
    state.update(incident_agent(state, tb))
    if state["incident_status"] != "ok":
        state["incident_status"] = "ok"
        state["incidents"], state["conflicts"] = [], []
    state["unresolved_conflicts"] = state.get("conflicts", [])
    state.update(risk_agent(state, tb))
    try:
        routes = tb.call("baseline_b", "routing.solve", plan_routes, tb.net, state["origin_node"],
                         state["dest_node"], state["hazards"], lam)
    except NoRouteError:
        return {"pipeline": "baseline_b", "status": "error", "recommended": None, "routes": None,
                "explanation": None, "tool_log": tb.log, "outcomes": tb.outcomes(),
                "latency_s": time.perf_counter() - t0, "llm_usd": 0.0}
    ev = state["evidence"]
    ev["R-short"], ev["R-risk"] = route_evidence(routes["shortest"]), route_evidence(routes["risk_adjusted"])
    s, r = routes["shortest"], routes["risk_adjusted"]
    rain = state["weather"]["rain_mm_3h"]
    n_hz = len({i for h in s.hazard_edges for i in h["incidents"]})
    claims = [
        {"id": "C1", "type": "route_summary",
         "text": f"Recommended route: {km(r.length_m)} km. Shortest route: {km(s.length_m)} km.",
         "evidence": ["R-risk", "R-short"], "names": [], "extra_numbers": []},
        {"id": "C2", "type": "weather", "text": f"Rainfall in the last 3 h: {rain} mm.",
         "evidence": ["W1"], "names": [], "extra_numbers": [3]},
    ]
    if r.hazard_edges:
        claims.append({"id": "C3", "type": "hazard_on_route",
                       "text": f"{len(r.hazard_edges)} flagged segment(s) remain on the recommended route.",
                       "evidence": ["R-risk"], "names": [], "extra_numbers": [len(r.hazard_edges)]})
    else:
        claims.append({"id": "C3", "type": "no_reports_on_route",
                       "text": "No flood reports were found along the recommended route.",
                       "evidence": ["R-risk"], "names": [], "extra_numbers": []})
    if n_hz:
        claims.append({"id": "C4", "type": "hazard_on_route",
                       "text": f"{n_hz} report(s) affect the shortest route.",
                       "evidence": ["R-short"], "names": [], "extra_numbers": [n_hz]})
    claims.append({"id": f"C{len(claims) + 1}", "type": "disclaimer", "text": DISCLAIMER, "evidence": [],
                   "names": [], "extra_numbers": []})
    g = grounding_score(claims, ev, tb.outcomes())
    return {"pipeline": "baseline_b", "status": "ok", "recommended": "risk_adjusted", "routes": routes,
            "hazards": state["hazards"], "evidence": ev,
            "explanation": {"claims": claims, "text": " ".join(c["text"] for c in claims), "grounding": g},
            "trace": state["trace"], "tool_log": tb.log, "outcomes": tb.outcomes(),
            "latency_s": time.perf_counter() - t0, "llm_usd": 0.0}
