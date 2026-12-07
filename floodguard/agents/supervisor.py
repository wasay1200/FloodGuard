"""Supervisor and LangGraph workflow (Objective 3).

The supervisor is a structured state machine: after every specialist step
control returns to it, it inspects the shared state and chooses the next
action with explicit, documented rules:

  validate request -> weather (retry once if transient) -> incidents (retry
  once if transient) -> verify conflicts (only if any) -> risk -> route ->
  assess evidence sufficiency -> explain -> check grounding (re-explain once,
  dropping ungrounded claims) -> finalize

Every decision is appended to the trace with its rationale.
"""
from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from floodguard.agents.explanation import explanation_agent, render, route_evidence
from floodguard.agents.specialists import incident_agent, risk_agent, verification_step, weather_agent
from floodguard.config import DEFAULT_LAMBDA, SNAP_MAX_DISTANCE_M, STALE_HOURS
from floodguard.grounding import grounding_score
from floodguard.routing import NoRouteError, plan_routes
from floodguard.toolbox import Toolbox

MAX_ATTEMPTS = 2  # first try + one retry for transient failures


class FloodState(TypedDict, total=False):
    request: dict
    lam: float
    next: str
    request_checked: bool
    origin_node: int
    dest_node: int
    reject_reason: str
    weather_status: str | None
    weather: dict
    incident_status: str | None
    incidents: list[dict]
    rejected_records: list[dict]
    conflicts: list[dict]
    unresolved_conflicts: list[dict]
    resolved_by_official: list[str]
    quarantined: list[str]
    verify_done: bool
    hazards: Any
    routes: dict | None
    route_error: str
    status: str | None
    abstain_reason: str
    uncertainty_reasons: list[str]
    explanation: dict | None
    attempts: dict
    evidence: dict
    trace: list[dict]


# ------------------------------------------------------------------ helpers
def validate_request(state: FloodState, tb: Toolbox) -> dict:
    req = state["request"]
    o, d = req["origin"], req["destination"]
    for name, p in (("origin", o), ("destination", d)):
        if not tb.net.in_pilot_area(p["lat"], p["lon"]):
            return {"request_checked": True, "status": "rejected",
                    "reject_reason": f"{name} is outside the Karachi East pilot area"}
    on, od_ = tb.net.nearest_node(o["lat"], o["lon"])
    dn, dd = tb.net.nearest_node(d["lat"], d["lon"])
    if max(od_, dd) > SNAP_MAX_DISTANCE_M:
        return {"request_checked": True, "status": "rejected",
                "reject_reason": f"a point is more than {SNAP_MAX_DISTANCE_M:g} m from the road network"}
    if on == dn:
        return {"request_checked": True, "status": "rejected", "reject_reason": "origin and destination coincide"}
    return {"request_checked": True, "origin_node": on, "dest_node": dn}


def assess(state: FloodState) -> dict:
    """Evidence-sufficiency rules -> status ok | uncertain | abstain."""
    w_ok = state.get("weather_status") == "ok"
    w = state.get("weather") or {}
    i_ok = state.get("incident_status") == "ok"
    wet = (not w_ok) or w.get("stale") or w.get("rain_mm_3h", 0) >= 1.0 or w.get("forecast_mm_next3h", 0) >= 1.0
    reasons = []
    if not i_ok and wet:
        why = "flood-report feed unavailable" + (" and weather unavailable" if not w_ok else
                                                 " while rain is observed or forecast")
        return {"status": "abstain", "abstain_reason": why, "uncertainty_reasons": [why]}
    if not i_ok:
        reasons.append("flood-report feed unavailable (dry conditions observed)")
    if not w_ok:
        reasons.append("weather unavailable")
    elif w.get("stale"):
        reasons.append("weather observation stale")
    if state.get("unresolved_conflicts"):
        reasons.append("unresolved conflicting reports")
    ev = state.get("evidence", {})
    if any(e.get("kind") == "incident" and e["label"] != "historical" and e["status"] != "clear"
           and e["age_hours"] >= STALE_HOURS for e in ev.values()):
        reasons.append("stale reports")
    if state.get("quarantined"):
        reasons.append("report text quarantined")
    return {"status": "uncertain" if reasons else "ok", "uncertainty_reasons": reasons}


def decide(state: FloodState) -> tuple[str, str]:
    """Return (next_node, rationale)."""
    at = state.get("attempts", {})
    if not state.get("request_checked"):
        return "validate", "request not yet validated"
    if state.get("status") == "rejected":
        if state.get("explanation") is None:
            return "explain", f"request rejected ({state.get('reject_reason')}) - explain without tool calls"
        return "finalize", "rejection explained"
    ws = state.get("weather_status")
    if ws is None:
        return "weather", "rainfall context needed for hotspot priors and notices"
    if ws == "failed_transient" and at.get("weather", 0) < MAX_ATTEMPTS:
        return "weather", "transient weather failure - retry once"
    is_ = state.get("incident_status")
    if is_ is None:
        return "incidents", "flood reports needed for edge hazards"
    if is_ == "failed_transient" and at.get("incidents", 0) < MAX_ATTEMPTS:
        return "incidents", "transient incident-feed failure - retry once"
    if is_ == "ok" and state.get("conflicts") and not state.get("verify_done"):
        return "verify", f"{len(state['conflicts'])} conflicting report pair(s) - consult official source"
    if state.get("hazards") is None:
        return "risk", "evidence gathered - compute edge hazards"
    if state.get("routes") is None and not state.get("route_error"):
        return "route", "hazard layer ready - solve routes deterministically"
    if state.get("route_error"):
        return "finalize", "no route could be computed"
    if state.get("status") is None:
        return "assess", "check evidence sufficiency"
    exp = state.get("explanation")
    if exp is None:
        return "explain", "produce evidence-grounded explanation"
    if exp["grounding"]["score"] < 1.0 and at.get("explain", 0) < MAX_ATTEMPTS:
        return "explain", "ungrounded claims found - regenerate without them"
    return "finalize", "all steps complete"


# ------------------------------------------------------------------ workflow
def build_workflow(tb: Toolbox, use_llm: bool = False):
    def supervisor(state: FloodState) -> dict:
        nxt, why = decide(state)
        return {"next": nxt, "trace": state.get("trace", []) + [{"agent": "supervisor", "msg": f"-> {nxt}: {why}"}]}

    def n_validate(state):
        return validate_request(state, tb)

    def n_weather(state):
        return weather_agent(state, tb)

    def n_incidents(state):
        return incident_agent(state, tb)

    def n_verify(state):
        return verification_step(state, tb)

    def n_risk(state):
        return risk_agent(state, tb)

    def n_route(state):
        try:
            routes = tb.call("routing_engine", "routing.solve", plan_routes, tb.net, state["origin_node"],
                             state["dest_node"], state["hazards"], state.get("lam", DEFAULT_LAMBDA))
        except NoRouteError as exc:
            return {"route_error": str(exc)}
        ev = dict(state.get("evidence", {}))
        ev["R-short"] = route_evidence(routes["shortest"])
        ev["R-risk"] = route_evidence(routes["risk_adjusted"])
        return {"routes": routes, "evidence": ev}

    def n_assess(state):
        upd = assess(state)
        return {**upd, "trace": state.get("trace", []) + [
            {"agent": "supervisor", "msg": f"status={upd['status']} {upd.get('uncertainty_reasons', [])}"}]}

    def n_explain(state):
        if state.get("explanation") is not None:  # second pass: drop ungrounded claims
            exp = state["explanation"]
            bad = {d["id"] for d in exp["grounding"]["details"] if not d["grounded"]}
            claims = [c for c in exp["claims"] if c["id"] not in bad]
            g = grounding_score(claims, state.get("evidence", {}), tb.outcomes())
            at = dict(state.get("attempts", {}))
            at["explain"] = at.get("explain", 0) + 1
            return {"attempts": at, "explanation": {**exp, "claims": claims, "text": render(claims), "grounding": g}}
        return explanation_agent(state, tb, use_llm=use_llm)

    def n_finalize(state):
        return {}

    g = StateGraph(FloodState)
    nodes = {"supervisor": supervisor, "validate": n_validate, "weather": n_weather, "incidents": n_incidents,
             "verify": n_verify, "risk": n_risk, "route": n_route, "assess": n_assess, "explain": n_explain,
             "finalize": n_finalize}
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.set_entry_point("supervisor")
    workers = [n for n in nodes if n not in ("supervisor", "finalize")]
    g.add_conditional_edges("supervisor", lambda s: s["next"], {n: n for n in workers + ["finalize"]})
    for n in workers:
        g.add_edge(n, "supervisor")
    g.add_edge("finalize", END)
    return g.compile()


def run_agentic(request: dict, tb: Toolbox, lam: float = DEFAULT_LAMBDA, use_llm: bool = False) -> dict:
    t0 = time.perf_counter()
    app = build_workflow(tb, use_llm=use_llm)
    init: FloodState = {"request": request, "lam": lam, "attempts": {}, "evidence": {}, "trace": [],
                        "weather_status": None, "incident_status": None, "hazards": None, "routes": None,
                        "status": None, "explanation": None}
    final = app.invoke(init, {"recursion_limit": 60})
    latency = time.perf_counter() - t0
    status = final.get("status") or ("error" if final.get("route_error") else "error")
    recommended = None
    if status in ("ok", "uncertain") and final.get("routes"):
        recommended = "risk_adjusted"
    llm = (final.get("explanation") or {}).get("llm") or {}
    return {"pipeline": "agentic", "status": status, "recommended": recommended, "routes": final.get("routes"),
            "hazards": final.get("hazards"), "explanation": final.get("explanation"),
            "evidence": final.get("evidence", {}), "trace": final.get("trace", []), "tool_log": tb.log,
            "outcomes": tb.outcomes(), "latency_s": latency, "llm_usd": llm.get("usd", 0.0),
            "reject_reason": final.get("reject_reason"), "abstain_reason": final.get("abstain_reason"),
            "uncertainty_reasons": final.get("uncertainty_reasons", [])}
