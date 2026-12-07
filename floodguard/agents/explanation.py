"""Explanation agent: turns validated evidence + route metrics into a list of
evidence-tagged claims, then renders them as text.

Default mode is deterministic (template claims). If ``use_llm`` is set and an
Anthropic credential is available, Claude may *re-phrase* the claims; the
result is accepted only if it passes the same number/wording checks,
otherwise the template text is used.
"""
from __future__ import annotations

import re

from floodguard.config import (DEFAULT_LAMBDA, DISCLAIMER, FORBIDDEN_WORDS, LLM_MODEL, LLM_PRICE_PER_MTOK,
                               STALE_HOURS, WEATHER_MAX_AGE_HOURS)
from floodguard.grounding import _ID, _numbers, grounding_score, numbers_for


def km(m: float) -> str:
    return f"{m / 1000:.2f}"


def route_evidence(r) -> dict:
    return {"kind": "route", "length_m": r.length_m, "hazard_exposure": r.hazard_exposure,
            "hazard_edges": r.hazard_edges, "roads": r.roads,
            "_numbers": numbers_for(km(r.length_m), round(r.hazard_exposure))}


def _via(roads: list[str]) -> str:
    return ", ".join(roads[:4]) if roads else "local streets"


def build_claims(state: dict) -> list[dict]:
    claims: list[dict] = []
    ev = state.get("evidence", {})
    routes = state.get("routes") or {}
    status = state.get("status")
    lam = state.get("lam", DEFAULT_LAMBDA)

    def add(ctype, text, evidence=(), names=(), extra=()):
        claims.append({"id": f"C{len(claims) + 1}", "type": ctype, "text": text, "evidence": list(evidence),
                       "names": list(names), "extra_numbers": [float(x) for x in extra]})

    if status == "rejected":
        add("rejected", f"Request not processed: {state.get('reject_reason', 'invalid request')}.",
            extra=numbers_for(state.get("reject_reason", "")))
        add("disclaimer", DISCLAIMER)
        return claims

    s, r = routes.get("shortest"), routes.get("risk_adjusted")
    if s and r:
        if s.edges == r.edges:
            add("route_summary", f"The shortest and flood-aware routes coincide: {km(s.length_m)} km via {_via(s.roads)}.",
                ["R-short"], s.roads)
        else:
            pct = round(100 * (r.length_m / s.length_m - 1))
            add("route_summary",
                f"Shortest route: {km(s.length_m)} km via {_via(s.roads)}. Flood-aware alternative: "
                f"{km(r.length_m)} km (+{pct}% distance) via {_via(r.roads)}.",
                ["R-short", "R-risk"], s.roads + r.roads, [pct])

    inc_ok = state.get("incident_status") == "ok"
    if s and inc_ok:
        seen = []
        for hz in s.hazard_edges:
            for iid in hz["incidents"]:
                if iid not in seen and iid in ev:
                    seen.append(iid)
        for iid in seen[:4]:
            inc = ev[iid]
            road = next(h["road"] for h in s.hazard_edges if iid in h["incidents"])
            add("hazard_on_route",
                f"The shortest route passes {road}, where report {iid} ({inc['label'].upper()}, "
                f"{inc['source_type'].replace('_', ' ')}, {inc['verification']}, {inc['severity']} severity, "
                f"status {inc['status']}, {inc['age_hours']} h old) applies." if inc["label"] != "historical" else
                f"The shortest route passes {road}, a curated HISTORICAL hotspot ({iid}); this is a prior, not a current observation.",
                [iid, "R-short"], [road, iid])
        layer = state.get("hazards")
        if layer is not None:
            closed_inc = sorted({c["incident"] for eh in layer.edges.values() if eh.closed for c in eh.contributions})
            for iid in closed_inc[:3]:
                if iid in ev:
                    add("closure_notice",
                        f"Report {iid} ({ev[iid]['source_type'].replace('_', ' ')}) marks {ev[iid]['road_name']} "
                        f"impassable; that segment is removed from both routes.",
                        [iid], [ev[iid]["road_name"], iid])

    if s and r and inc_ok:
        if r.hazard_edges:
            k = len(r.hazard_edges)
            add("hazard_on_route",
                f"The flood-aware route still crosses {k} flagged segment(s); no shorter detour with lower "
                f"risk-adjusted cost was found at lambda = {lam:g}.", ["R-risk"], [], [k, lam])
        else:
            add("no_reports_on_route",
                "No current flood reports were matched to the flood-aware route. Absence of reports is not "
                "evidence that the road is dry.", ["R-risk"])
        if s.edges != r.edges and s.hazard_exposure > r.hazard_exposure:
            add("avoidance",
                f"Risk-weighted exposure falls from {round(s.hazard_exposure)} m on the shortest route to "
                f"{round(r.hazard_exposure)} m on the flood-aware route.", ["R-short", "R-risk"])

    if state.get("weather_status") == "ok":
        w = ev["W1"]
        txt = (f"Weather ({'SIMULATED fixture' if w['simulated'] else 'Open-Meteo model data'}): {w['rain_mm_3h']} mm "
               f"of rain in the last 3 h and {w['forecast_mm_next3h']} mm forecast for the next 3 h "
               f"(observation {w['age_hours']} h old). Rainfall is context only and does not show that any "
               f"particular road is flooded.")
        extra = [3]
        if w["stale"]:
            txt += f" This observation is older than {WEATHER_MAX_AGE_HOURS:g} h and is treated as stale."
            extra.append(WEATHER_MAX_AGE_HOURS)
        add("weather", txt, ["W1"], [], extra)
    else:
        n = state.get("attempts", {}).get("weather", 0)
        add("weather_unavailable",
            f"Weather data were unavailable after {n} attempt(s); historical hotspot priors were applied "
            f"with a conservative fixed weight instead.", [], [], [n])

    if state.get("incident_status") != "ok":
        n = state.get("attempts", {}).get("incidents", 0)
        add("incidents_unavailable",
            f"The flood-report feed was unavailable after {n} attempt(s), so report-based hazards could not "
            f"be assessed.", [], [], [n])
    else:
        stale = [i for i, e in ev.items() if e.get("kind") == "incident" and e["label"] != "historical"
                 and e["status"] != "clear" and e["age_hours"] >= STALE_HOURS]
        if stale:
            add("stale_notice",
                f"Report(s) {', '.join(stale)} are older than {STALE_HOURS:g} h and were down-weighted; "
                f"conditions may have changed.", stale, stale, [STALE_HOURS])
        for c in state.get("conflicts", []):
            unresolved = c in state.get("unresolved_conflicts", [])
            ids = [c["hazard_report"], c["clear_report"]]
            if unresolved:
                add("conflict_notice",
                    f"Reports {ids[0]} (flooded) and {ids[1]} (clear) conflict and no official confirmation was "
                    f"found; the hazard was kept and marked uncertain.", ids, ids)
            else:
                off = state.get("resolved_by_official", [])
                add("conflict_notice",
                    f"Conflict between {ids[0]} and {ids[1]} was resolved using official record(s) "
                    f"{', '.join(off)}.", ids + off, ids + off)
        if state.get("quarantined"):
            q = state["quarantined"]
            add("quarantine_notice",
                f"Free text in report(s) {', '.join(q)} was removed because it contained instruction-like "
                f"content; only structured fields were used.", q, q)
        if state.get("rejected_records"):
            rr = state["rejected_records"]
            add("rejected_notice", f"{len(rr)} malformed report(s) failed schema validation and were ignored.",
                [], [], [len(rr)])
        hist = sorted({iid for rt in (s, r) if rt for h in rt.hazard_edges for iid in h["incidents"]
                       if ev.get(iid, {}).get("label") == "historical"})
        if hist:
            add("historical_notice",
                f"Curated HISTORICAL hotspot priors ({', '.join(hist)}) influenced the risk weights; they are "
                f"not current observations.", hist, hist)
        if any(e.get("kind") == "incident" and e["label"] == "simulated" for e in ev.values()):
            add("simulated_notice", "Reports labelled SIMULATED are injected test data, not real events.")

    if status == "abstain":
        add("abstain",
            f"Evidence is insufficient to assess flood exposure ({state.get('abstain_reason')}). FloodGuard does "
            f"not recommend either route; both are shown as unverified alternatives.")
    add("disclaimer", DISCLAIMER)
    return claims


def render(claims: list[dict]) -> str:
    return " ".join(c["text"] for c in claims)


# ------------------------------------------------------------------ LLM path
def llm_rephrase(claims: list[dict], status: str) -> tuple[str | None, dict]:
    """Ask Claude to rewrite the claims as one short paragraph. Returns
    (text or None, usage dict). Never raises."""
    usage = {"input_tokens": 0, "output_tokens": 0, "usd": 0.0, "error": None}
    try:
        import anthropic

        client = anthropic.Anthropic()
        facts = "\n".join(f"[{c['id']}] {c['text']}" for c in claims)
        prompt = (
            "Rewrite the following verified facts about two driving routes in Karachi as one clear paragraph "
            "for a traveller (max 120 words). Use only these facts; do not add numbers, places or advice that "
            "are not present. Keep every uncertainty and every HISTORICAL/SIMULATED label. Never describe a "
            f"route as safe or guaranteed. Overall status: {status}.\n\nFacts:\n{facts}"
        )
        msg = client.beta.messages.create(
            model=LLM_MODEL,
            max_tokens=1024,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
        )
        usage["input_tokens"] = msg.usage.input_tokens
        usage["output_tokens"] = msg.usage.output_tokens
        usage["usd"] = (msg.usage.input_tokens * LLM_PRICE_PER_MTOK["input"]
                        + msg.usage.output_tokens * LLM_PRICE_PER_MTOK["output"]) / 1e6
        if msg.stop_reason == "refusal":
            usage["error"] = "refusal"
            return None, usage
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
        return text or None, usage
    except Exception as exc:  # no credentials, network, API error -> template fallback
        usage["error"] = f"{type(exc).__name__}: {exc}"[:200]
        return None, usage


def validate_llm_text(text: str, claims: list[dict], evidence: dict) -> tuple[bool, str]:
    low = text.lower()
    for w in FORBIDDEN_WORDS:
        if w in low:
            return False, f"forbidden wording '{w}'"
    allowed = set()
    names = []
    for c in claims:
        allowed.update(c.get("extra_numbers", []))
        names += c.get("names", [])
        for e in c.get("evidence", []):
            allowed.update(evidence.get(e, {}).get("_numbers", []))
        allowed.update(_numbers(_ID.sub(" ", c["text"])))
    t = text
    for n in sorted(set(names), key=len, reverse=True):
        t = t.replace(n, " ")
    t = _ID.sub(" ", re.sub(r"\[C\d+\]", " ", t))
    for n in _numbers(t):
        if n not in allowed:
            return False, f"unsupported number {n}"
    for lbl in ("HISTORICAL", "SIMULATED"):
        if any(lbl in c["text"] for c in claims) and lbl.lower() not in low:
            return False, f"dropped {lbl} label"
    return True, "ok"


def explanation_agent(state: dict, tb, use_llm: bool = False) -> dict:
    attempts = dict(state.get("attempts", {}))
    attempts["explain"] = attempts.get("explain", 0) + 1
    claims = build_claims(state)
    outcomes = tb.outcomes()
    g = grounding_score(claims, state.get("evidence", {}), outcomes)
    text, llm_info = render(claims), None
    if use_llm and attempts["explain"] == 1:
        llm_text, usage = tb.call("explanation_agent", "llm.explain", llm_rephrase, claims, state.get("status"))
        ok, why = (False, usage.get("error") or "no text") if llm_text is None else validate_llm_text(
            llm_text, claims, state.get("evidence", {}))
        llm_info = {**usage, "accepted": ok, "reason": why}
        if ok:
            text = llm_text + " " + DISCLAIMER
    trace = state.get("trace", []) + [{"agent": "explanation_agent",
                                       "msg": f"{len(claims)} claims, grounding {g['grounded']}/{g['claims']}"
                                       + (f"; LLM {'accepted' if llm_info['accepted'] else 'rejected: ' + llm_info['reason']}"
                                          if llm_info else "")}]
    return {"attempts": attempts, "explanation": {"claims": claims, "text": text, "grounding": g, "llm": llm_info},
            "trace": trace}
