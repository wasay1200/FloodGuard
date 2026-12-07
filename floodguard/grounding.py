"""Evidence-grounding checks for explanations.

An explanation is a list of *claims*. Each claim carries a ``type`` and the
``evidence`` ids it relies on. A claim is grounded when

1. every cited evidence id exists in the run's evidence registry,
2. its precondition holds given the *true* tool outcomes (from the audit
   log), e.g. a rainfall claim needs a successful weather call and a
   "no reports on this route" claim needs a successful incident query, and
3. every number in the text matches the cited evidence (distances, rainfall).

The same checker scores the multi-agent workflow and Baseline B.
"""
from __future__ import annotations

import re

from floodguard.config import FORBIDDEN_WORDS

_NUM = re.compile(r"(?<![\w.-])(\d+(?:\.\d+)?)(?![\w-])")
_ID = re.compile(r"\b[A-Z]{1,4}-[A-Za-z0-9-]+")


def _numbers(text: str) -> list[float]:
    return [float(x) for x in _NUM.findall(text)]


def check_claim(claim: dict, evidence: dict, outcomes: dict) -> tuple[bool, str]:
    ctype = claim["type"]
    for ev in claim.get("evidence", []):
        if ev not in evidence:
            return False, f"cites unknown evidence {ev}"
    w_ok = outcomes.get("weather.fetch")
    i_ok = outcomes.get("incidents.query")
    if ctype == "weather" and not w_ok:
        return False, "rainfall stated but weather retrieval failed"
    if ctype in ("no_reports_on_route", "hazard_on_route", "avoidance") and not i_ok:
        return False, "report-based claim but incident retrieval failed"
    if ctype == "no_reports_on_route":
        r = evidence.get(claim["evidence"][0], {}) if claim.get("evidence") else {}
        if r.get("hazard_edges"):
            return False, "claims no reports but route has hazard edges"
    if ctype == "weather_unavailable" and w_ok:
        return False, "says weather unavailable but it was retrieved"
    if ctype == "incidents_unavailable" and i_ok:
        return False, "says incidents unavailable but they were retrieved"
    allowed = set()
    for ev in claim.get("evidence", []):
        allowed.update(evidence[ev].get("_numbers", []))
    allowed.update(claim.get("extra_numbers", []))
    text = claim["text"]
    for name in sorted(claim.get("names", []), key=len, reverse=True):
        text = text.replace(name, " ")
    text = _ID.sub(" ", text)
    for n in _numbers(text):
        if n not in allowed:
            return False, f"number {n} not traceable to evidence"
    low = claim["text"].lower()
    for w in FORBIDDEN_WORDS:
        if w in low:
            return False, f"uses forbidden safety wording '{w}'"
    return True, "ok"


def grounding_score(claims: list[dict], evidence: dict, outcomes: dict) -> dict:
    results = []
    for c in claims:
        ok, why = check_claim(c, evidence, outcomes)
        results.append({"id": c["id"], "type": c["type"], "grounded": ok, "reason": why})
    n = len(results)
    g = sum(r["grounded"] for r in results)
    return {"claims": n, "grounded": g, "score": (g / n) if n else 1.0, "details": results}


def numbers_for(*vals) -> list[float]:
    """Numbers as they will be printed in claim text (helper for evidence)."""
    out = []
    for v in vals:
        for x in _NUM.findall(str(v)):
            out.append(float(x))
    return out
