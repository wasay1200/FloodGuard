"""FloodGuard AI - Streamlit map interface (Objective 5).

    streamlit run app.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from floodguard.agents.supervisor import run_agentic
from floodguard.config import DEFAULT_LAMBDA, DISCLAIMER, LANDMARKS_PATH, PILOT_BBOX, SCENARIOS_PATH
from floodguard.toolbox import toolbox_for_scenario
from floodguard.tools.weather import OpenMeteoAdapter

st.set_page_config(page_title="FloodGuard AI", layout="wide")

DATA = json.loads(SCENARIOS_PATH.read_text())
LANDMARKS = json.loads(LANDMARKS_PATH.read_text())["landmarks"]
LM = {f"{l['id']} - {l['name']}": l for l in LANDMARKS}
NOW = datetime.fromisoformat(DATA["now"])
STATUS_STYLE = {"ok": ("Assessment complete", "success"), "uncertain": ("Assessment complete with uncertainty", "warning"),
                "abstain": ("Insufficient evidence - no recommendation", "error"), "rejected": ("Request rejected", "error")}

st.title("FloodGuard AI")
st.caption("Multi-agent, flood-aware route comparison for a Karachi East pilot network")
st.warning(DISCLAIMER)

with st.sidebar:
    st.header("Query")
    mode = st.radio("Evidence source", ["Scenario replay (simulated)", "Custom trip"], index=0)
    if mode.startswith("Scenario"):
        opts = {f"{s['id']} - {s['category']}": s for s in DATA["scenarios"]}
        sc = opts[st.selectbox("Scenario", list(opts))]
        st.caption(sc["note"])
        request, now = sc["request"], NOW
        weather_adapter = None
    else:
        o = st.selectbox("Origin", list(LM), index=1)
        d = st.selectbox("Destination", list(LM), index=12)
        live = st.checkbox("Use live Open-Meteo rainfall", value=False)
        request = {"origin": {"lat": LM[o]["lat"], "lon": LM[o]["lon"], "label": LM[o]["name"]},
                   "destination": {"lat": LM[d]["lat"], "lon": LM[d]["lon"], "label": LM[d]["name"]}}
        sc = {"weather": {"fixture": {"rain_mm_3h": st.slider("Simulated rain, last 3 h (mm)", 0.0, 40.0, 8.0)},
                          "failure_mode": "ok"},
              "incident_feed": {"records": [], "failure_mode": "ok", "include_historical": True}}
        now = datetime.now(timezone.utc) if live else NOW
        weather_adapter = OpenMeteoAdapter() if live else None
    lam = st.slider("Risk sensitivity lambda", 0.0, 20.0, DEFAULT_LAMBDA, 0.5)
    use_llm = st.checkbox("Phrase explanation with Claude (needs API key)", value=False)
    go = st.button("Plan routes", type="primary")

if go or "result" not in st.session_state:
    tb = toolbox_for_scenario(sc, now, sleep=False, weather_adapter=weather_adapter)
    st.session_state.result = run_agentic(request, tb, lam=lam, use_llm=use_llm)
    st.session_state.request = request
res, request = st.session_state.result, st.session_state.request

label, kind = STATUS_STYLE.get(res["status"], (res["status"], "info"))
getattr(st, kind)(f"Status: **{label}**" + (f" - {', '.join(res['uncertainty_reasons'])}" if res.get("uncertainty_reasons") else ""))

col_map, col_info = st.columns([3, 2])
with col_map:
    w, s, e, n = PILOT_BBOX
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=13, tiles="OpenStreetMap")
    folium.Rectangle([(s, w), (n, e)], color="#888", fill=False, dash_array="6", tooltip="Pilot area").add_to(m)
    routes = res.get("routes") or {}
    tb_net = toolbox_for_scenario({"weather": {}, "incident_feed": {}}, NOW, sleep=False).net
    if res.get("hazards") is not None:
        for eid, eh in res["hazards"].edges.items():
            col = "#000000" if eh.closed else ("#b30000" if eh.H > 0.5 else "#e34a33" if eh.H > 0.2 else "#fdbb84")
            folium.PolyLine(tb_net.edge_latlon(eid), color=col, weight=7, opacity=0.8,
                            tooltip=f"{tb_net.edge_name(eid)} H={eh.H:.2f} {'CLOSED ' if eh.closed else ''}{sorted(eh.flags)}").add_to(m)
    styles = {"shortest": ("#555555", "Shortest (distance only)", "8"), "risk_adjusted": ("#1f6fd1", "Flood-aware alternative", None)}
    for k, (color, name, dash) in styles.items():
        r = routes.get(k)
        if r:
            pts = [(tb_net.G.nodes[x]["y"], tb_net.G.nodes[x]["x"]) for x in r.nodes]
            folium.PolyLine(pts, color=color, weight=4 if k == "shortest" else 5, dash_array=dash,
                            tooltip=f"{name}: {r.length_m / 1000:.2f} km").add_to(m)
    for iid, ev in res.get("evidence", {}).items():
        if ev.get("kind") == "incident":
            tag = ev["label"].upper()
            icon = "info-sign" if ev["label"] == "historical" else ("ok" if ev["status"] == "clear" else "warning-sign")
            folium.Marker([ev["lat"], ev["lon"]], icon=folium.Icon(color="gray" if tag == "HISTORICAL" else "orange", icon=icon),
                          tooltip=f"[{tag}] {iid}: {ev['status']} ({ev['source_type']}, {ev['age_hours']} h old)").add_to(m)
    if routes:
        allpts = [(tb_net.G.nodes[x]["y"], tb_net.G.nodes[x]["x"]) for r in routes.values() for x in r.nodes]
        m.fit_bounds([(min(p[0] for p in allpts), min(p[1] for p in allpts)),
                      (max(p[0] for p in allpts), max(p[1] for p in allpts))], padding=(20, 20))
    for key, color in (("origin", "green"), ("destination", "red")):
        p = request[key]
        folium.Marker([p["lat"], p["lon"]], icon=folium.Icon(color=color), tooltip=p.get("label", key)).add_to(m)
    st_folium(m, height=560, use_container_width=True)
    st.caption("Grey dashed: shortest route. Blue: flood-aware alternative. Red/orange segments: flagged edges "
               "(darker = higher hazard H), black = closed. Map data (c) OpenStreetMap contributors.")

with col_info:
    st.subheader("Route comparison")
    if routes:
        df = pd.DataFrame([{"route": k, "length_km": round(r.length_m / 1000, 2), "risk-weighted exposure (m)": r.hazard_exposure,
                            "flagged segments": len(r.hazard_edges), "main roads": ", ".join(r.roads[:3])}
                           for k, r in routes.items()])
        st.dataframe(df, hide_index=True, use_container_width=True)
    st.subheader("Explanation")
    st.write(res["explanation"]["text"] if res.get("explanation") else "-")
    g = (res.get("explanation") or {}).get("grounding")
    if g:
        st.caption(f"Grounding check: {g['grounded']}/{g['claims']} claims traceable to evidence")
    st.subheader("Evidence")
    ev_rows = [{"id": k, "kind": v["kind"], "label": v.get("label", "simulated" if v.get("simulated") else ""),
                "source": v.get("source_type", v.get("source", "")), "status": v.get("status", ""),
                "age_h": v.get("age_hours", "")} for k, v in res.get("evidence", {}).items() if v["kind"] != "route"]
    if ev_rows:
        st.dataframe(pd.DataFrame(ev_rows), hide_index=True, use_container_width=True)

with st.expander("Agent trace and tool log (audit)"):
    st.dataframe(pd.DataFrame(res.get("trace", [])), hide_index=True, use_container_width=True)
    st.dataframe(pd.DataFrame(res.get("tool_log", [])), hide_index=True, use_container_width=True)
    audit = {"request": request, "status": res["status"], "trace": res.get("trace"), "tool_log": res.get("tool_log"),
             "explanation": (res.get("explanation") or {}).get("text")}
    st.download_button("Download audit log (JSON)", json.dumps(audit, indent=2, default=str), "floodguard_audit.json")
