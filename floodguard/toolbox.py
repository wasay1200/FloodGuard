"""Toolbox: the allow-listed tool surface shared by every pipeline.

All pipelines (Baseline B and the multi-agent workflow) call exactly the same
adapters through this class, so differences in results come from
orchestration, not from different data. Every call is written to an audit log.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime

from floodguard.tools.graph_tools import RoadNetwork, load_network
from floodguard.tools.incidents import MockIncidentService, OfficialStatusService
from floodguard.tools.weather import MockWeatherAdapter


@dataclass
class Toolbox:
    net: RoadNetwork
    weather: object  # OpenMeteoAdapter | MockWeatherAdapter
    incidents: object  # MockIncidentService
    official: OfficialStatusService
    now: datetime
    log: list[dict] = field(default_factory=list)
    _t0: float = field(default_factory=time.perf_counter)

    ALLOWED = {"weather.fetch", "incidents.query", "official.lookup", "routing.solve", "llm.explain"}

    def call(self, agent: str, tool: str, fn, *args, **kwargs):
        if tool not in self.ALLOWED:
            raise PermissionError(f"tool {tool!r} is not allow-listed")
        t = time.perf_counter()
        entry = {"t_ms": round((t - self._t0) * 1000, 1), "agent": agent, "tool": tool}
        try:
            out = fn(*args, **kwargs)
            entry.update(ok=True, latency_ms=round((time.perf_counter() - t) * 1000, 1))
            return out
        except Exception as exc:  # recorded, then re-raised to the caller
            entry.update(ok=False, error=type(exc).__name__, message=str(exc),
                         transient=bool(getattr(exc, "transient", False)),
                         latency_ms=round((time.perf_counter() - t) * 1000, 1))
            raise
        finally:
            self.log.append(entry)

    def outcomes(self) -> dict:
        """Final success/failure of each evidence tool (truth for grounding checks)."""
        res = {}
        for tool in ("weather.fetch", "incidents.query", "official.lookup"):
            calls = [e for e in self.log if e["tool"] == tool]
            res[tool] = None if not calls else any(c["ok"] for c in calls)
        return res


def toolbox_for_scenario(sc: dict, now: datetime, sleep: bool = True, weather_adapter=None) -> Toolbox:
    net = load_network()
    w = sc.get("weather", {})
    weather = weather_adapter or MockWeatherAdapter(w.get("fixture"), w.get("failure_mode", "ok"), sleep=sleep)
    inc = sc.get("incident_feed", {})
    incidents = MockIncidentService(inc.get("records", []), inc.get("failure_mode", "ok"),
                                    include_historical=inc.get("include_historical", True), sleep=sleep)
    official = OfficialStatusService(sc.get("official_fixture", {}), sleep=sleep)
    return Toolbox(net=net, weather=weather, incidents=incidents, official=official, now=now)
