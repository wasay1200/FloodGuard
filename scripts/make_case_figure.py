"""Case-study map figure for the report (matplotlib, offline)."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from floodguard.agents.supervisor import run_agentic  # noqa: E402
from floodguard.config import SCENARIOS_PATH  # noqa: E402
from floodguard.toolbox import toolbox_for_scenario  # noqa: E402


def main(sid="SC15", out=ROOT / "report" / "figures" / "case_map.pdf"):
    data = json.loads(SCENARIOS_PATH.read_text())
    now = datetime.fromisoformat(data["now"])
    sc = next(s for s in data["scenarios"] if s["id"] == sid)
    tb = toolbox_for_scenario(sc, now, sleep=False)
    res = run_agentic(sc["request"], tb)
    net, routes, layer = tb.net, res["routes"], res["hazards"]
    pts = [(net.G.nodes[n]["x"], net.G.nodes[n]["y"]) for r in routes.values() for n in r.nodes]
    x0, x1 = min(p[0] for p in pts) - 0.004, max(p[0] for p in pts) + 0.004
    y0, y1 = min(p[1] for p in pts) - 0.004, max(p[1] for p in pts) + 0.004
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    for eid, geom in zip(net.edge_ids, net.edge_geoms):
        ll = net.edge_latlon(eid)
        xs, ys = [p[1] for p in ll], [p[0] for p in ll]
        if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
            continue
        ax.plot(xs, ys, color="#d8d8d8", lw=0.4, zorder=1)
    for eid, eh in layer.edges.items():
        ll = net.edge_latlon(eid)
        col = "black" if eh.closed else ("#b30000" if eh.H > 0.5 else "#fc8d59" if eh.H > 0.2 else "#fdd49e")
        ax.plot([p[1] for p in ll], [p[0] for p in ll], color=col, lw=3.2, zorder=2, solid_capstyle="round")
    for k, (c, ls, lab) in {"shortest": ("#444444", "--", "Shortest"), "risk_adjusted": ("#1f6fd1", "-", "Flood-aware")}.items():
        r = routes[k]
        ax.plot([net.G.nodes[n]["x"] for n in r.nodes], [net.G.nodes[n]["y"] for n in r.nodes], ls, color=c,
                lw=1.5, zorder=3, label=f"{lab} ({r.length_m / 1000:.2f} km)")
    for iid, ev in res["evidence"].items():
        if ev.get("kind") == "incident" and x0 < ev["lon"] < x1 and y0 < ev["lat"] < y1:
            m = "^" if ev["label"] == "simulated" else "s"
            ax.scatter(ev["lon"], ev["lat"], marker=m, s=22, c="#d9822b" if m == "^" else "#888888",
                       edgecolors="k", linewidths=0.4, zorder=4)
            ax.annotate(iid, (ev["lon"], ev["lat"]), xytext=(3, 3), textcoords="offset points", fontsize=5.5)
    o, d = sc["request"]["origin"], sc["request"]["destination"]
    ax.scatter([o["lon"]], [o["lat"]], c="green", s=30, zorder=5, marker="o")
    ax.scatter([d["lon"]], [d["lat"]], c="red", s=30, zorder=5, marker="o")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(1 / 0.907)  # cos(24.9 deg)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="lower right", fontsize=6, frameon=True)
    fig.tight_layout()
    fig.savefig(out)
    print("saved", out, {k: (r.length_m, r.hazard_exposure) for k, r in routes.items()})


if __name__ == "__main__":
    main(*sys.argv[1:2])
