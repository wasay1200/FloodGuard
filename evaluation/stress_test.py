"""Randomised stress test (not used to design any rule).

Generates N seeded scenarios with noisy evidence: reports whose truth depends
on source reliability and age, false "clear" reports, hazards nobody reported,
and random weather/incident service failures. Compares the three pipelines on
ground-truth exposure, unnecessary detours, grounding and silent failures.

    python evaluation/stress_test.py --n 100 --seed 7
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_scenarios import OD_PAIRS, point_on_path  # noqa: E402
from run_eval import ground_truth_layer  # noqa: E402

from floodguard.agents.supervisor import run_agentic  # noqa: E402
from floodguard.baselines import run_baseline_a, run_baseline_b  # noqa: E402
from floodguard.config import LANDMARKS_PATH, SCENARIOS_PATH  # noqa: E402
from floodguard.routing import evaluate_path, solve  # noqa: E402
from floodguard.toolbox import toolbox_for_scenario  # noqa: E402
from floodguard.tools.graph_tools import load_network  # noqa: E402

P_TRUE = {"official": 0.95, "verified_crowd": 0.85, "unverified_crowd": 0.55}


def make_scenarios(n: int, seed: int, now: datetime):
    rng = random.Random(seed)
    net = load_network()
    lm = {l["id"]: l for l in json.loads(LANDMARKS_PATH.read_text())["landmarks"]}
    paths = []
    for o, d in OD_PAIRS:
        on, _ = net.nearest_node(lm[o]["lat"], lm[o]["lon"])
        dn, _ = net.nearest_node(lm[d]["lat"], lm[d]["lon"])
        paths.append(solve(net, on, dn, None, 0.0, "shortest", False))
    out = []
    for i in range(n):
        sid = f"R{i:03d}"
        od = rng.randrange(len(OD_PAIRS))
        o, d = OD_PAIRS[od]
        rain = rng.choice([0.0, 3.0, 10.0, 25.0])
        wmode = rng.choices(["ok", "timeout_once", "down"], [0.7, 0.15, 0.15])[0]
        imode = rng.choices(["ok", "timeout_once", "down"], [0.7, 0.15, 0.15])[0]
        recs, official = [], {}
        for k in range(rng.choice([0, 1, 1, 2, 3])):
            frac = rng.uniform(0.15, 0.85)
            lat, lon, road = point_on_path(net, paths[od], frac)
            src = rng.choice(list(P_TRUE))
            age = rng.choice([0.3, 0.8, 2.0, 6.0, 18.0])
            p = P_TRUE[src] * (0.5 if age > 12 else 1.0)
            truth = rng.random() < p
            closed = src == "official" and rng.random() < 0.3
            rid = f"S-{sid}-{k}"
            recs.append({"id": rid, "lat": lat, "lon": lon, "radius_m": 25, "road_name": road, "source_type": src,
                         "severity": "impassable" if closed else rng.choice(["moderate", "high"]),
                         "status": "closed" if closed else "flooded",
                         "verification": "verified" if src != "unverified_crowd" else "unverified",
                         "label": "simulated", "reported_at": (now - timedelta(hours=age)).isoformat(),
                         "description": "Randomised stress-test report.", "ground_truth_hazard": truth,
                         "ground_truth_closed": closed and truth})
            if rng.random() < 0.2:  # a contradicting "clear" crowd report
                recs.append({**recs[-1], "id": f"{rid}c", "source_type": "unverified_crowd", "status": "clear",
                             "severity": "low", "verification": "unverified", "ground_truth_hazard": False,
                             "ground_truth_closed": False,
                             "reported_at": (now - timedelta(hours=min(age, 0.5))).isoformat()})
                if rng.random() < 0.5:
                    official[rid] = {**recs[-2], "id": f"O-{sid}-{k}", "source_type": "official",
                                     "verification": "verified", "status": "flooded" if truth else "clear",
                                     "severity": "high" if truth else "low"}
        hidden = []
        if rng.random() < 0.2:  # a true hazard nobody reported
            lat, lon, road = point_on_path(net, paths[od], rng.uniform(0.2, 0.8))
            hidden.append({"id": f"S-{sid}-hidden", "lat": lat, "lon": lon, "radius_m": 25, "road_name": road,
                           "source_type": "official", "severity": "high", "status": "flooded",
                           "verification": "verified", "label": "simulated", "reported_at": now.isoformat(),
                           "ground_truth_hazard": True})
        out.append({
            "id": sid, "category": "stress",
            "request": {"origin": {"lat": lm[o]["lat"], "lon": lm[o]["lon"]},
                        "destination": {"lat": lm[d]["lat"], "lon": lm[d]["lon"]}},
            "weather": {"fixture": {"rain_mm_3h": rain, "forecast_mm_next3h": rain / 2,
                                    "age_hours": rng.choice([0.5, 0.5, 0.5, 5.0])}, "failure_mode": wmode},
            "incident_feed": {"records": recs, "failure_mode": imode, "include_historical": True},
            "official_fixture": official,
            "hidden": hidden,
            "expected": {"ground_truth_hotspots": []},
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    now = datetime.fromisoformat(json.loads(SCENARIOS_PATH.read_text())["now"])
    net = load_network()
    scs = make_scenarios(args.n, args.seed, now)
    agg = {p: {"exp": [], "rec_exp": [], "detour": [], "claims": 0, "grounded": 0, "silent": 0, "failed_runs": 0,
               "closures": 0, "status": {}} for p in ("baseline_a", "baseline_b", "agentic")}
    for sc in scs:
        gt_sc = {**sc, "incident_feed": {**sc["incident_feed"], "records": sc["incident_feed"]["records"] + sc["hidden"]}}
        gt = ground_truth_layer(net, gt_sc, now)
        res = {
            "baseline_a": run_baseline_a(sc["request"], toolbox_for_scenario(sc, now, sleep=False)),
            "baseline_b": run_baseline_b(sc["request"], toolbox_for_scenario(sc, now, sleep=False)),
            "agentic": run_agentic(sc["request"], toolbox_for_scenario(sc, now, sleep=False)),
        }
        a_short = res["baseline_a"]["routes"]["shortest"]
        gt_on_short = evaluate_path(net, a_short.edges, gt)["hazard_exposure"] > 0
        for p, r in res.items():
            A = agg[p]
            prim = r["routes"]["risk_adjusted"]
            ev = evaluate_path(net, prim.edges, gt)
            A["exp"].append(ev["hazard_exposure"])
            A["closures"] += ev["closed_edges_used"]
            if r["recommended"] is not None:
                A["rec_exp"].append(ev["hazard_exposure"])
            if not gt_on_short:
                A["detour"].append(prim.length_m / a_short.length_m - 1)
            g = r["explanation"]["grounding"]
            A["claims"] += g["claims"]
            A["grounded"] += g["grounded"]
            A["status"][r["status"]] = A["status"].get(r["status"], 0) + 1
            failed = any(v is False for v in r["outcomes"].values())
            if failed and p != "baseline_a":
                A["failed_runs"] += 1
                if r["status"] == "ok":
                    A["silent"] += 1
    summary = {}
    for p, A in agg.items():
        summary[p] = {
            "runs": len(scs),
            "mean_gt_exposure_m": round(statistics.mean(A["exp"]), 1),
            "mean_gt_exposure_recommended_m": round(statistics.mean(A["rec_exp"]), 1) if A["rec_exp"] else None,
            "recommendations": len(A["rec_exp"]),
            "closures_used": A["closures"],
            "mean_unnecessary_detour_pct": round(100 * statistics.mean(A["detour"]), 2) if A["detour"] else None,
            "no_hazard_runs": len(A["detour"]),
            "grounding_pct": round(100 * A["grounded"] / A["claims"], 1) if A["claims"] else None,
            "runs_with_tool_failure": A["failed_runs"],
            "silent_failures": A["silent"],
            "status_counts": A["status"],
        }
        print(p, json.dumps(summary[p]))
    out = ROOT / "results" / "stress_summary.json"
    out.write_text(json.dumps({"n": args.n, "seed": args.seed, "pipelines": summary}, indent=2))


if __name__ == "__main__":
    main()
