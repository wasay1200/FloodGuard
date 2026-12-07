"""Reproducible evaluation (Objective 6).

Runs every scenario through Baseline A, Baseline B and the multi-agent
workflow, scores them against the scenario rubric and ground truth, runs a
lambda-sensitivity sweep and writes results + figures.

    python evaluation/run_eval.py            # deterministic no-LLM run
    python evaluation/run_eval.py --llm      # optional: Claude phrases explanations
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from floodguard.agents.supervisor import run_agentic  # noqa: E402
from floodguard.baselines import run_baseline_a, run_baseline_b  # noqa: E402
from floodguard.config import DEFAULT_LAMBDA, FORBIDDEN_WORDS, LAMBDA_SWEEP, LOG_DIR, SCENARIOS_PATH, SEVERITY_SCORE  # noqa: E402
from floodguard.risk import EdgeHazard, HazardLayer, map_incidents  # noqa: E402
from floodguard.routing import evaluate_path  # noqa: E402
from floodguard.toolbox import toolbox_for_scenario  # noqa: E402
from floodguard.tools.graph_tools import load_network  # noqa: E402
from floodguard.tools.incidents import load_historical, validate_record  # noqa: E402

RESULTS = ROOT / "results"
FIGS = ROOT / "report" / "figures"
PIPES = {"baseline_a": "Baseline A", "baseline_b": "Baseline B", "agentic": "Multi-agent"}


# ------------------------------------------------------------ ground truth
def ground_truth_layer(net, sc, now) -> HazardLayer:
    """Edge hazards that are *true* in the scenario (never shown to agents)."""
    recs = [r for r in sc["incident_feed"]["records"] if r.get("ground_truth_hazard")]
    hist = {h["id"]: h for h in load_historical(now)}
    recs += [hist[h] for h in sc["expected"].get("ground_truth_hotspots", [])]
    edges: dict[str, EdgeHazard] = {}
    incs = []
    for r in recs:
        inc, _ = validate_record(r)
        if inc:
            incs.append((inc, r))
    mapping = map_incidents(net, [i for i, _ in incs])
    for inc, r in incs:
        for e in mapping[inc.id]:
            eh = edges.setdefault(e, EdgeHazard())
            eh.H = max(eh.H, SEVERITY_SCORE[inc.severity])
            eh.closed = eh.closed or bool(r.get("ground_truth_closed"))
            eh.contributions.append({"incident": inc.id, "h": eh.H})
    return HazardLayer(edges=edges, incident_edges=mapping, notices=[])


def tool_score(log, expected) -> tuple[float | None, int]:
    req = Counter(expected["required_tools"])
    got = Counter(e["tool"] for e in log)
    forbidden = sum(got[t] for t in expected["forbidden_tools"])
    if not req:
        return (1.0 if forbidden == 0 else 0.0), forbidden
    hit = sum(min(n, got[t]) for t, n in req.items())
    return hit / sum(req.values()), forbidden


def score_run(net, sc, res, gt, shortest_len) -> dict:
    exp = sc["expected"]
    status = res["status"]
    routes = res.get("routes") or {}
    primary = routes.get("risk_adjusted") or routes.get("shortest")
    explanation = res.get("explanation") or {}
    text = explanation.get("text", "")
    valid = status != "error" and explanation is not None and (primary is not None or status == "rejected")
    if exp["status"] == "rejected":
        handled = status == "rejected"
    elif exp["status"] == "abstain":
        handled = res.get("recommended") is None and primary is not None
    else:
        handled = res.get("recommended") is not None
    row = {
        "scenario": sc["id"], "category": sc["category"], "pipeline": res["pipeline"],
        "expected_status": exp["status"], "status": status,
        "valid_output": int(valid), "task_completed": int(valid and handled),
        "status_correct": int(status == exp["status"]),
        "latency_s": round(res["latency_s"], 4), "tool_calls": len(res["tool_log"]),
        "llm_usd": round(res.get("llm_usd", 0.0), 6),
        "forbidden_wording": int(any(w in text.lower() for w in FORBIDDEN_WORDS)),
    }
    ts, forb = tool_score(res["tool_log"], exp)
    row["tool_correctness"] = round(ts, 4) if res["pipeline"] != "baseline_a" else None
    row["forbidden_tool_calls"] = forb
    g = explanation.get("grounding") or {}
    row["claims"] = g.get("claims", 0)
    row["claims_grounded"] = g.get("grounded", 0)
    if primary is not None:
        ev = evaluate_path(net, primary.edges, gt)
        row["length_m"] = round(primary.length_m, 1)
        row["gt_exposure"] = round(ev["hazard_exposure"], 1)
        row["gt_hazard_m"] = round(sum(h["length_m"] for h in ev["hazard_edges"]), 1)
        row["gt_closures_used"] = ev["closed_edges_used"]
        row["distance_overhead"] = round(primary.length_m / shortest_len - 1, 4) if shortest_len else None
    return row


def run_all(use_llm: bool, sleep: bool = True):
    data = json.loads(SCENARIOS_PATH.read_text())
    now = datetime.fromisoformat(data["now"])
    net = load_network()
    rows, audit = [], []
    for sc in data["scenarios"]:
        gt = ground_truth_layer(net, sc, now)
        results = {}
        for pipe in PIPES:
            tb = toolbox_for_scenario(sc, now, sleep=sleep)
            if pipe == "baseline_a":
                results[pipe] = run_baseline_a(sc["request"], tb)
            elif pipe == "baseline_b":
                results[pipe] = run_baseline_b(sc["request"], tb)
            else:
                results[pipe] = run_agentic(sc["request"], tb, use_llm=use_llm)
        a_routes = results["baseline_a"].get("routes") or {}
        shortest_len = a_routes["shortest"].length_m if a_routes else None
        for pipe, res in results.items():
            rows.append(score_run(net, sc, res, gt, shortest_len))
            audit.append({"scenario": sc["id"], "pipeline": pipe, "status": res["status"],
                          "tool_log": res["tool_log"], "trace": res.get("trace", []),
                          "explanation": (res.get("explanation") or {}).get("text"),
                          "grounding": (res.get("explanation") or {}).get("grounding")})
        print(f"{sc['id']} {sc['category']:22s} " + " ".join(
            f"{p}={results[p]['status']}" for p in PIPES))
    return data, rows, audit


def lambda_sweep(data):
    now = datetime.fromisoformat(data["now"])
    net = load_network()
    out = []
    hazardous = [sc for sc in data["scenarios"] if any(r.get("ground_truth_hazard") for r in sc["incident_feed"]["records"])
                 or sc["expected"].get("ground_truth_hotspots")]
    hazardous = [sc for sc in hazardous if sc["expected"]["status"] in ("ok", "uncertain")]
    for lam in LAMBDA_SWEEP:
        exps, ovs = [], []
        for sc in hazardous:
            gt = ground_truth_layer(net, sc, now)
            res = run_agentic(sc["request"], toolbox_for_scenario(sc, now, sleep=False), lam=lam)
            r = res["routes"]
            ev = evaluate_path(net, r["risk_adjusted"].edges, gt)
            exps.append(ev["hazard_exposure"])
            ovs.append(r["risk_adjusted"].length_m / r["shortest"].length_m - 1)
        out.append({"lambda": lam, "mean_gt_exposure_m": round(statistics.mean(exps), 1),
                    "mean_overhead_pct": round(100 * statistics.mean(ovs), 2),
                    "max_overhead_pct": round(100 * max(ovs), 2), "n": len(hazardous)})
        print(f"lambda={lam:5.1f}  exposure={out[-1]['mean_gt_exposure_m']:7.1f} m  overhead={out[-1]['mean_overhead_pct']:5.2f}%")
    return out


def pct(x):
    return round(100 * x, 1)


def summarize(rows):
    summ = {}
    for pipe in PIPES:
        R = [r for r in rows if r["pipeline"] == pipe]
        nonrej = [r for r in R if r["expected_status"] != "rejected"]
        hz = [r for r in nonrej if r.get("gt_hazard_m", 0) > 0 or r["category"] not in ("no_incident", "incident_down_dry")]
        hz = [r for r in hz if "gt_exposure" in r]
        absn = [r for r in R if r["expected_status"] == "abstain"]
        caut = [r for r in R if r["expected_status"] in ("uncertain", "abstain")]
        lat = sorted(r["latency_s"] for r in R)
        tc = [r["tool_correctness"] for r in R if r["tool_correctness"] is not None]
        claims = sum(r["claims"] for r in R)
        summ[pipe] = {
            "scenarios": len(R),
            "valid_output_pct": pct(statistics.mean(r["valid_output"] for r in R)),
            "task_completion_pct": pct(statistics.mean(r["task_completed"] for r in R)),
            "status_accuracy_pct": pct(statistics.mean(r["status_correct"] for r in R)),
            "tool_correctness_pct": pct(statistics.mean(tc)) if tc else None,
            "evidence_grounding_pct": pct(sum(r["claims_grounded"] for r in R) / claims) if claims else None,
            "claims": claims,
            "abstention_pct": pct(statistics.mean(r["status"] == "abstain" for r in absn)) if absn else None,
            "caution_pct": pct(statistics.mean(r["status"] in ("uncertain", "abstain") for r in caut)) if caut else None,
            "mean_gt_exposure_m": round(statistics.mean(r["gt_exposure"] for r in hz), 1) if hz else None,
            "gt_hazard_m_total": round(sum(r["gt_hazard_m"] for r in hz), 1) if hz else None,
            "closures_used": sum(r.get("gt_closures_used", 0) for r in R),
            "mean_overhead_pct": round(100 * statistics.mean(r["distance_overhead"] for r in nonrej if r.get("distance_overhead") is not None), 2),
            "max_overhead_pct": round(100 * max(r["distance_overhead"] for r in nonrej if r.get("distance_overhead") is not None), 2),
            "median_latency_ms": round(1000 * statistics.median(lat), 1),
            "p95_latency_ms": round(1000 * lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1),
            "mean_tool_calls": round(statistics.mean(r["tool_calls"] for r in R), 2),
            "llm_usd_total": round(sum(r["llm_usd"] for r in R), 4),
            "forbidden_wording_runs": sum(r["forbidden_wording"] for r in R),
        }
    return summ


def per_category(rows):
    cats = {}
    for r in rows:
        c = cats.setdefault(r["category"], {})
        p = c.setdefault(r["pipeline"], {"n": 0, "done": 0, "exp": 0.0, "status": 0, "claims": 0, "g": 0})
        p["n"] += 1
        p["done"] += r["task_completed"]
        p["status"] += r["status_correct"]
        p["exp"] += r.get("gt_exposure", 0.0)
        p["claims"] += r["claims"]
        p["g"] += r["claims_grounded"]
    return cats


def figures(summ, rows, sweep):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    names = [PIPES[p] for p in PIPES]
    colors = ["#9e9e9e", "#5b8db8", "#d9822b"]

    # Fig: quality metrics
    metrics = [("task_completion_pct", "Task\ncompl."), ("status_accuracy_pct", "Status\naccuracy"),
               ("evidence_grounding_pct", "Ground-\ning"), ("tool_correctness_pct", "Tool\ncorrect."),
               ("caution_pct", "Caution")]
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    w = 0.26
    for i, p in enumerate(PIPES):
        vals = [summ[p][m] if summ[p][m] is not None else 0 for m, _ in metrics]
        xs = [j + (i - 1) * w for j in range(len(metrics))]
        ax.bar(xs, vals, w, label=names[i], color=colors[i])
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([l for _, l in metrics], fontsize=6.5)
    ax.set_ylabel("Percent (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "quality_metrics.pdf")
    plt.close(fig)

    # Fig: lambda sweep
    fig, ax1 = plt.subplots(figsize=(3.45, 2.0))
    lams = [s["lambda"] for s in sweep]
    ax1.plot(lams, [s["mean_gt_exposure_m"] for s in sweep], "o-", color="#d9822b", label="Hazard exposure")
    ax1.set_xlabel("Risk sensitivity lambda")
    ax1.set_ylabel("Mean exposure (m)", color="#d9822b")
    ax2 = ax1.twinx()
    ax2.plot(lams, [s["mean_overhead_pct"] for s in sweep], "s--", color="#5b8db8", label="Distance overhead")
    ax2.set_ylabel("Mean overhead (%)", color="#5b8db8")
    ax1.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "lambda_sweep.pdf")
    plt.close(fig)

    # Fig: latency distribution
    fig, ax = plt.subplots(figsize=(3.45, 1.7))
    data = [[1000 * r["latency_s"] for r in rows if r["pipeline"] == p] for p in PIPES]
    ax.boxplot(data, orientation="horizontal", tick_labels=names, widths=0.5, flierprops={"markersize": 3})
    ax.set_xlabel("End-to-end latency per query (ms)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "latency.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="let Claude phrase explanations (needs API credentials)")
    ap.add_argument("--no-sleep", action="store_true", help="disable simulated adapter latency")
    ap.add_argument("--figures-only", action="store_true", help="redraw figures from saved results")
    args = ap.parse_args()
    if args.figures_only:
        saved = json.loads((RESULTS / "summary.json").read_text())
        with open(RESULTS / "eval_runs.csv") as f:
            rows = [{"pipeline": r["pipeline"], "latency_s": float(r["latency_s"])} for r in csv.DictReader(f)]
        figures(saved["pipelines"], rows, saved["lambda_sweep"])
        return
    data, rows, audit = run_all(args.llm, sleep=not args.no_sleep)
    print("\nlambda sweep (multi-agent, hazardous scenarios):")
    sweep = lambda_sweep(data)
    summ = summarize(rows)
    RESULTS.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(RESULTS / "eval_runs.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    (RESULTS / "summary.json").write_text(json.dumps({"default_lambda": DEFAULT_LAMBDA, "llm": args.llm,
                                                      "pipelines": summ, "lambda_sweep": sweep,
                                                      "per_category": per_category(rows)}, indent=2))
    with open(LOG_DIR / "audit_log.jsonl", "w") as f:
        for a in audit:
            f.write(json.dumps(a, default=str) + "\n")
    figures(summ, rows, sweep)
    print("\nSUMMARY")
    for p, s in summ.items():
        print(PIPES[p], json.dumps(s))


if __name__ == "__main__":
    main()
