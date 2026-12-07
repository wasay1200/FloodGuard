# FloodGuard AI

**A multi-agent framework for flood-aware route planning in Karachi.**
Abdul Wasay (23L-0658), Department of Computer Science, FAST-NUCES (Agentic AI course project).

FloodGuard AI compares a normal shortest route with a flood-aware alternative on a cached
OpenStreetMap road network for a Karachi East pilot area (PECHS, Shahrah-e-Faisal,
Gulshan-e-Iqbal). A LangGraph supervisor coordinates weather, incident-verification, risk and
explanation agents. The routes come from deterministic Dijkstra search, not from an LLM. Every
claim in the explanation is checked against logged evidence.

> Decision support only. Routes are unverified and are not emergency advice. All incident
> data in this repository are **simulated** or **curated historical priors**, and are labelled that way.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                 # 14 tests
python evaluation/run_eval.py       # 42 scenarios x 3 pipelines + lambda sweep -> results/, report/figures/
python evaluation/stress_test.py    # 100 randomised scenarios -> results/stress_summary.json
streamlit run app.py                # interactive map
```

Everything runs offline from `data/`. You only need internet to rebuild the graph
(`scripts/build_graph.py`) or to use live Open-Meteo rainfall in the app.

## Layout

| Path | Purpose |
|---|---|
| `floodguard/config.py` | Every documented rule parameter (lambda, freshness, reliability, rain gates) |
| `floodguard/tools/graph_tools.py` | Cached OSM graph, snapping, report-to-edge mapping (UTM 42N) |
| `floodguard/tools/weather.py` | Open-Meteo adapter + deterministic mock (timeouts, outages, stale data) |
| `floodguard/tools/incidents.py` | Report schema validation, prompt-injection quarantine, de-duplication, official lookup |
| `floodguard/risk.py` | Hazard rules `H(e)`, noisy-OR, closures, conflicts |
| `floodguard/routing.py` | Dijkstra with `C(e) = L(e) * (1 + lambda * H(e))` |
| `floodguard/agents/` | Specialist agents, explanation agent, LangGraph supervisor |
| `floodguard/baselines.py` | Baseline A (distance only) and Baseline B (fixed sequential pipeline) |
| `floodguard/grounding.py` | Claim-level evidence-grounding checker |
| `evaluation/` | Scenario evaluation, lambda sweep, randomised stress test |
| `data/` | Cached graph, landmarks, historical hotspot priors, 42 labelled scenarios, Open-Meteo sample |
| `scripts/` | Rebuild graph / scenarios, case-study figure |
| `report/` | IEEE-format report (`report.tex`, `report.pdf`) |
| `logs/audit_log.jsonl` | Per-run tool log, supervisor trace and explanation |

## Optional LLM mode

`python evaluation/run_eval.py --llm` (or the checkbox in the app) asks Claude (`claude-opus-5-5`)
to re-phrase the verified claims. A re-phrased text is used only if it adds no number or place
and drops no HISTORICAL/SIMULATED label. Otherwise the template text is kept. You need Anthropic API
credentials for this mode, and it was **not** used for the reported results.

## Data and licences

Road network: (c) OpenStreetMap contributors, ODbL 1.0. Weather: Open-Meteo (CC BY 4.0).
The historical hotspot records are illustrative placements on major arterials, not verified flood observations.
