"""Central, documented configuration for FloodGuard AI.

Every number that influences a route or an explanation lives here so that
the risk rules are transparent and can be cited in the report.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
GRAPH_PATH = DATA_DIR / "karachi_east_drive.graphml"
LANDMARKS_PATH = DATA_DIR / "landmarks.json"
HISTORICAL_INCIDENTS_PATH = DATA_DIR / "incidents" / "historical_hotspots.json"
SCENARIOS_PATH = DATA_DIR / "scenarios" / "scenarios.json"
LOG_DIR = ROOT / "logs"

# Pilot area: PECHS / Shahrah-e-Faisal / Gulshan-e-Iqbal corridor, Karachi East.
# (west, south, east, north) in WGS84 degrees.
PILOT_BBOX = (67.045, 24.855, 67.125, 24.935)
PILOT_CENTER = (24.895, 67.085)  # (lat, lon) used for weather queries
PROJECTED_CRS = "EPSG:32642"  # UTM zone 42N, metres

# ---------------------------------------------------------------- routing
DEFAULT_LAMBDA = 5.0  # C(e) = L(e) * (1 + lambda * H(e))
LAMBDA_SWEEP = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]
SNAP_MAX_DISTANCE_M = 400.0  # origin/destination must snap within this distance

# ---------------------------------------------------------------- incidents
INCIDENT_SNAP_RADIUS_M = 35.0  # default radius when a report gives a point only
SEVERITY_SCORE = {"low": 0.3, "moderate": 0.6, "high": 0.9, "impassable": 1.0}
SOURCE_RELIABILITY = {
    "official": 1.0,          # e.g. traffic police / municipal notice
    "verified_crowd": 0.8,    # crowd report corroborated by a second source
    "unverified_crowd": 0.5,  # single social-media / citizen report
    "historical_curated": 0.6,  # curated hotspot prior (not a current observation)
}
VERIFICATION_FACTOR = {"verified": 1.0, "unverified": 0.7, "disputed": 0.5}

# Freshness: reports younger than FRESH_HOURS count fully, then decay linearly
# to STALE_FLOOR at STALE_HOURS; anything older is flagged "stale".
FRESH_HOURS = 3.0
STALE_HOURS = 12.0
STALE_FLOOR = 0.15

# Historical hotspots are priors, gated by observed rainfall (mm in last 3 h).
# Weather is never treated as proof that a particular road is flooded.
RAIN_GATES = [  # (min_mm_3h, factor applied to historical priors)
    (15.0, 0.6),
    (5.0, 0.4),
    (1.0, 0.2),
    (0.0, 0.0),
]
UNKNOWN_WEATHER_PRIOR_FACTOR = 0.35  # weather unavailable -> conservative prior
WEATHER_MAX_AGE_HOURS = 3.0  # observations older than this are "stale weather"

# A closure removes the edge only when it is impassable, fresh and from an
# official or verified source. Otherwise it is treated as a very high penalty.
CLOSURE_MIN_RELIABILITY = 0.8

# Explanation / safety wording
FORBIDDEN_WORDS = ["safe route", "guaranteed", "no risk", "is safe", "are safe", "completely dry"]
DISCLAIMER = (
    "Decision support only - routes are unverified and are not emergency advice. "
    "Follow official closures and instructions from local authorities."
)

# Optional LLM (explanation phrasing only). Disabled unless an API key is set.
LLM_MODEL = "claude-opus-5-5"
LLM_PRICE_PER_MTOK = {"input": 4.0, "output": 20.0}  # USD, used for spend estimates

# Simulated adapter latency (seconds) so latency metrics are non-trivial
MOCK_LATENCY = {"weather": 0.030, "incidents": 0.020, "official": 0.025, "timeout": 0.150}
