"""Download and cache the Karachi East pilot drive network (Objective 1).

Run once with network access:
    python scripts/build_graph.py

The resulting GraphML file is committed to data/ so every later run
(evaluation, tests, UI) works offline and is reproducible.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import osmnx as ox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from floodguard.config import PILOT_BBOX, GRAPH_PATH  # noqa: E402


def main() -> None:
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(ROOT / ".osm_cache")
    ox.settings.log_console = False
    west, south, east, north = PILOT_BBOX
    print(f"Downloading drive network for bbox {PILOT_BBOX} ...")
    G = ox.graph_from_bbox((west, south, east, north), network_type="drive", simplify=True)
    # keep the largest strongly connected component so every O/D pair is routable
    G = ox.truncate.largest_component(G, strongly=True)
    G = ox.distance.add_edge_lengths(G) if not all("length" in d for *_, d in G.edges(data=True)) else G
    GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G, GRAPH_PATH)
    meta = {
        "bbox_west_south_east_north": PILOT_BBOX,
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "network_type": "drive",
        "source": "OpenStreetMap contributors via OSMnx " + ox.__version__,
        "license": "ODbL 1.0",
    }
    (GRAPH_PATH.parent / "graph_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
