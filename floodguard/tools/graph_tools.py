"""Road-graph tools: loading the cached OSM graph, snapping points and
mapping incident reports onto road edges.

Edges are identified by the string ``"u-v-k"`` (OSMnx MultiDiGraph key).
All spatial queries run in a projected CRS (UTM 42N) so distances are metres.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import networkx as nx
import numpy as np
import osmnx as ox
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from floodguard.config import GRAPH_PATH, PILOT_BBOX, PROJECTED_CRS

# Urdu-script OSM names -> English display aliases (display only; ids unchanged)
NAME_ALIASES = {
    "یونیورسٹی روڈ": "University Road",
    "اسٹیڈیم روڈ": "Stadium Road",
    "راشد منہاس روڈ": "Rashid Minhas Road",
    "کشمیر روڈ": "Kashmir Road",
    "سروس روڈ": "Service Road",
    "جوہر چورنگی روڈ": "Johar Chowrangi Road",
}


def edge_id(u: int, v: int, k: int) -> str:
    return f"{u}-{v}-{k}"


def parse_edge_id(eid: str) -> tuple[int, int, int]:
    u, v, k = eid.split("-")
    return int(u), int(v), int(k)


def display_name(raw) -> str:
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if not raw:
        return "unnamed road"
    return NAME_ALIASES.get(raw, raw)


def names_of(raw) -> list[str]:
    """All display names of an edge (OSM may store a list)."""
    if isinstance(raw, list):
        return [NAME_ALIASES.get(r, r) for r in raw if r]
    return [NAME_ALIASES.get(raw, raw)] if raw else []


@dataclass
class RoadNetwork:
    G: nx.MultiDiGraph
    edge_ids: list[str]
    edge_geoms: list[LineString]  # projected
    tree: STRtree
    node_ids: np.ndarray
    node_xy: np.ndarray  # projected coordinates
    to_proj: Transformer
    to_wgs: Transformer

    # ------------------------------------------------------------ queries
    def in_pilot_area(self, lat: float, lon: float) -> bool:
        w, s, e, n = PILOT_BBOX
        return s <= lat <= n and w <= lon <= e

    def project(self, lat: float, lon: float) -> tuple[float, float]:
        return self.to_proj.transform(lon, lat)

    def nearest_node(self, lat: float, lon: float) -> tuple[int, float]:
        x, y = self.project(lat, lon)
        d2 = (self.node_xy[:, 0] - x) ** 2 + (self.node_xy[:, 1] - y) ** 2
        i = int(np.argmin(d2))
        return int(self.node_ids[i]), float(np.sqrt(d2[i]))

    def edges_near(self, lat: float, lon: float, radius_m: float) -> list[tuple[str, float]]:
        """All edges whose geometry lies within ``radius_m`` of the point."""
        x, y = self.project(lat, lon)
        p = Point(x, y)
        idx = self.tree.query(p.buffer(radius_m))
        out = []
        for i in idx:
            d = self.edge_geoms[i].distance(p)
            if d <= radius_m:
                out.append((self.edge_ids[i], float(d)))
        return sorted(out, key=lambda t: t[1])

    def edge_data(self, eid: str) -> dict:
        u, v, k = parse_edge_id(eid)
        return self.G.edges[u, v, k]

    def has_edge(self, eid: str) -> bool:
        try:
            u, v, k = parse_edge_id(eid)
        except ValueError:
            return False
        return self.G.has_edge(u, v, k)

    def edge_name(self, eid: str) -> str:
        return display_name(self.edge_data(eid).get("name"))

    def edge_length(self, eid: str) -> float:
        return float(self.edge_data(eid)["length"])

    def edge_latlon(self, eid: str) -> list[tuple[float, float]]:
        u, v, k = parse_edge_id(eid)
        d = self.G.edges[u, v, k]
        if "geometry" in d:
            return [(y, x) for x, y in d["geometry"].coords]
        return [(self.G.nodes[u]["y"], self.G.nodes[u]["x"]), (self.G.nodes[v]["y"], self.G.nodes[v]["x"])]

    def edges_by_name(self, name: str) -> list[str]:
        out = []
        for u, v, k, d in self.G.edges(keys=True, data=True):
            if name in names_of(d.get("name")):
                out.append(edge_id(u, v, k))
        return out

    def reverse_edges(self, eid: str) -> list[str]:
        """Edges running the opposite direction between the same nodes."""
        u, v, _ = parse_edge_id(eid)
        if self.G.has_edge(v, u):
            return [edge_id(v, u, k) for k in self.G[v][u]]
        return []


@lru_cache(maxsize=1)
def load_network() -> RoadNetwork:
    if not GRAPH_PATH.exists():
        raise FileNotFoundError(
            f"{GRAPH_PATH} missing - run `python scripts/build_graph.py` once with internet access."
        )
    G = ox.load_graphml(GRAPH_PATH)
    to_proj = Transformer.from_crs("EPSG:4326", PROJECTED_CRS, always_xy=True)
    to_wgs = Transformer.from_crs(PROJECTED_CRS, "EPSG:4326", always_xy=True)

    node_ids = np.array(list(G.nodes), dtype=np.int64)
    lons = np.array([G.nodes[n]["x"] for n in node_ids])
    lats = np.array([G.nodes[n]["y"] for n in node_ids])
    xs, ys = to_proj.transform(lons, lats)
    node_xy = np.column_stack([xs, ys])

    edge_ids, geoms = [], []
    for u, v, k, d in G.edges(keys=True, data=True):
        if "geometry" in d:
            coords = list(d["geometry"].coords)
        else:
            coords = [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])]
        px, py = to_proj.transform([c[0] for c in coords], [c[1] for c in coords])
        edge_ids.append(edge_id(u, v, k))
        geoms.append(LineString(list(zip(px, py))))
    tree = STRtree(geoms)
    return RoadNetwork(G, edge_ids, geoms, tree, node_ids, node_xy, to_proj, to_wgs)
