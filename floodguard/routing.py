"""Deterministic routing engine (non-agent component, Objective 4).

Edge cost:  C(e) = L(e) * (1 + lambda * H(e)); closed edges are removed.
Both routes are solved with Dijkstra's algorithm (NetworkX). No LLM output
is ever used to compute a path or a number shown to the user.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import networkx as nx

from floodguard.risk import HazardLayer
from floodguard.tools.graph_tools import RoadNetwork, edge_id


class NoRouteError(Exception):
    pass


@dataclass
class Route:
    kind: str  # "shortest" | "risk_adjusted" | "baseline_a"
    nodes: list[int]
    edges: list[str]
    length_m: float
    cost: float
    hazard_exposure: float  # sum L(e) * H(e) under the layer used for planning
    hazard_edges: list[dict] = field(default_factory=list)
    roads: list[str] = field(default_factory=list)
    closed_edges_used: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _weight(layer: HazardLayer | None, lam: float, respect_closures: bool):
    def w(u, v, data):  # data: {key: attrs} for MultiDiGraph
        best = None
        for k, attrs in data.items():
            eid = edge_id(u, v, k)
            if layer is not None and respect_closures and layer.closed(eid):
                continue
            H = layer.H(eid) if layer is not None else 0.0
            c = attrs["length"] * (1.0 + lam * H)
            if best is None or c < best:
                best = c
        return best  # None => edge hidden

    return w


def _best_key(G, u, v, layer, lam, respect_closures):
    best_k, best_c = None, None
    for k, attrs in G[u][v].items():
        eid = edge_id(u, v, k)
        if layer is not None and respect_closures and layer.closed(eid):
            continue
        H = layer.H(eid) if layer is not None else 0.0
        c = attrs["length"] * (1.0 + lam * H)
        if best_c is None or c < best_c:
            best_k, best_c = k, c
    return best_k


def collapse_roads(net: RoadNetwork, edges: list[str], min_len: float = 150.0) -> list[str]:
    """Ordered list of road names that make up a meaningful part of a path."""
    seq: list[tuple[str, float]] = []
    for eid in edges:
        name = net.edge_name(eid)
        L = net.edge_length(eid)
        if seq and seq[-1][0] == name:
            seq[-1] = (name, seq[-1][1] + L)
        else:
            seq.append((name, L))
    out = []
    for name, L in seq:
        if L >= min_len and name != "unnamed road" and name not in out:
            out.append(name)
    return out


def evaluate_path(net: RoadNetwork, edges: list[str], layer: HazardLayer | None) -> dict:
    length = sum(net.edge_length(e) for e in edges)
    exposure, hz, closed = 0.0, [], 0
    if layer is not None:
        for e in edges:
            H = layer.H(e)
            if layer.closed(e):
                closed += 1
            if H > 0 or layer.closed(e):
                L = net.edge_length(e)
                exposure += L * H
                eh = layer.edges[e]
                hz.append({
                    "edge": e, "road": net.edge_name(e), "length_m": round(L, 1), "H": H,
                    "closed": eh.closed, "incidents": [c["incident"] for c in eh.contributions],
                    "flags": sorted(eh.flags),
                })
    return {"length_m": length, "hazard_exposure": exposure, "hazard_edges": hz, "closed_edges_used": closed}


def solve(net: RoadNetwork, origin: int, dest: int, layer: HazardLayer | None, lam: float,
          kind: str, respect_closures: bool = True) -> Route:
    G = net.G
    try:
        nodes = nx.dijkstra_path(G, origin, dest, weight=_weight(layer, lam, respect_closures))
    except (nx.NetworkXNoPath, nx.NodeNotFound) as exc:
        raise NoRouteError(str(exc)) from exc
    edges = [edge_id(u, v, _best_key(G, u, v, layer, lam, respect_closures)) for u, v in zip(nodes[:-1], nodes[1:])]
    ev = evaluate_path(net, edges, layer)
    cost = sum(net.edge_length(e) * (1 + lam * (layer.H(e) if layer else 0.0)) for e in edges)
    return Route(kind=kind, nodes=nodes, edges=edges, length_m=round(ev["length_m"], 1), cost=round(cost, 1),
                 hazard_exposure=round(ev["hazard_exposure"], 1), hazard_edges=ev["hazard_edges"],
                 roads=collapse_roads(net, edges), closed_edges_used=ev["closed_edges_used"])


def plan_routes(net: RoadNetwork, origin: int, dest: int, layer: HazardLayer, lam: float) -> dict[str, Route]:
    """Shortest (distance-only, closures respected) and risk-adjusted routes."""
    shortest = solve(net, origin, dest, layer, 0.0, "shortest")
    risk = solve(net, origin, dest, layer, lam, "risk_adjusted")
    return {"shortest": shortest, "risk_adjusted": risk}
