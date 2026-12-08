"""Parcel loader and eager-vs-delayed geometry benchmark on official cadastral extracts."""

from collections import deque
from dataclasses import asdict, replace
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geopolicy.data import write_json
from geopolicy.geometry import PlacementRules, RectangleOracle
from geopolicy.lazy_geometry import solve_lazy
from geopolicy.optimization import Candidate, Instance, solve_cpsat
from geopolicy.topology import connected_sets, graph_masks, vertices

OUT = ROOT / "results" / "lazy_real_v1"


def case_selection() -> dict:
    """Build or validate the registered NYC/Paris geometry sample selection."""
    cohort = json.loads(
        (ROOT / "results" / "multiarea_v1" / "selection.json").read_text(encoding="utf-8")
    )
    selected = []
    for borough in ("MN", "BX", "BK", "QN", "SI"):
        item = next(
            b for b in cohort["blocks"] if b["borough"] == borough and b["role"] == "development"
        )
        selected.append(
            {
                "city": "new_york",
                "key": f"{borough}_{item['block']}",
                "epsg": 32618,
                "path": str(
                    Path("data/processed/multiarea_v1") / f"{borough}_{item['block']}.geojson"
                ),
                "section": None,
            }
        )

    sections = json.loads(
        (ROOT / "results" / "multicity_v1" / "paris_topology_selection.json").read_text(
            encoding="utf-8"
        )
    )["sections"]
    for commune in ("75103", "75114", "75118"):
        item = next(s for s in sections if commune in s["source"])
        selected.append(
            {
                "city": "paris",
                "key": item["key"],
                "epsg": 2154,
                "path": str(Path("data/processed/multicity_v1") / item["source"]),
                "section": item["section"],
            }
        )

    protocol = {
        "version": "lazy_real_v1",
        "cases": selected,
        "max_parcels": 10,
        "max_assembly": 4,
        "selection": (
            "First pilot block per NYC borough and first sampled section per Paris commune; "
            "largest connected component followed by deterministic BFS from smallest parcel ID."
        ),
        "clearances_m": [2, 1],
        "policy_costs": [[0, 1]],
        "policy_budget": 1,
        "coordination_budget": 4,
        "adjacency_min_shared_m": 1.0,
        "overlap_area_tolerance_sqm": 0.001,
        "templates": asdict(PlacementRules()),
        "objective": "sum of largest feasible finite-catalogue rectangle areas, sqm",
    }
    path = ROOT / "configs" / "lazy_real_v1.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise RuntimeError("protocol changed; use a new benchmark version")
    write_json(path, protocol)
    write_json(
        OUT / "protocol_registration.json",
        {"protocol": protocol, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    )
    return protocol


def load_case(case: dict, protocol: dict):
    """Project parcel polygons, build physical adjacency graph, and extract BFS cap."""
    from pyproj import Transformer
    from shapely import STRtree, transform
    from shapely.geometry import shape

    project = Transformer.from_crs(4326, case["epsg"], always_xy=True).transform
    path = ROOT / case["path"]
    features = json.loads(path.read_text(encoding="utf-8"))["features"]

    records = []
    for feat in features:
        if case["section"] and feat["properties"]["section"] != case["section"]:
            continue
        parcel_id = str(feat["properties"].get("bbl") or feat["properties"]["id"])
        geom = shape(feat["geometry"])
        if not geom.is_valid or geom.is_empty:
            continue
        records.append((parcel_id, transform(geom, project, interleaved=False)))

    records.sort(key=lambda item: item[0])
    geoms = [g for _, g in records]
    tree = STRtree(geoms)
    edges = []
    for i, geom in enumerate(geoms):
        for j in tree.query(geom):
            j = int(j)
            if j <= i:
                continue
            other = geoms[j]
            if geom.intersection(other).area > protocol["overlap_area_tolerance_sqm"]:
                continue
            if (
                geom.boundary.intersection(other.boundary).length
                >= protocol["adjacency_min_shared_m"]
            ):
                edges.append((i, j))

    adj = graph_masks(len(geoms), edges)
    remaining = set(range(len(geoms)))
    components = []
    while remaining:
        seed = min(remaining)
        queue = [seed]
        component = {seed}
        while queue:
            v = queue.pop()
            for w in vertices(adj[v]):
                if w not in component:
                    component.add(w)
                    queue.append(w)
        remaining -= component
        components.append(component)

    largest = min(components, key=lambda c: (-len(c), min(c)))
    bfs = deque([min(largest)])
    seen = set(bfs)
    chosen = []
    while bfs and len(chosen) < protocol["max_parcels"]:
        v = bfs.popleft()
        chosen.append(v)
        for w in vertices(adj[v]):
            if w not in seen:
                seen.add(w)
                bfs.append(w)

    remap = {v: i for i, v in enumerate(chosen)}
    pairs = [(remap[a], remap[b]) for a, b in edges if a in remap and b in remap]
    provenance = {
        "source_file": case["path"],
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_valid_count": len(records),
        "largest_component_size": len(largest),
    }
    return (
        [records[i][0] for i in chosen],
        [geoms[i] for i in chosen],
        graph_masks(len(chosen), pairs),
        provenance,
    )


def run_method(geoms, adj, protocol: dict, lazy: bool) -> dict:
    """Run either eager enumeration or delayed geometric refinement on one area."""
    start = perf_counter()
    oracle = RectangleOracle(geoms, tuple(protocol["clearances_m"]))
    masks = list(connected_sets(adj, protocol["max_assembly"]))
    candidates = [
        Candidate(
            f"{mask}_{policy}",
            mask,
            0,
            policy,
            oracle.upper_bound(mask, policy),
            mask.bit_count() - 1,
        )
        for mask in masks
        for policy in range(2)
    ]
    preparation = perf_counter() - start
    ins = Instance(len(geoms), ((0, 1),), tuple(candidates), 1, protocol["coordination_budget"])
    if lazy:
        result = solve_lazy(ins, oracle.evaluate, time_limit=60)
    else:
        exact = []
        for c in candidates:
            score = oracle.evaluate(c)
            if score > c.gain:
                raise RuntimeError(f"invalid geometric upper: {c.id}")
            exact.append(replace(c, gain=score))
        result = solve_cpsat(replace(ins, candidates=tuple(exact)), time_limit=60)

    total = perf_counter() - start
    return {
        "objective_sqm": result.objective,
        "upper_bound": result.upper_bound,
        "status": result.status,
        "selected": result.selected,
        "candidates": len(candidates),
        "oracle_calls": oracle.calls,
        "preparation_seconds": preparation,
        "total_seconds": total,
        "witnesses": {cid: oracle.witnesses[cid] for cid in result.selected},
        "iterations": result.iterations if lazy else [],
    }


def main() -> None:
    protocol = case_selection()
    reports = []
    for case in protocol["cases"]:
        ids, geoms, adj, provenance = load_case(case, protocol)
        full = run_method(geoms, adj, protocol, False)
        lazy = run_method(geoms, adj, protocol, True)
        if (
            full["status"] == lazy["status"] == "OPTIMAL"
            and full["objective_sqm"] != lazy["objective_sqm"]
        ):
            raise RuntimeError("full/lazy objective disagreement")
        report = {
            "case": case,
            "parcel_ids": ids,
            "n_parcels": len(ids),
            "provenance": provenance,
            "full": full,
            "lazy": lazy,
        }
        reports.append(report)
        write_json(OUT / "cases" / f"{case['key']}.json", report)
        print(
            case["key"],
            len(ids),
            "parcels;",
            full["objective_sqm"],
            lazy["objective_sqm"],
            "calls",
            full["oracle_calls"],
            lazy["oracle_calls"],
            "seconds",
            round(full["total_seconds"], 3),
            round(lazy["total_seconds"], 3),
            flush=True,
        )
    write_json(
        OUT / "audit.json",
        {
            "protocol": protocol,
            "cases": reports,
            "runtime": {
                "python": sys.version,
                "platform": platform.platform(),
                "shapely": version("shapely"),
                "ortools": version("ortools"),
                "numpy": version("numpy"),
            },
        },
    )


if __name__ == "__main__":
    main()
