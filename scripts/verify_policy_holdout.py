"""Original-kernel geometry audit and exhaustive-policy verification for Holdout cohorts."""

from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, ROUND_FLOOR
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_lazy_real import load_case
from geopolicy.geometry import PlacementRules, RectangleOracle
from geopolicy.optimization import Candidate
from geopolicy.topology import connected_sets, graph_masks, vertices
from resilient_frontier_study import read
from shapely import from_wkt
from verify_resilience import IndependentFrame
from verify_resilient_frontier import sha, write

OUT = ROOT / "results" / "policy_holdout_v1"


class HoldoutFrame(IndependentFrame):
    """Reconstructs Holdout cohort scenarios directly from GeoJSON attributes."""

    def __init__(self, name: str):
        self.data = read(OUT / name / "catalogue.json")
        self.n = self.data["n_parcels"]
        self.cache = {}
        self.frame = {}
        self.sizes = []
        self.offsets = []
        self.attrs = []

        for a in self.data["inputs"]:
            self.sizes.append(len(a["ids"]))
            self.offsets.append(a["offset"])
            raw = {
                f["properties"]["bbl"]: f["properties"]["pluto"]
                for f in read(ROOT / a["case"]["path"])["features"]
            }
            values = []
            for bbl, wkt, stock in zip(a["ids"], a["geometries_wkt"], a["observed_units"]):
                assert int(Decimal(raw[bbl]["unitsres"])) == stock
                values.append(
                    (Decimal(str(from_wkt(wkt).area)), Decimal(raw[bbl]["residfar"]), stock)
                )
            self.attrs.append(values)

        for stress in (-1, 0, 1, 2, 3, 4):
            cs = {}
            exposure = {}
            for g in self.data["geometry_columns"]:
                a = g["area"]
                indices = list(vertices(g["mask"]))
                stock = sum(self.attrs[a][i][2] for i in indices)
                assert stock == g["exposed_units"]
                for p in (2 * g["clearance"], 2 * g["clearance"] + 1):
                    area = sum(self.attrs[a][i][0] * (self.attrs[a][i][1] + p % 2) for i in indices)
                    gross = min(
                        g["footprint"] * (9 if p % 2 else 6),
                        int(area.to_integral_value(rounding=ROUND_FLOOR)),
                    )
                    gain = max(0, gross * 4 // (5 * (100 if a == stress else 80)) - stock)
                    if gain:
                        cid = f"{a}:{g['mask']}:{p}"
                        cs[cid] = Candidate(
                            cid, g["mask"] << self.offsets[a], a, p, gain, len(indices) - 1
                        )
                        exposure[cid] = stock
            self.frame[stress] = (cs, exposure)


def verify_geometry(name: str, p: dict) -> dict:
    path = OUT / name / "catalogue.json"
    data = read(path)
    dest = OUT / name / "geometry_verification.json"
    if dest.exists():
        report = read(dest)
        assert report["catalogue_sha256"] == sha(path)
        return report

    original = {(g["area"], g["mask"], g["clearance"]): g for g in data["geometry_columns"]}
    seen = set()
    checked = 0
    for a, record in enumerate(data["inputs"]):
        ids, geoms, adj, source = load_case(record["case"], p)
        assert source["source_sha256"] == record["source"]["source_sha256"]
        lookup = dict(zip(ids, geoms))
        gs = [lookup[i] for i in record["ids"]]
        assert all(g.equals_exact(from_wkt(w), 1e-8) for g, w in zip(gs, record["geometries_wkt"]))

        old_index = [ids.index(i) for i in record["ids"]]
        mapping = {i: j for j, i in enumerate(old_index)}
        edges = [
            (mapping[i], mapping[j])
            for i in old_index
            for j in vertices(adj[i])
            if j in mapping and j > i
        ]
        rebuilt = graph_masks(len(gs), edges)
        assert tuple(record["adjacency"]) == tuple(rebuilt)
        oracle = RectangleOracle(gs, (2, 1), PlacementRules(**p["templates"]))
        for mask in connected_sets(rebuilt, p["max_assembly"]):
            for clearance in range(2):
                cid = f"{a}:{mask}:{clearance}"
                key = (a, mask, clearance)
                score = oracle.evaluate(
                    Candidate(cid, mask, a, clearance, 1_000_000, mask.bit_count() - 1)
                )
                checked += 1
                if score:
                    g = original[key]
                    seen.add(key)
                    assert score == g["footprint"] and oracle.witnesses[cid] == g["witness"]
                    assert abs(oracle.sites[mask].area - g["site_area"]) < 1e-8
                else:
                    assert key not in original
        print(name, record["case"]["key"], "geometry PASS", checked, flush=True)

    assert seen == set(original)
    report = {
        "status": "PASS",
        "catalogue_sha256": sha(path),
        "original_kernel_scores": checked,
        "positive_scores": len(seen),
    }
    write(dest, report)
    return report


def main() -> None:
    evidence = read(OUT / "results.json")
    assert evidence["completed_cells"] == 132
    p = read(ROOT / "configs" / "robust_capacity_v2.json")
    reports = []

    for name in ("relative_small", "relative_middle", "relative_large"):
        geometry = verify_geometry(name, p)
        frame = HoldoutFrame(name)
        policies = sorted(
            product(range(4), repeat=5),
            key=lambda pol: (sum((0, 1, 1, 2)[r] for r in pol), pol),
        )
        for mode in ("conditional_baseline", "public_service_screen"):
            for label in ("absolute20", "ten_percent_floor"):
                rows = sorted(
                    [
                        r
                        for r in evidence["rows"]
                        if r["group"] == name
                        and r["mode"] == mode
                        and r["exposure_definition"] == label
                    ],
                    key=lambda r: r["budget"],
                )
                assert [r["budget"] for r in rows] == list(range(11))
                cap = rows[0]["exposure_cap"]
                permanent = rows[0]["permanent_mask"]
                masks = list(
                    dict.fromkeys([permanent] + [permanent | (1 << i) for i in range(frame.n)])
                )
                original_cases = [(s, m) for s in (-1, 0, 1, 2, 3, 4) for m in masks]
                frequency = Counter(
                    (r["worst_event_witness"]["event"][0] - 1, r["worst_event_witness"]["blocked"])
                    for r in rows
                )
                cases = sorted(original_cases, key=lambda e: (-frequency[e], e))
                best = [0] * 11
                cache = {}
                certificate = []

                def eval_event(policy, event):
                    if (policy, event) not in cache:
                        cache[policy, event] = frame.evaluate(policy, *event, cap)
                    return cache[policy, event]

                for policy in policies:
                    cost = sum((0, 1, 1, 2)[r] for r in policy)
                    incumbent = best[cost]
                    bound = None
                    count = 0
                    for count, event in enumerate(cases, 1):
                        v = eval_event(policy, event)
                        bound = v if bound is None else min(bound, v)
                        if bound <= incumbent:
                            break
                    if count == len(cases):
                        for b in range(cost, 11):
                            best[b] = max(best[b], bound)
                    certificate.append(
                        {
                            "policy": policy,
                            "cost": cost,
                            "upper": bound,
                            "incumbent": incumbent,
                            "events_checked": count,
                        }
                    )

                for row in rows:
                    result = row["result"]
                    policy = tuple(result["policy"])
                    b = row["budget"]
                    assert (
                        result["status"] == "OPTIMAL"
                        and result["capacity_lower"] == result["capacity_upper"] == best[b]
                    )
                    assert sum((0, 1, 1, 2)[r] for r in policy) <= b
                    values = [eval_event(policy, event) for event in original_cases]
                    assert (
                        values == result["full_policy_check"]["values"] and min(values) == best[b]
                    )
                    w = row["worst_event_witness"]
                    assert (
                        frame.witness(w["selected"], policy, w["event"][0] - 1, w["blocked"], cap)
                        == w["gain"]
                        == best[b]
                    )

                name_proof = f"{name}_{mode}_{label}.json"
                write(OUT / "certificates" / name_proof, certificate)
                reports.append(
                    {
                        "group": name,
                        "mode": mode,
                        "exposure_definition": label,
                        "capacities": best,
                        "policies_enumerated": len(policies),
                        "certificate": name_proof,
                        "geometry": geometry,
                        "recourse_evaluations": len(cache),
                    }
                )
                print(name, mode, label, "holdout capacity PASS", best, flush=True)

    write(
        OUT / "verification.json",
        {
            "status": "PASS",
            "cells": 132,
            "reports": reports,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "evidence_sha256": sha(OUT / "results.json"),
            "verification_source_sha256": sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    main()
