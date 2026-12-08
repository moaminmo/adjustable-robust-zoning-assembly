"""Independent original-kernel geometry and whole-packing verification for NYC cohorts."""

import argparse
import json
from math import floor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_lazy_real import load_case
from geopolicy.data import write_json
from geopolicy.geometry import PlacementRules, RectangleOracle
from geopolicy.local_frontiers import solve_frontier_master
from geopolicy.optimization import Candidate
from geopolicy.topology import connected_sets, vertices
from robust_capacity_study import scenarios
from shapely import from_wkt

OUT = ROOT / "results" / "robust_capacity_v2"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="all")
    args = parser.parse_args()
    p = json.loads((ROOT / "configs" / "robust_capacity_v2.json").read_text(encoding="utf-8"))

    for group in p["groups"]:
        name = group["name"]
        if args.group != "all" and args.group != name:
            continue
        data = json.loads((OUT / name / "catalogue.json").read_text(encoding="utf-8"))
        output = json.loads((OUT / name / "results.json").read_text(encoding="utf-8"))
        original = {
            f"{r['area']}:{r['mask']}:{r['clearance']}": r for r in data["geometry_columns"]
        }
        seen = set()
        geometry_checks = 0
        witnesses = 0

        for a, record in enumerate(data["inputs"]):
            ids, geoms, adj, source = load_case(record["case"], p)
            assert source["source_sha256"] == record["source"]["source_sha256"]
            lookup = dict(zip(ids, geoms))
            gs = [lookup[i] for i in record["ids"]]
            props = {
                f["properties"]["bbl"]: f["properties"]
                for f in json.loads((ROOT / record["case"]["path"]).read_text(encoding="utf-8"))[
                    "features"
                ]
            }
            assert record["observed_units"] == [
                int(props[i]["pluto"]["unitsres"]) for i in record["ids"]
            ]
            assert all(
                g.equals_exact(from_wkt(w), 1e-8) for g, w in zip(gs, record["geometries_wkt"])
            )
            oracle = RectangleOracle(gs, (2, 1), PlacementRules(**p["templates"]))
            for mask in connected_sets(tuple(record["adjacency"]), p["max_assembly"]):
                for clearance in range(2):
                    cid = f"{a}:{mask}:{clearance}"
                    score = oracle.evaluate(
                        Candidate(cid, mask, a, clearance, 1_000_000, mask.bit_count() - 1)
                    )
                    geometry_checks += 1
                    if score:
                        r = original[cid]
                        seen.add(cid)
                        assert score == r["footprint"] and oracle.witnesses[cid] == r["witness"]
                        assert abs(oracle.sites[mask].area - r["site_area"]) < 1e-8
                        assert r["exposed_units"] == sum(
                            record["observed_units"][i] for i in vertices(mask)
                        )
                    else:
                        assert cid not in original
            print(name, record["case"]["key"], "geometry verified", geometry_checks, flush=True)

        assert seen == set(original)
        geometry_verified = {
            "result": "PASS",
            "original_kernel_scores": geometry_checks,
            "positive_scores": len(seen),
        }
        write_json(OUT / name / "geometry_verification.json", geometry_verified)

        sizes = [len(r["ids"]) for r in data["inputs"]]
        cache = {}
        references = []
        for row in output["rows"]:
            cases = scenarios(data, p, row["target"], row["gamma"])
            by_scenario = {s.name: s for s in cases}
            for scenario in cases:
                stressed = (
                    set()
                    if scenario.name == "nominal"
                    else set(map(int, scenario.name.split("_")[1:]))
                )
                by_id = {c.id: c for c in scenario.instance.candidates}
                for source in data["geometry_columns"]:
                    for policy in (2 * source["clearance"], 2 * source["clearance"] + 1):
                        size = 100 if source["area"] in stressed else 80
                        gross = floor(
                            min(
                                source["footprint"] * (9 if policy % 2 else 6),
                                floor(source["site_area"] * (3 if policy % 2 else 2)),
                            )
                            * 0.8
                            / size
                            + 1e-10
                        )
                        net = max(0, gross - source["exposed_units"])
                        cid = f"{source['area']}:{source['mask']}:{policy}"
                        if net:
                            assert (
                                by_id[cid].gain == net
                                and scenario.exposed_units[cid] == source["exposed_units"]
                            )
                        else:
                            assert cid not in by_id

            reference = solve_frontier_master(
                cases, sizes, 10, row["exposure_cap"], frontier_cache=cache
            )
            result = row["result"]
            assert reference["status"] == result["status"]
            if result["status"] == "OPTIMAL":
                assert (
                    reference["cost_lower"]
                    == reference["cost_upper"]
                    == result["cost_lower"]
                    == result["cost_upper"]
                )
                for solution in (result, row["full_scenario_reference"], reference):
                    policy = solution["policy"]
                    assert sum((0, 1, 1, 2)[r] for r in policy) == solution["cost_upper"]
                    for witness in solution["witnesses"]:
                        scenario = by_scenario[witness["scenario"]]
                        columns = {c.id: c for c in scenario.instance.candidates}
                        used = gain = stock = q = 0
                        for cid in witness["selected"]:
                            c = columns[cid]
                            assert policy[c.area] == c.policy and not (used & c.parcels)
                            used |= c.parcels
                            gain += c.gain
                            stock += scenario.exposed_units[cid]
                            q += c.coordination
                        assert (
                            gain == witness["gain"] >= row["target"]
                            and stock == witness["exposed_units"]
                            and q == witness["coordination"] <= 10
                        )
                        assert row["exposure_cap"] is None or stock <= row["exposure_cap"]
                        witnesses += 1

            references.append(
                {
                    "target": row["target"],
                    "gamma": row["gamma"],
                    "exposure_cap": row["exposure_cap"],
                    "reference": reference,
                }
            )
            print(
                name,
                row["target"],
                row["exposure_cap"],
                row["gamma"],
                "reference",
                reference["status"],
                flush=True,
            )

        write_json(
            OUT / name / "verification.json",
            {
                "result": "PASS",
                "geometry": geometry_verified,
                "independent_whole_packing_formulation": True,
                "resource_cells": len(references),
                "scenario_witnesses_checked": witnesses,
                "distinct_local_frontiers": len(cache),
                "references": references,
                "source_hashes": {
                    r["case"]["key"]: r["source"]["source_sha256"] for r in data["inputs"]
                },
                "legal_capacity_claim": False,
            },
        )


if __name__ == "__main__":
    main()
