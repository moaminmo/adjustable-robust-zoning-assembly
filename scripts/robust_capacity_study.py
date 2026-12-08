"""Catalog construction and two-stage robust policy appraisal for NYC cohorts."""

import argparse
from decimal import Decimal, InvalidOperation
from itertools import combinations
import json
from math import ceil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_lazy_real import load_case
from geopolicy.capacity import Typology
from geopolicy.corner_geometry import CornerRectangleOracle
from geopolicy.data import write_json
from geopolicy.geometry import PlacementRules
from geopolicy.optimization import Candidate, Instance
from geopolicy.robust_policy import Scenario, evaluate_policy, solve_robust_inverse
from geopolicy.topology import connected_sets, graph_masks, vertices

OUT = ROOT / "results" / "robust_capacity_v2"


def protocol() -> dict:
    """Load the registered NYC cohort protocol."""
    return json.loads((ROOT / "configs" / "robust_capacity_v2.json").read_text(encoding="utf-8"))


def catalogue(group: dict, p: dict) -> dict:
    """Build or load the geometric assembly catalog for one five-borough cohort."""
    path = OUT / group["name"] / "catalogue.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    inputs = []
    columns = []
    offset = 0
    for a, case in enumerate(group["cases"]):
        ids, geoms, adj, source = load_case(case, p)
        props = {
            f["properties"]["bbl"]: f["properties"]
            for f in json.loads((ROOT / case["path"]).read_text(encoding="utf-8"))["features"]
        }
        retained = []
        stock = []
        excluded = []
        for i, id_ in enumerate(ids):
            try:
                val = Decimal(str((props[id_].get("pluto") or {}).get("unitsres")))
                if not val.is_finite() or val < 0 or val != val.to_integral_value():
                    raise ValueError()
            except (ValueError, InvalidOperation):
                excluded.append(id_)
                continue
            retained.append(i)
            stock.append(int(val))

        if not retained:
            raise ValueError("cohort area has no retained parcels with valid stock records")

        mapping = {v: i for i, v in enumerate(retained)}
        edges = [
            (mapping[i], mapping[j])
            for i in retained
            for j in vertices(adj[i])
            if j in mapping and j > i
        ]
        g = [geoms[i] for i in retained]
        adj = graph_masks(len(g), edges)
        oracle = CornerRectangleOracle(g, (2, 1), PlacementRules(**p["templates"]))
        inputs.append(
            {
                "case": case,
                "ids": [ids[i] for i in retained],
                "observed_units": stock,
                "excluded_missing_stock": excluded,
                "source": source,
                "geometries_wkt": [v.wkt for v in g],
                "adjacency": adj,
                "offset": offset,
            }
        )
        for mask in connected_sets(adj, p["max_assembly"]):
            removed = sum(stock[i] for i in vertices(mask))
            for clearance in range(2):
                cid = f"{a}:{mask}:{clearance}"
                footprint = oracle.evaluate(
                    Candidate(cid, mask, a, clearance, 1_000_000, mask.bit_count() - 1)
                )
                if footprint:
                    columns.append(
                        {
                            "area": a,
                            "mask": mask,
                            "parcels": mask << offset,
                            "clearance": clearance,
                            "footprint": footprint,
                            "site_area": oracle.sites[mask].area,
                            "exposed_units": removed,
                            "witness": oracle.witnesses[cid],
                        }
                    )
        offset += len(g)
        print(group["name"], case["key"], "catalogue", len(columns), flush=True)

    data = {"n_parcels": offset, "inputs": inputs, "geometry_columns": columns}
    write_json(path, data)
    return data


def scenarios(data: dict, p: dict, target: int, gamma: int) -> list[Scenario]:
    """Generate unit-size stress scenarios with at most ``gamma`` stressed areas."""
    n_areas = len(data["inputs"])
    cases = []
    for count in range(gamma + 1):
        for stressed in combinations(range(n_areas), count):
            cs = []
            exposure = {}
            stress = set(stressed)
            for row in data["geometry_columns"]:
                for policy in (row["clearance"] * 2, row["clearance"] * 2 + 1):
                    a = row["area"]
                    size = 100 if a in stress else 80
                    rule = Typology(3000 if policy % 2 else 2000, 9 if policy % 2 else 6, 800, size)
                    gain = max(
                        0,
                        rule.gross_units(row["footprint"], row["site_area"]) - row["exposed_units"],
                    )
                    if gain:
                        cid = f"{a}:{row['mask']}:{policy}"
                        cs.append(
                            Candidate(
                                cid,
                                row["parcels"],
                                a,
                                policy,
                                gain,
                                row["mask"].bit_count() - 1,
                            )
                        )
                        exposure[cid] = row["exposed_units"]
            name = "nominal" if not stressed else "stress_" + "_".join(map(str, stressed))
            ins = Instance(
                data["n_parcels"],
                tuple((0, 1, 1, 2) for _ in range(n_areas)),
                tuple(cs),
                2 * n_areas,
                10,
            )
            cases.append(Scenario(name, ins, exposure, target))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--group",
        choices=("all", "development", "relative_small", "relative_middle", "relative_large"),
        default="all",
    )
    args = parser.parse_args()
    p = protocol()
    for group in p["groups"]:
        if args.group != "all" and args.group != group["name"]:
            continue
        data = catalogue(group, p)
        base = scenarios(data, p, 0, 0)[0]
        baseline = evaluate_policy(base, (0,) * len(data["inputs"]), 10, time_limit=120)
        if baseline["status"] != "OPTIMAL":
            raise RuntimeError("baseline unresolved; targets cannot be defined")

        rows = []
        for fraction in p["target_fraction_increases"]:
            target = baseline["objective"] + max(1, ceil(baseline["objective"] * fraction))
            for cap in p["exposure_caps"]:
                for gamma in p["uncertainty_budgets"]:
                    cases = scenarios(data, p, target, gamma)
                    result = solve_robust_inverse(cases, 10, cap, time_limit=120)
                    reference = solve_robust_inverse(
                        cases, 10, cap, time_limit=120, monolithic=True
                    )
                    assert result["status"] == reference["status"] == "INFEASIBLE" or (
                        result["status"] == reference["status"] == "OPTIMAL"
                        and result["cost_upper"] == reference["cost_upper"]
                    )
                    row = {
                        "fraction": fraction,
                        "target": target,
                        "gamma": gamma,
                        "exposure_cap": cap,
                        "scenarios": len(cases),
                        "result": result,
                        "full_scenario_reference": reference,
                    }
                    if result["status"] == "OPTIMAL":
                        costs = [solve_robust_inverse([s], 10, cap, time_limit=30) for s in cases]
                        row["adaptive_scenario_minima"] = [
                            {"scenario": s.name, "result": r} for s, r in zip(cases, costs)
                        ]
                        if all(r["status"] == "OPTIMAL" for r in costs):
                            row["nonanticipativity_premium"] = result["cost_upper"] - max(
                                r["cost_upper"] for r in costs
                            )
                    rows.append(row)
                    print(
                        group["name"],
                        target,
                        cap,
                        gamma,
                        result["status"],
                        result["cost_lower"],
                        result["cost_upper"],
                        flush=True,
                    )
        write_json(OUT / group["name"] / "results.json", {"baseline": baseline, "rows": rows})


if __name__ == "__main__":
    main()
