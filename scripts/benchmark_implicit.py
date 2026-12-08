"""Paired runner comparing full enumeration against implicit assembly column generation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_lazy_real import load_case
from geopolicy.column_generation import ImplicitCatalogue, solve_columns
from geopolicy.completion import PricingArea
from geopolicy.data import write_json
from geopolicy.fast_geometry import FastRectangleOracle
from geopolicy.geometry import PlacementRules
from geopolicy.optimization import Candidate, Instance, _selection_value, solve_cpsat
from geopolicy.topology import connected_sets

OUT = ROOT / "results" / "implicit_pricing"


def register() -> dict:
    return json.loads((ROOT / "configs" / "implicit_pricing_v6.json").read_text(encoding="utf-8"))


def full_solve(areas, k: int, budget: int, coord: int, time_limit: float) -> dict:
    """Exhaustive connected-set enumeration with periodic CP-SAT incumbents."""
    start = perf_counter()
    deadline = start + time_limit
    cat = ImplicitCatalogue(areas, k, budget, coord)
    incumbent = 0
    selected = ()
    policies = (0,) * len(areas)
    upper = sum(len(a.adj) * int(a.oracle.values[0]) for a in areas)
    status = "TIME_LIMIT"
    master_calls = 0

    def master(limit: float, complete: bool = False) -> None:
        nonlocal incumbent, selected, policies, upper, status, master_calls
        if perf_counter() >= deadline:
            return
        master_calls += 1
        try:
            result = solve_cpsat(
                cat.instance(), time_limit=max(0.001, min(limit, deadline - perf_counter()))
            )
        except RuntimeError as error:
            if "UNKNOWN" not in str(error):
                raise
            return
        if result.objective >= incumbent:
            incumbent, selected, policies = result.objective, result.selected, result.policies
        if complete:
            upper = min(upper, int(result.upper_bound))
            if result.status == "OPTIMAL":
                status = "OPTIMAL"

    def score(a: int, mask: int, r: int) -> None:
        c = cat.exact(a, mask, r)
        if c.gain > 0:
            cat.columns[c.id] = c

    for a, area in enumerate(areas):
        for r, cost in enumerate(area.costs):
            if cost > budget:
                continue
            for i in range(len(area.adj)):
                if perf_counter() >= deadline:
                    break
                score(a, 1 << i, r)
    master(2.0)

    last = len(cat.scores)
    complete = True
    for a, area in enumerate(areas):
        for mask in connected_sets(area.adj, min(k, coord + 1)):
            for r, cost in enumerate(area.costs):
                if cost > budget:
                    continue
                if perf_counter() >= deadline:
                    complete = False
                    break
                score(a, mask, r)
                if len(cat.scores) - last >= 512:
                    master(1.0)
                    last = len(cat.scores)
            if not complete:
                break
        if not complete:
            break

    master(deadline - perf_counter(), complete)
    return {
        "objective": incumbent,
        "upper_bound": upper,
        "status": status,
        "selected": selected,
        "policies": policies,
        "columns": [asdict(c) for c in cat.columns.values()],
        "exact_scores": cat.scores,
        "iterations": [],
        "certificate": {"kind": "complete_enumeration" if complete else "universal_score_bound"},
        "master_calls": master_calls,
        "seconds": perf_counter() - start,
    }


def run(inputs, scenario: dict, protocol: dict, method: str) -> dict:
    """Execute one timed benchmark run (``full`` or ``implicit``) on ``inputs``."""
    start = perf_counter()
    areas = [
        PricingArea(
            record["case"]["key"],
            adj,
            FastRectangleOracle(
                geoms,
                tuple(protocol["clearances_m"]),
                PlacementRules(**scenario["templates"]),
            ),
        )
        for record, geoms, adj in inputs
    ]
    budget = len(areas) // 2
    coord = 2 * len(areas)
    remaining = protocol["time_limit_seconds"] - (perf_counter() - start)
    if method == "full":
        row = full_solve(areas, scenario["k"], budget, coord, remaining)
    else:
        row = asdict(
            solve_columns(
                areas,
                scenario["k"],
                budget,
                coord,
                time_limit=remaining,
                batch_size=protocol["batch_size"],
                scale=protocol["dual_scale"],
                use_completion_bound=method != "ceiling_only",
            )
        )

    row["total_seconds"] = perf_counter() - start
    row["geometry_calls"] = sum(a.oracle.calls for a in areas)
    row["witnesses"] = {
        cid: area.oracle.witnesses[cid]
        for cid in row["selected"]
        for area in areas
        if cid in area.oracle.witnesses
    }
    ins = Instance(
        sum(len(a.adj) for a in areas),
        tuple(a.costs for a in areas),
        tuple(Candidate(**c) for c in row["columns"]),
        budget,
        coord,
    )
    assert (
        _selection_value(ins, [c for c in ins.candidates if c.id in row["selected"]])[0]
        == row["objective"]
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("development", "validation"), required=True)
    args = parser.parse_args()
    p = register()
    rows = []

    for scenario in p[f"{args.split}_scenarios"]:
        for city in ("new_york", "paris"):
            inputs = []
            for case in p[f"{args.split}_cases"]:
                if case["city"] != city:
                    continue
                ids, geoms, adj, source = load_case(case, {**p, "max_parcels": scenario["cap"]})
                inputs.append(({"case": case, "ids": ids, "source": source}, geoms, adj))

            runs = {"full": [], "implicit": []}
            for repeat in range(p[f"{args.split}_repetitions"]):
                order = ("full", "implicit") if repeat % 2 == 0 else ("implicit", "full")
                for method in order:
                    row = run(inputs, scenario, p, method)
                    runs[method].append(row)
                    print(
                        args.split,
                        city,
                        scenario["cap"],
                        scenario["k"],
                        repeat,
                        method,
                        row["status"],
                        row["objective"],
                        row["upper_bound"],
                        round(row["total_seconds"], 3),
                        row["geometry_calls"],
                        flush=True,
                    )
                    write_json(
                        OUT
                        / args.split
                        / f"{city}_{scenario['cap']}_{scenario['k']}_{repeat}_{method}.json",
                        row,
                    )

            exact = {r["objective"] for rr in runs.values() for r in rr if r["status"] == "OPTIMAL"}
            assert len(exact) <= 1, "full and implicit optima disagree"
            for optimum in exact:
                assert all(
                    r["objective"] <= optimum <= r["upper_bound"]
                    for rr in runs.values()
                    for r in rr
                )

            rows.append(
                {
                    "city": city,
                    "scenario": scenario,
                    "areas": [r for r, _, _ in inputs],
                    "n_parcels": sum(len(r["ids"]) for r, _, _ in inputs),
                    "n_areas": len(inputs),
                    "policy_budget": len(inputs) // 2,
                    "coordination_budget": 2 * len(inputs),
                    "runs": runs,
                    "medians": {
                        m: statistics.median(r["total_seconds"] for r in rr)
                        for m, rr in runs.items()
                    },
                }
            )
    write_json(OUT / args.split / "audit.json", {"protocol": p, "instances": rows})


if __name__ == "__main__":
    main()
