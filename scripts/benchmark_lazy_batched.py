"""Delayed vs. eager geometry evaluation ablation across 16 NYC and Paris areas (Table B.1)."""

import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_lazy_real import load_case
from geopolicy.data import write_json
from geopolicy.fast_geometry import FastRectangleOracle
from geopolicy.geometry import PlacementRules
from geopolicy.lazy_geometry import solve_lazy
from geopolicy.optimization import Candidate, Instance, solve_cpsat
from geopolicy.topology import connected_sets


def run_single(geoms, adj, protocol: dict, lazy: bool) -> dict:
    from time import perf_counter

    start = perf_counter()
    rules = PlacementRules(**protocol["templates"])
    oracle = FastRectangleOracle(geoms, tuple(protocol["clearances_m"]), rules)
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
    ins = Instance(len(geoms), ((0, 1),), tuple(candidates), 1, protocol["coordination_budget"])
    if lazy:
        res = solve_lazy(
            ins, oracle.evaluate, time_limit=60.0, extra_batch=protocol.get("extra_batch", 16)
        )
        return {
            "objective_sqm": res.objective,
            "upper_bound": res.upper_bound,
            "status": res.status,
            "selected": res.selected,
            "oracle_calls": oracle.calls,
            "master_iterations": len(res.iterations),
            "total_seconds": perf_counter() - start,
            "witnesses": {cid: oracle.witnesses[cid] for cid in res.selected},
        }
    else:
        exact = [
            Candidate(c.id, c.parcels, c.area, c.policy, oracle.evaluate(c), c.coordination)
            for c in candidates
        ]
        res = solve_cpsat(
            Instance(len(geoms), ((0, 1),), tuple(exact), 1, protocol["coordination_budget"]),
            time_limit=60.0,
        )
        return {
            "objective_sqm": res.objective,
            "upper_bound": res.upper_bound,
            "status": res.status,
            "selected": res.selected,
            "oracle_calls": oracle.calls,
            "master_iterations": 1,
            "total_seconds": perf_counter() - start,
            "witnesses": {cid: oracle.witnesses[cid] for cid in res.selected},
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", choices=("standard", "fine"), default="standard")
    parser.add_argument("--split", choices=("development", "validation"), default="validation")
    args = parser.parse_args()

    ver = "lazy_batched_v2" if args.resolution == "standard" else "lazy_fine_v4"
    protocol = json.loads((ROOT / "configs" / f"{ver}.json").read_text(encoding="utf-8"))
    out = ROOT / "results" / ver / args.split
    reports = []

    for case in protocol[f"{args.split}_cases"]:
        ids, geoms, adj, provenance = load_case(case, protocol)
        runs = {"full": [], "lazy": []}
        for repeat in range(protocol["repetitions"]):
            order = (False, True) if repeat % 2 == 0 else (True, False)
            for lazy in order:
                runs["lazy" if lazy else "full"].append(run_single(geoms, adj, protocol, lazy))
        objectives = {r["objective_sqm"] for items in runs.values() for r in items}
        if len(objectives) != 1 or any(
            r["status"] != "OPTIMAL" for items in runs.values() for r in items
        ):
            raise RuntimeError("result disagreement or nonoptimal run")
        summary = {
            name: {
                "median_seconds": statistics.median(r["total_seconds"] for r in items),
                "min_seconds": min(r["total_seconds"] for r in items),
                "max_seconds": max(r["total_seconds"] for r in items),
                "oracle_calls": items[0]["oracle_calls"],
                "master_iterations": items[0]["master_iterations"],
            }
            for name, items in runs.items()
        }
        reports.append(
            {
                "case": case,
                "split": args.split,
                "parcel_ids": ids,
                "provenance": provenance,
                "objective_sqm": next(iter(objectives)),
                "summary": summary,
                "runs": runs,
            }
        )
        print(
            args.resolution,
            args.split,
            case["key"],
            summary["full"]["oracle_calls"],
            "->",
            summary["lazy"]["oracle_calls"],
            flush=True,
        )

    write_json(out / "audit.json", {"protocol": protocol, "split": args.split, "cases": reports})


if __name__ == "__main__":
    main()
