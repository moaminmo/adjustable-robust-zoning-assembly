"""Joint dwelling-size and parcel-availability stress appraisal (Table 6, Joint column)."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from attribute_far_sensitivity import make_cases
from geopolicy.availability import blocked_scenario, solve_availability_robust
from geopolicy.data import write_json
from geopolicy.local_frontiers import solve_frontier_master
from geopolicy.robust_policy import evaluate_policy

OUT = ROOT / "results" / "joint_resilience_v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-time", type=float, default=300)
    args = parser.parse_args()

    groups = ["development", "relative_small", "relative_middle", "relative_large"]
    protocol = json.loads(
        (ROOT / "configs" / "joint_resilience_v1.json").read_text(encoding="utf-8")
    )
    rows = []

    for name in groups:
        prefix = ROOT / "results" / "robust_capacity_v2" / name
        data = json.loads((prefix / "catalogue.json").read_text(encoding="utf-8"))
        far = json.loads((prefix / "attribute_far_sensitivity.json").read_text(encoding="utf-8"))
        by_id = {r["id"]: r for r in far["attributes"]}
        attrs = [
            [(Decimal(by_id[i]["area_sqm"]), Decimal(by_id[i]["residfar"])) for i in r["ids"]]
            for r in data["inputs"]
        ]
        cases = make_cases(data, attrs, far["target"], 1)
        n = data["n_parcels"]
        sizes = [len(r["ids"]) for r in data["inputs"]]
        full = [
            blocked_scenario(s, mask) for s in cases for mask in [0] + [1 << i for i in range(n)]
        ]
        cache = {}

        for cap in (20, None):
            result = solve_availability_robust(cases, 10, cap, max_blocked=1, time_limit=300)
            reference = solve_frontier_master(
                full, sizes, 10, cap, time_limit=args.reference_time, frontier_cache=cache
            )
            assert result["status"] in ("OPTIMAL", "INFEASIBLE")
            if reference["status"] in ("OPTIMAL", "INFEASIBLE"):
                assert result["status"] == reference["status"]
            checks = []
            if result["status"] == "OPTIMAL":
                assert result["cost_lower"] == result["cost_upper"]
                if reference["status"] in ("OPTIMAL", "FEASIBLE"):
                    assert (
                        reference["cost_lower"] <= result["cost_upper"] <= reference["cost_upper"]
                    )
                for s in full:
                    recourse = evaluate_policy(s, result["policy"], 10, cap, time_limit=30)
                    assert (
                        recourse["status"] == "OPTIMAL" and recourse["objective"] >= far["target"]
                    )
                    checks.append(recourse)

            rows.append(
                {
                    "group": name,
                    "exposure_cap": cap,
                    "target": far["target"],
                    "n_parcels": n,
                    "full_scenario_count": len(full),
                    "result": result,
                    "whole_packing_reference": reference,
                    "reference_time_limit": args.reference_time,
                    "all_scenario_recourse": checks,
                }
            )
            print(name, cap, "joint", result["status"], result.get("cost_upper"), flush=True)

    write_json(OUT / "results.json", {"protocol": protocol, "rows": rows})


if __name__ == "__main__":
    main()
