"""Single-factor parcel availability resilience appraisal (Table 6, Availability column)."""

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
from geopolicy.availability import blocked_scenario, minimum_blocking_set, solve_availability_robust
from geopolicy.data import write_json
from geopolicy.local_frontiers import solve_frontier_master
from geopolicy.robust_policy import evaluate_policy

OUT = ROOT / "results" / "availability_v1"


def main() -> None:
    p = json.loads((ROOT / "configs" / "robust_capacity_v2.json").read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / "configs" / "availability_v1.json").read_text(encoding="utf-8"))
    rows = []

    for group in p["groups"]:
        name = group["name"]
        prefix = ROOT / "results" / "robust_capacity_v2" / name
        data = json.loads((prefix / "catalogue.json").read_text(encoding="utf-8"))
        far = json.loads((prefix / "attribute_far_sensitivity.json").read_text(encoding="utf-8"))
        by_id = {r["id"]: r for r in far["attributes"]}
        attrs = [
            [(Decimal(by_id[i]["area_sqm"]), Decimal(by_id[i]["residfar"])) for i in a["ids"]]
            for a in data["inputs"]
        ]
        target = far["target"]
        nominal = make_cases(data, attrs, target, 0)[0]
        n = data["n_parcels"]
        sizes = [len(a["ids"]) for a in data["inputs"]]
        all_single = [blocked_scenario(nominal, mask) for mask in [0] + [1 << i for i in range(n)]]
        cache = {}

        for cap in (20, None):
            baseline = next(
                r["result"] for r in far["rows"] if r["exposure_cap"] == cap and r["gamma"] == 0
            )
            index = (
                minimum_blocking_set(nominal, baseline["policy"], 10, cap, time_limit=120)
                if baseline["status"] == "OPTIMAL"
                else None
            )
            result = solve_availability_robust([nominal], 10, cap, max_blocked=1, time_limit=300)
            reference = solve_frontier_master(all_single, sizes, 10, cap, frontier_cache=cache)
            assert result["status"] in ("OPTIMAL", "INFEASIBLE")
            assert result["status"] == reference["status"]
            checks = []
            if result["status"] == "OPTIMAL":
                assert (
                    result["cost_lower"]
                    == result["cost_upper"]
                    == reference["cost_lower"]
                    == reference["cost_upper"]
                )
                for s in all_single:
                    recourse = evaluate_policy(s, result["policy"], 10, cap, time_limit=30)
                    assert recourse["status"] == "OPTIMAL" and recourse["objective"] >= target
                    checks.append(recourse)

            rows.append(
                {
                    "group": name,
                    "exposure_cap": cap,
                    "target": target,
                    "n_parcels": n,
                    "nominal": baseline,
                    "nominal_minimum_blocking_set": index,
                    "availability_robust": result,
                    "whole_packing_reference": reference,
                    "all_single_parcel_recourse": checks,
                }
            )
            print(
                name,
                target,
                cap,
                "nominal",
                baseline.get("cost_upper"),
                "robust",
                result["status"],
                result.get("cost_upper"),
                "min_blocked",
                None if index is None else index["minimum_upper"],
                flush=True,
            )

    write_json(OUT / "results.json", {"protocol": protocol, "rows": rows})


if __name__ == "__main__":
    main()
