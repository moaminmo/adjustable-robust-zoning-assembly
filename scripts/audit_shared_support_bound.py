"""Apply Proposition 2 graph-agnostic support bounds to both Tier 2 solvers."""

import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_lazy_real import load_case
from geopolicy.column_generation import ImplicitCatalogue
from geopolicy.completion import PricingArea
from geopolicy.corner_geometry import CornerRectangleOracle
from geopolicy.data import write_json
from geopolicy.geometry import PlacementRules
from geopolicy.support_bounds import support_bound


def main() -> None:
    audit = json.loads(
        (ROOT / "results" / "implicit_pricing_v6" / "validation" / "audit.json").read_text(
            encoding="utf-8"
        )
    )
    p = audit["protocol"]
    rows = []

    for case in audit["instances"]:
        if case["scenario"]["k"] != 6:
            continue
        areas = []
        for record in case["areas"]:
            ids, geoms, adj, source = load_case(
                record["case"], {**p, "max_parcels": case["scenario"]["cap"]}
            )
            assert (
                ids == record["ids"]
                and source["source_sha256"] == record["source"]["source_sha256"]
            )
            areas.append(
                PricingArea(
                    record["case"]["key"],
                    adj,
                    CornerRectangleOracle(
                        geoms,
                        tuple(p["clearances_m"]),
                        PlacementRules(**case["scenario"]["templates"]),
                    ),
                )
            )
        for method, runs in case["runs"].items():
            for repeat, run in enumerate(runs):
                start = perf_counter()
                cat = ImplicitCatalogue(
                    areas, 6, case["policy_budget"], case["coordination_budget"]
                )
                cat.scores = run["exact_scores"]
                cert = support_bound(cat)
                assert cert is not None

                dp = {0: 0}
                for options in cert["area_tables"]:
                    next_dp = {}
                    for spent, v in dp.items():
                        for option in options:
                            cost = spent + option["cost"]
                            if cost <= case["policy_budget"]:
                                next_dp[cost] = max(
                                    next_dp.get(cost, -1), v + sum(option["charges"])
                                )
                    dp = next_dp

                bound = min(run["upper_bound"], cert["upper_bound"])
                assert bound >= run["objective"]
                rows.append(
                    {
                        "city": case["city"],
                        "method": method,
                        "repeat": repeat,
                        "objective": run["objective"],
                        "original_upper": run["upper_bound"],
                        "mass_policy_upper": max(dp.values()),
                        "coordination_support_upper": cert["upper_bound"],
                        "enhanced_upper": bound,
                        "gap": (bound - run["objective"]) / bound,
                        "postprocessing_seconds": perf_counter() - start,
                    }
                )

    write_json(
        ROOT / "results" / "final_certification" / "shared_support_audit.json", {"rows": rows}
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
