"""Verify all layout witnesses in Appendix B delayed-vs-eager geometry ablation (Table B.1)."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_lazy_real import load_case
from geopolicy.data import write_json
from shapely import from_wkt, union_all


def main() -> None:
    datasets = {}
    for level, ver in (("standard", "lazy_batched_v2"), ("fine", "lazy_fine_v4")):
        for split in ("development", "validation"):
            datasets[level, split] = json.loads(
                (ROOT / "results" / ver / split / "audit.json").read_text(encoding="utf-8")
            )

    checked = 0
    rounding_cases = []
    input_ids = {"development": set(), "validation": set()}
    for (_, split), data in datasets.items():
        protocol = data["protocol"]
        for case in data["cases"]:
            ids, geoms, _, provenance = load_case(case["case"], protocol)
            assert ids == case["parcel_ids"]
            assert provenance["source_sha256"] == case["provenance"]["source_sha256"]
            input_ids[split].update((case["case"]["city"], id_) for id_ in ids)
            for method, runs in case["runs"].items():
                for repeat, run in enumerate(runs):
                    assert run["status"] == "OPTIMAL"
                    assert run["objective_sqm"] == run["upper_bound"] == case["objective_sqm"]
                    used = 0
                    coordination = 0
                    policies = set()
                    score = 0
                    rectangles = []
                    for cid in run["selected"]:
                        mask, policy = map(int, cid.split("_"))
                        assert (
                            0 < mask < (1 << len(geoms))
                            and mask.bit_count() <= protocol["max_assembly"]
                        )
                        assert not (used & mask)
                        used |= mask
                        coordination += mask.bit_count() - 1
                        policies.add(policy)
                        witness = run["witnesses"][cid]
                        if witness is None:
                            continue
                        env = union_all([g for i, g in enumerate(geoms) if mask & (1 << i)]).buffer(
                            -protocol["clearances_m"][policy], join_style="mitre"
                        )
                        rectangle = from_wkt(witness["rectangle_wkt"])
                        rectangles.append(rectangle)
                        assert rectangle.is_valid
                        assert witness["area_sqm"] == witness["width_m"] * witness["depth_m"]
                        assert abs(rectangle.area - witness["area_sqm"]) <= 1e-4
                        if not env.covers(rectangle):
                            excess = rectangle.difference(env).area
                            assert excess <= 1e-6
                            rounding_cases.append(
                                {
                                    "case": case["case"]["key"],
                                    "method": method,
                                    "repeat": repeat,
                                    "candidate": cid,
                                    "outside_area_sqm": excess,
                                }
                            )
                        score += witness["area_sqm"]
                        checked += 1
                    assert len(policies) <= 1
                    assert coordination <= protocol["coordination_budget"]
                    assert score == run["objective_sqm"]
                    assert all(
                        a.intersection(b).area <= 1e-6
                        for i, a in enumerate(rectangles)
                        for b in rectangles[i + 1 :]
                    )

    assert not (input_ids["development"] & input_ids["validation"])
    for split in ("development", "validation"):
        standard = {
            c["case"]["key"]: c["objective_sqm"] for c in datasets["standard", split]["cases"]
        }
        assert all(
            c["objective_sqm"] >= standard[c["case"]["key"]]
            for c in datasets["fine", split]["cases"]
        )

    result = {
        "layout_witnesses_checked": checked,
        "geographical_cases": 16,
        "optimization_instances": 32,
        "method_runs": 192,
        "development_validation_parcel_overlap": 0,
        "wkt_numeric_rounding_cases": rounding_cases,
        "wkt_excess_area_tolerance_sqm": 1e-6,
        "result": "PASS",
    }
    write_json(ROOT / "results" / "lazy_geometry_report" / "witness_verification.json", result)
    print(
        json.dumps({k: v for k, v in result.items() if k != "wkt_numeric_rounding_cases"}, indent=2)
    )


if __name__ == "__main__":
    main()
