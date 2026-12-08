"""Attribute-informed FAR and existing-stock scenario generation."""

from decimal import Decimal, ROUND_FLOOR
from itertools import combinations
import json
from math import ceil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geopolicy.data import write_json
from geopolicy.local_frontiers import solve_frontier_master
from geopolicy.optimization import Candidate, Instance
from geopolicy.robust_policy import Scenario, evaluate_policy, solve_robust_inverse
from geopolicy.topology import vertices
from shapely import from_wkt

OUT = ROOT / "results" / "robust_capacity_v2"


def make_cases(data: dict, attributes, target: int, gamma: int) -> list[Scenario]:
    """Build compound scenarios with parcel-specific PLUTO FAR and up to ``gamma`` stressed areas."""
    n_areas = len(data["inputs"])
    cases = []
    for count in range(gamma + 1):
        for stressed in combinations(range(n_areas), count):
            cs = []
            exposure = {}
            for row in data["geometry_columns"]:
                a = row["area"]
                size = 100 if a in stressed else 80
                indices = list(vertices(row["mask"]))
                for r in (row["clearance"] * 2, row["clearance"] * 2 + 1):
                    far_area = sum(
                        (
                            attributes[a][i][0] * (attributes[a][i][1] + Decimal(r % 2))
                            for i in indices
                        ),
                        Decimal(0),
                    )
                    gross_area = min(
                        row["footprint"] * (9 if r % 2 else 6),
                        int(far_area.to_integral_value(rounding=ROUND_FLOOR)),
                    )
                    gain = max(0, gross_area * 800 // (1000 * size) - row["exposed_units"])
                    if gain:
                        cid = f"{a}:{row['mask']}:{r}"
                        cs.append(Candidate(cid, row["parcels"], a, r, gain, len(indices) - 1))
                        exposure[cid] = row["exposed_units"]
            name = "nominal" if not stressed else "stress_" + "_".join(map(str, stressed))
            ins = Instance(
                data["n_parcels"],
                ((0, 1, 1, 2),) * n_areas,
                tuple(cs),
                2 * n_areas,
                10,
            )
            cases.append(Scenario(name, ins, exposure, target))
    return cases


def main() -> None:
    p = json.loads((ROOT / "configs" / "robust_capacity_v2.json").read_text(encoding="utf-8"))
    protocol = json.loads(
        (ROOT / "configs" / "attribute_far_sensitivity_v1.json").read_text(encoding="utf-8")
    )
    for group in p["groups"]:
        name = group["name"]
        data = json.loads((OUT / name / "catalogue.json").read_text(encoding="utf-8"))
        attributes = []
        attribute_rows = []
        for record in data["inputs"]:
            props = {
                f["properties"]["bbl"]: f["properties"]
                for f in json.loads((ROOT / record["case"]["path"]).read_text(encoding="utf-8"))[
                    "features"
                ]
            }
            local = []
            for id_, wkt in zip(record["ids"], record["geometries_wkt"]):
                far = Decimal(str(props[id_]["pluto"].get("residfar")))
                assert far.is_finite() and far >= 0
                area = Decimal(str(from_wkt(wkt).area))
                local.append((area, far))
                attribute_rows.append(
                    {
                        "id": id_,
                        "area_sqm": str(area),
                        "residfar": str(far),
                        "zonedist1": props[id_]["pluto"].get("zonedist1"),
                    }
                )
            attributes.append(local)

        baseline = evaluate_policy(
            make_cases(data, attributes, 0, 0)[0],
            (0,) * len(attributes),
            10,
            time_limit=120,
        )
        assert baseline["status"] == "OPTIMAL"
        target = baseline["objective"] + max(1, ceil(0.25 * baseline["objective"]))
        rows = []
        cache = {}
        sizes = [len(r["ids"]) for r in data["inputs"]]

        for cap in (20, None):
            for gamma in (0, 1, 2):
                cases = make_cases(data, attributes, target, gamma)
                result = solve_robust_inverse(cases, 10, cap, time_limit=120)
                reference = solve_frontier_master(cases, sizes, 10, cap, frontier_cache=cache)
                assert result["status"] == reference["status"] in ("OPTIMAL", "INFEASIBLE")
                if result["status"] == "OPTIMAL":
                    assert (
                        result["cost_lower"]
                        == result["cost_upper"]
                        == reference["cost_lower"]
                        == reference["cost_upper"]
                    )
                rows.append(
                    {
                        "target": target,
                        "exposure_cap": cap,
                        "gamma": gamma,
                        "result": result,
                        "whole_packing_reference": reference,
                    }
                )
                print(
                    name,
                    "attr_far",
                    target,
                    cap,
                    gamma,
                    result["status"],
                    result.get("cost_upper"),
                    flush=True,
                )

        write_json(
            OUT / name / "attribute_far_sensitivity.json",
            {
                "protocol": protocol,
                "baseline": baseline,
                "target": target,
                "attributes": attribute_rows,
                "rows": rows,
            },
        )


if __name__ == "__main__":
    main()
