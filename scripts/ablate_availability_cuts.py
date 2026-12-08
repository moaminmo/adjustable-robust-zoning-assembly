"""Paired ablation comparing target-slack cuts (Algorithm 2) vs. union-hitting cuts (Table 7)."""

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
from geopolicy.availability import minimum_blocking_set
from geopolicy.data import write_json


def main() -> None:
    source = ROOT / "results" / "availability_v1" / "results.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    out = ROOT / "results" / "availability_cut_ablation_v1"
    protocol = {
        "cases": "All eight availability_v1 nominal policies with fixed 25%-uplift targets",
        "methods": ["slack", "hitting"],
        "time_limit_seconds": 60,
        "order": "Alternating paired order by row",
        "primary": "Recourse evaluation counts and cardinality intervals",
    }
    rows = []
    for i, row in enumerate(data["rows"]):
        name = row["group"]
        prefix = ROOT / "results" / "robust_capacity_v2" / name
        cat = json.loads((prefix / "catalogue.json").read_text(encoding="utf-8"))
        far = json.loads((prefix / "attribute_far_sensitivity.json").read_text(encoding="utf-8"))
        by_id = {r["id"]: r for r in far["attributes"]}
        attrs = [
            [(Decimal(by_id[j]["area_sqm"]), Decimal(by_id[j]["residfar"])) for j in a["ids"]]
            for a in cat["inputs"]
        ]
        scenario = make_cases(cat, attrs, row["target"], 0)[0]
        runs = {}
        order = ("slack", "hitting") if i % 2 == 0 else ("hitting", "slack")
        for kind in order:
            r = minimum_blocking_set(
                scenario,
                row["nominal"]["policy"],
                10,
                row["exposure_cap"],
                time_limit=60,
                cut_type=kind,
            )
            exact = row["nominal_minimum_blocking_set"]["minimum_upper"]
            assert r["minimum_lower"] <= exact <= r["minimum_upper"]
            if r["status"] == "OPTIMAL":
                assert r["minimum_lower"] == r["minimum_upper"] == exact
            runs[kind] = r
        rows.append({"group": name, "exposure_cap": row["exposure_cap"], "runs": runs})
        print(
            name,
            row["exposure_cap"],
            [(k, v["status"], len(v["iterations"])) for k, v in runs.items()],
            flush=True,
        )
    write_json(out / "results.json", {"protocol": protocol, "rows": rows})


if __name__ == "__main__":
    main()
