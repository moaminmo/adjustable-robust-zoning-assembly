"""Out-of-sample Holdout cohort capacity frontiers and public/service screens (Table 2, Fig. 9)."""

from decimal import Decimal
import hashlib
import json
from math import ceil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from attribute_far_sensitivity import make_cases
from audit_regulatory_applicability import flags
from geopolicy.data import write_json
from geopolicy.resilient_frontier import RecourseBank, solve_capacity
from geopolicy.robust_policy import evaluate_policy
import robust_capacity_study as catalogue_builder
from shapely import from_wkt

OUT = ROOT / "results" / "policy_holdout_v1"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    selection = read(ROOT / "configs" / "policy_holdout_v1.json")
    manifest = read(ROOT / "data" / "manifests" / "policy_holdout_v1.json")
    assert manifest["selection_sha256"] == sha(ROOT / "configs" / "policy_holdout_v1.json")
    for source in manifest["sources"]:
        assert sha(ROOT / "data" / "raw" / "policy_holdout_v1" / source["file"]) == source["sha256"]

    p = read(ROOT / "configs" / "robust_capacity_v2.json")
    catalogue_builder.OUT = OUT
    result_path = OUT / "results.json"
    rows = read(result_path)["rows"] if result_path.exists() else []
    done = {(r["group"], r["mode"], r["exposure_definition"], r["budget"]): r for r in rows}

    for name in ("relative_small", "relative_middle", "relative_large"):
        group = {"name": name, "cases": [c for c in selection["cases"] if c["stratum"] == name]}
        data = catalogue_builder.catalogue(group, p)
        attributes = []
        stock = []
        parcel_rows = []
        for area in data["inputs"]:
            props = {
                f["properties"]["bbl"]: f["properties"]["pluto"]
                for f in read(ROOT / area["case"]["path"])["features"]
            }
            local = []
            for bbl, wkt, units in zip(area["ids"], area["geometries_wkt"], area["observed_units"]):
                far = Decimal(str(props[bbl].get("residfar")))
                if not far.is_finite() or far < 0:
                    raise ValueError(f"invalid FAR on parcel {bbl}")
                local.append((Decimal(str(from_wkt(wkt).area)), far))
                stock.append(units)
                parcel_rows.append({"bbl": bbl, "flags": flags(props[bbl])})
            attributes.append(local)

        base = make_cases(data, attributes, 0, 0)[0]
        nominal = evaluate_policy(base, (0,) * 5, 10, time_limit=120)
        assert nominal["status"] == "OPTIMAL"
        target = nominal["objective"] + max(1, ceil(nominal["objective"] * 0.25))
        cases = make_cases(data, attributes, target, 1)
        n = data["n_parcels"]
        sizes = [len(a["ids"]) for a in data["inputs"]]
        write_json(
            OUT / name / "attributes.json",
            {
                "attributes": [[[str(a), str(f)] for a, f in local] for local in attributes],
                "stock": stock,
                "parcels": parcel_rows,
                "nominal_baseline": nominal,
                "target": target,
            },
        )

        for mode in selection["analysis"]["modes"]:
            permanent = (
                0
                if mode == "conditional_baseline"
                else sum(
                    1 << i
                    for i, v in enumerate(parcel_rows)
                    if set(v["flags"]) & {"public_ownership_code", "public_service_land_use"}
                )
            )
            masks = tuple(dict.fromkeys([permanent] + [permanent | (1 << i) for i in range(n)]))
            bank = RecourseBank(cases, sizes, stock, 10, blocked_masks=masks)
            for label in selection["analysis"]["exposure_definitions"]:
                cap = 20 if label == "absolute20" else sum(stock) // 10
                hint = None
                seeds = None
                for budget in selection["analysis"]["budgets"]:
                    key = (name, mode, label, budget)
                    if key in done:
                        hint = done[key]["result"]["policy"]
                        seeds = [tuple(e) for e in done[key]["result"]["active_events"]]
                        continue
                    result = solve_capacity(
                        bank, budget, cap, time_limit=60, initial_policy=hint, seed_events=seeds
                    )
                    hint = result["policy"]
                    seeds = [tuple(e) for e in result["active_events"]]
                    row = {
                        "group": name,
                        "mode": mode,
                        "exposure_definition": label,
                        "exposure_cap": cap,
                        "budget": budget,
                        "target": target,
                        "parcels": n,
                        "total_existing_stock": sum(stock),
                        "permanent_excluded": permanent.bit_count(),
                        "permanent_mask": permanent,
                        "result": result,
                    }
                    if result["full_policy_check"]:
                        worst_event = tuple(result["full_policy_check"]["worst_event"])
                        row["worst_event_witness"] = bank.recourse(
                            hint, worst_event, cap, witness=True
                        )
                    rows.append(row)
                    done[key] = row
                    write_json(
                        result_path,
                        {
                            "role": selection["design_scope"],
                            "legal_capacity_certified": False,
                            "rows": rows,
                            "completed_cells": len(rows),
                            "planned_cells": 132,
                        },
                    )
                    print(
                        name,
                        mode,
                        label,
                        budget,
                        result["status"],
                        result["capacity_lower"],
                        result["capacity_upper"],
                        flush=True,
                    )


if __name__ == "__main__":
    main()
