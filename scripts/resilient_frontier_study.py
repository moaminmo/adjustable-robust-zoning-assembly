"""Certified joint-stress budget-capacity frontiers for original NYC cohorts (Table 8, Fig. 8)."""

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
from geopolicy.data import write_json
from geopolicy.resilient_frontier import RecourseBank, solve_capacity

OUT = ROOT / "results" / "resilient_frontier_v1"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_bank(name: str):
    prefix = ROOT / "results" / "robust_capacity_v2" / name
    data = read(prefix / "catalogue.json")
    far = read(prefix / "attribute_far_sensitivity.json")
    by_id = {r["id"]: r for r in far["attributes"]}
    attributes = [
        [(Decimal(by_id[i]["area_sqm"]), Decimal(by_id[i]["residfar"])) for i in a["ids"]]
        for a in data["inputs"]
    ]
    scenarios = make_cases(data, attributes, far["target"], 1)
    stock = [v for a in data["inputs"] for v in a["observed_units"]]
    return RecourseBank(scenarios, [len(a["ids"]) for a in data["inputs"]], stock, 10), data, far


def cap_values(total: int) -> dict:
    return {
        "absolute20": 20,
        "five_percent_floor": total * 5 // 100,
        "ten_percent_floor": total * 10 // 100,
        "uncapped": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+")
    args = parser.parse_args()

    protocol = read(ROOT / "configs" / "resilient_frontier_v1.json")
    selected = args.groups or protocol["groups"]
    if set(selected) - set(protocol["groups"]):
        raise ValueError("unregistered group")

    rows = read(OUT / "results.json")["rows"] if (OUT / "results.json").exists() else []
    done = {(r["group"], r["exposure_definition"], r["budget"]): r for r in rows}

    for name in selected:
        bank, data, far = load_bank(name)
        ids = [i for a in data["inputs"] for i in a["ids"]]
        for label in protocol["exposure_definitions"]:
            cap = cap_values(sum(bank.stock))[label]
            hint = None
            seeds = None
            for budget in protocol["budgets"]:
                key = (name, label, budget)
                if key in done:
                    row = done[key]
                    hint = row["result"]["policy"]
                    seeds = [tuple(e) for e in row["result"]["active_events"]]
                    continue

                result = solve_capacity(
                    bank,
                    budget,
                    cap,
                    time_limit=protocol["per_cell_seconds"],
                    initial_policy=hint,
                    seed_events=seeds,
                )
                hint = result["policy"]
                seeds = [tuple(e) for e in result["active_events"]]
                if result["full_policy_check"] is not None:
                    assert min(result["full_policy_check"]["values"]) == result["capacity_lower"]
                    event = tuple(result["full_policy_check"]["worst_event"])
                    witness = bank.recourse(hint, event, cap, witness=True)
                    witness["unavailable_ids"] = [
                        ids[i] for i in range(len(ids)) if event[1] & (1 << i)
                    ]
                else:
                    witness = None

                row = {
                    "group": name,
                    "exposure_definition": label,
                    "exposure_cap": cap,
                    "budget": budget,
                    "parcels": bank.first.n_parcels,
                    "total_existing_stock": sum(bank.stock),
                    "prior_target": far["target"],
                    "scenario_count": len(bank.events),
                    "result": result,
                    "worst_event_witness": witness,
                }
                rows.append(row)
                done[key] = row
                write_json(
                    OUT / "results.json",
                    {
                        "protocol": protocol,
                        "rows": rows,
                        "completed_cells": len(rows),
                        "planned_cells": (
                            len(protocol["groups"])
                            * len(protocol["exposure_definitions"])
                            * len(protocol["budgets"])
                        ),
                    },
                )
                print(
                    name,
                    label,
                    budget,
                    result["status"],
                    result["capacity_lower"],
                    result["capacity_upper"],
                    round(result["seconds"], 3),
                    flush=True,
                )


if __name__ == "__main__":
    main()
