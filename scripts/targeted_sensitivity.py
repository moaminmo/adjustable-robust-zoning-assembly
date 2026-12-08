"""Targeted one-factor-at-a-time structural sensitivity analysis (Table 10)."""

from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from geopolicy.optimization import Candidate, Instance
from geopolicy.resilient_frontier import enumerate_capacity_frontier, solve_capacity
from geopolicy.robust_policy import Scenario
from geopolicy.scenario_cache import PrefixRecourseBank
from geopolicy.topology import vertices
import robust_capacity_study as builder
from shapely import from_wkt

OUT = ROOT / "results" / "targeted_sensitivity_v1"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def cases(data: dict, stress_area: int, coordination: int, costs: tuple[int, ...], k: int):
    """Reconstruct dwelling-size scenarios directly from saved geometries and PLUTO attributes."""
    attrs = []
    stock = []
    for area in data["inputs"]:
        raw = {
            str(f["properties"]["bbl"]): f["properties"]["pluto"]
            for f in read(ROOT / area["case"]["path"])["features"]
        }
        attrs.append(
            [
                (Decimal(str(from_wkt(w).area)), Decimal(str(raw[b]["residfar"])))
                for b, w in zip(area["ids"], area["geometries_wkt"])
            ]
        )
        stock.extend(area["observed_units"])

    scenarios = []
    for stress in (-1, 0, 1, 2, 3, 4):
        cs = []
        exposure = {}
        for g in data["geometry_columns"]:
            ids = list(vertices(g["mask"]))
            if len(ids) > k:
                continue
            a = g["area"]
            size = stress_area if a == stress else 80
            for r in (g["clearance"] * 2, g["clearance"] * 2 + 1):
                far_area = sum((attrs[a][i][0] * (attrs[a][i][1] + r % 2) for i in ids), Decimal(0))
                gross = min(
                    g["footprint"] * (9 if r % 2 else 6),
                    int(far_area.to_integral_value(rounding=ROUND_FLOOR)),
                )
                gain = max(0, gross * 4 // (5 * size) - g["exposed_units"])
                if gain:
                    cid = f"{a}:{g['mask']}:{r}"
                    cs.append(Candidate(cid, g["parcels"], a, r, gain, len(ids) - 1))
                    exposure[cid] = g["exposed_units"]
        ins = Instance(
            data["n_parcels"],
            (costs,) * 5,
            tuple(cs),
            sum(max(costs) for _ in range(5)),
            coordination,
        )
        scenarios.append(
            Scenario("nominal" if stress < 0 else f"stress_{stress}", ins, exposure, 0)
        )
    return scenarios, stock


def main() -> None:
    start = time.perf_counter()
    variants = [
        {"name": "reference"},
        {"name": "Q5", "q": 5},
        {"name": "Q15", "q": 15},
        {"name": "K2", "k": 2},
        {"name": "K6", "k": 6},
        {"name": "n15", "n": 15},
        {"name": "dwelling90", "dwelling": 90},
        {"name": "dwelling110", "dwelling": 110},
        {"name": "no_unavailable", "blocked": 0},
        {"name": "two_unavailable", "blocked": 2},
        {"name": "FAR_weight2", "costs": [0, 2, 1, 3]},
        {"name": "clearance_weight2", "costs": [0, 1, 2, 3]},
    ]
    protocol = {
        "version": "targeted_sensitivity_v1",
        "role": "One-factor-at-a-time structural sensitivity analysis on Small-lot and Mid-lot cohorts",
        "groups": ["relative_small", "relative_middle"],
        "variants": variants,
        "exposure_cap": 20,
        "target_rule": "Retain fixed baseline targets 160 and 107 across sensitivity perturbations",
        "budgets": "B = 10, plus complete-menu B = 15 under alternative credit weights",
    }
    write(OUT / "protocol.json", protocol)

    rows = []
    p = read(ROOT / "configs" / "robust_capacity_v2.json")
    for name in protocol["groups"]:
        group = next(g for g in p["groups"] if g["name"] == name)
        baseline = read(ROOT / "results" / "robust_capacity_v2" / name / "catalogue.json")
        for v in variants:
            data = baseline
            q = v.get("q", 10)
            k = v.get("k", 4)
            n = v.get("n", 10)
            if k > 4 or n > 10:
                pp = {**p, "max_assembly": k, "max_parcels": n}
                builder.OUT = OUT / "catalogues" / v["name"]
                data = builder.catalogue(group, pp)

            costs = tuple(v.get("costs", [0, 1, 1, 2]))
            scenarios, stock = cases(data, v.get("dwelling", 100), q, costs, k)
            b = v.get("blocked", 1)
            masks = [0] + [1 << i for i in range(data["n_parcels"])] if b else [0]
            if b == 2:
                masks.extend(
                    (1 << i) | (1 << j) for i, j in combinations(range(data["n_parcels"]), 2)
                )
            bank = PrefixRecourseBank(
                scenarios, [len(a["ids"]) for a in data["inputs"]], stock, q, blocked_masks=masks
            )
            budgets = [10] if max(costs) == 2 else [10, 15]
            results = []
            for budget in budgets:
                hint = (3,) * 5 if budget >= sum(costs[3] for _ in range(5)) else None
                result = solve_capacity(bank, budget, 20, time_limit=180, initial_policy=hint)
                priority = [tuple(e) for e in result["active_events"]]
                if result["full_policy_check"]:
                    priority.insert(0, tuple(result["full_policy_check"]["worst_event"]))
                rank = {e: i for i, e in enumerate(dict.fromkeys(priority))}
                bank.events = tuple(sorted(bank.events, key=lambda e: (rank.get(e, len(rank)), e)))
                cert = enumerate_capacity_frontier(bank, 20, [budget])
                exact = cert["frontier"][budget]["capacity"]
                assert result["capacity_lower"] <= exact <= result["capacity_upper"]
                proof = bank.worst(cert["frontier"][budget]["policy"], 20)
                assert proof["capacity"] == exact
                if result["status"] == "OPTIMAL":
                    assert result["capacity_lower"] == result["capacity_upper"] == exact

                cert_name = f"{name}_{v['name']}_B{budget}.json"
                write(OUT / "certificates" / cert_name, cert)
                results.append(
                    {
                        "budget": budget,
                        "capacity": exact,
                        "policy": cert["frontier"][budget]["policy"],
                        "master": result,
                        "enumeration_certificate": cert_name,
                        "full_event_check": proof,
                        "status": "EXHAUSTIVELY_CERTIFIED",
                    }
                )

            rows.append(
                {
                    "group": name,
                    "variant": v["name"],
                    "parcels": data["n_parcels"],
                    "total_stock": sum(stock),
                    "q": q,
                    "k": k,
                    "max_parcels": n,
                    "blocked_budget": b,
                    "stressed_dwelling_area": v.get("dwelling", 100),
                    "costs": costs,
                    "events": len(bank.events),
                    "results": results,
                }
            )
            write(
                OUT / "results.json",
                {
                    "protocol": protocol,
                    "rows": rows,
                    "seconds": time.perf_counter() - start,
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            print(name, v["name"], [(r["budget"], r["capacity"]) for r in results], flush=True)


if __name__ == "__main__":
    main()
