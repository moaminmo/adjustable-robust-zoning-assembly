"""Exhaustive-policy DP verification of all 176 original frontier cells (Table 8, Fig. 8)."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from verify_resilience import IndependentFrame

OUT = ROOT / "results" / "resilient_frontier_v1"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    start = time.perf_counter()
    evidence = read(OUT / "results.json")
    protocol = evidence["protocol"]
    reports = []
    assert evidence["completed_cells"] == evidence["planned_cells"] == 176

    for name in protocol["groups"]:
        frame = IndependentFrame(name)
        stock = sum(sum(a["observed_units"]) for a in frame.data["inputs"])
        all_cases = [
            (s, m) for s in (-1, 0, 1, 2, 3, 4) for m in [0] + [1 << i for i in range(frame.n)]
        ]
        policies = sorted(
            product(range(4), repeat=5),
            key=lambda p: (sum((0, 1, 1, 2)[v] for v in p), p),
        )

        for label in protocol["exposure_definitions"]:
            rows = sorted(
                [
                    r
                    for r in evidence["rows"]
                    if r["group"] == name and r["exposure_definition"] == label
                ],
                key=lambda r: r["budget"],
            )
            assert [r["budget"] for r in rows] == protocol["budgets"]
            expected_cap = {
                "absolute20": 20,
                "five_percent_floor": stock * 5 // 100,
                "ten_percent_floor": stock * 10 // 100,
                "uncapped": None,
            }[label]
            assert all(r["exposure_cap"] == expected_cap for r in rows)
            cap = expected_cap

            frequent = Counter(
                (r["worst_event_witness"]["event"][0] - 1, r["worst_event_witness"]["blocked"])
                for r in rows
                if r["worst_event_witness"]
            )
            cases = sorted(all_cases, key=lambda e: (-frequent[e], e))
            best = [0] * 11
            best_policies = [(0,) * 5 for _ in best]
            audit = []
            cache = {}

            def eval_event(policy, event):
                key = (policy, event)
                if key not in cache:
                    cache[key] = frame.evaluate(policy, event[0], event[1], cap)
                return cache[key]

            for policy in policies:
                cost = sum((0, 1, 1, 2)[v] for v in policy)
                incumbent = best[cost]
                running = None
                last_event = None
                count = 0
                for count, last_event in enumerate(cases, 1):
                    v = eval_event(policy, last_event)
                    running = v if running is None else min(running, v)
                    if running <= incumbent:
                        break
                complete = count == len(cases)
                if complete:
                    for b in range(cost, 11):
                        if running > best[b]:
                            best[b] = running
                            best_policies[b] = policy
                audit.append(
                    {
                        "policy": policy,
                        "cost": cost,
                        "events_checked": count,
                        "upper": running,
                        "incumbent": incumbent,
                        "complete": complete,
                        "last_event": last_event,
                    }
                )

            checked = []
            for row in rows:
                result = row["result"]
                b = row["budget"]
                policy = tuple(result["policy"])
                assert result["capacity_lower"] <= best[b] <= result["capacity_upper"]
                assert sum((0, 1, 1, 2)[v] for v in policy) <= b
                values = [eval_event(policy, e) for e in all_cases]
                assert min(values) == result["capacity_lower"]
                assert values == result["full_policy_check"]["values"]
                if result["status"] == "OPTIMAL":
                    assert result["capacity_lower"] == result["capacity_upper"] == best[b]
                witness = row["worst_event_witness"]
                assert (
                    frame.witness(
                        witness["selected"],
                        policy,
                        witness["event"][0] - 1,
                        witness["blocked"],
                        cap,
                    )
                    == witness["gain"]
                    == best[b]
                )
                checked.append(
                    {
                        "budget": b,
                        "maximum_guaranteed_units": best[b],
                        "policy": policy,
                        "all_events_recomputed": len(values),
                        "status": "PASS",
                    }
                )

            if label in ("absolute20", "uncapped"):
                old = next(
                    r
                    for r in read(ROOT / "results" / "joint_resilience_v1" / "results.json")["rows"]
                    if r["group"] == name and r["exposure_cap"] == cap
                )
                feasible = next((b for b, v in enumerate(best) if v >= old["target"]), None)
                if old["result"]["status"] == "INFEASIBLE":
                    assert feasible is None
                else:
                    assert feasible == old["result"]["cost_upper"]

            cert_name = f"{name}_{label}_policies.json"
            write(
                OUT / "certificates" / cert_name,
                {
                    "rule": "Running minimum bounds worst-case capacity from above; incumbent attains lower bound",
                    "policy_audit": audit,
                },
            )
            reports.append(
                {
                    "group": name,
                    "exposure_definition": label,
                    "exposure_cap": cap,
                    "policies_enumerated": len(audit),
                    "recourse_evaluations": len(cache),
                    "cells": checked,
                    "policy_certificate_file": cert_name,
                }
            )
            print(name, label, "exhaustive-policy PASS", best, flush=True)

    write(
        OUT / "verification.json",
        {
            "status": "PASS",
            "cells_checked": sum(len(r["cells"]) for r in reports),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "seconds": time.perf_counter() - start,
            "method": "All 1,024 policies per cap via local packing DP and resource convolution",
            "reports": reports,
            "evidence_sha256": sha(OUT / "results.json"),
            "source_sha256": {
                str(p.relative_to(ROOT).as_posix()): sha(p)
                for p in (
                    Path(__file__),
                    ROOT / "scripts" / "verify_resilience.py",
                    ROOT / "src" / "geopolicy" / "local_frontiers.py",
                )
            },
        },
    )
    print("All 176 cells verified in", round(time.perf_counter() - start, 2), "s", flush=True)


if __name__ == "__main__":
    main()
