"""Exhaustive-policy DP verification for Table 6 (single and joint stress regimes)."""

import argparse
from dataclasses import replace
from decimal import Decimal, ROUND_FLOOR
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geopolicy.data import write_json
from geopolicy.local_frontiers import packing_frontier
from geopolicy.optimization import Candidate
from shapely import from_wkt


class IndependentFrame:
    """Reconstructs scenario candidates directly from saved geometries and PLUTO GeoJSON attributes."""

    def __init__(self, name: str):
        prefix = ROOT / "results" / "robust_capacity_v2" / name
        assert (
            json.loads((prefix / "verification.json").read_text(encoding="utf-8"))["result"]
            == "PASS"
        )
        self.data = json.loads((prefix / "catalogue.json").read_text(encoding="utf-8"))
        far = json.loads((prefix / "attribute_far_sensitivity.json").read_text(encoding="utf-8"))
        self.target = far["target"]
        self.n = self.data["n_parcels"]
        self.sizes = []
        self.offsets = []
        self.attrs = []
        self.cache = {}
        self.frame = {}
        saved = {r["id"]: r for r in far["attributes"]}

        for area in self.data["inputs"]:
            self.sizes.append(len(area["ids"]))
            self.offsets.append(area["offset"])
            props = {
                f["properties"]["bbl"]: f["properties"]["pluto"]
                for f in json.loads((ROOT / area["case"]["path"]).read_text(encoding="utf-8"))[
                    "features"
                ]
            }
            attrs = []
            for i, wkt, stock in zip(area["ids"], area["geometries_wkt"], area["observed_units"]):
                a = Decimal(str(from_wkt(wkt).area))
                f = Decimal(str(props[i]["residfar"]))
                assert a == Decimal(saved[i]["area_sqm"]) and f == Decimal(saved[i]["residfar"])
                assert int(Decimal(str(props[i]["unitsres"]))) == stock
                attrs.append((a, f, stock))
            self.attrs.append(attrs)

        for stress in (-1, 0, 1, 2, 3, 4):
            cs = {}
            exposure = {}
            for g in self.data["geometry_columns"]:
                a = g["area"]
                mask = g["mask"]
                indices = [i for i in range(self.sizes[a]) if mask & (1 << i)]
                stock = sum(self.attrs[a][i][2] for i in indices)
                assert stock == g["exposed_units"]
                for p in (g["clearance"] * 2, g["clearance"] * 2 + 1):
                    far_area = sum(
                        self.attrs[a][i][0] * (self.attrs[a][i][1] + p % 2) for i in indices
                    )
                    gross = min(
                        g["footprint"] * (9 if p % 2 else 6),
                        int(far_area.to_integral_value(rounding=ROUND_FLOOR)),
                    )
                    gain = max(0, gross * 4 // (5 * (100 if a == stress else 80)) - stock)
                    if gain:
                        cid = f"{a}:{mask}:{p}"
                        cs[cid] = Candidate(
                            cid, mask << self.offsets[a], a, p, gain, len(indices) - 1
                        )
                        exposure[cid] = stock
            self.frame[stress] = (cs, exposure)

    def options(self, a: int, p: int, stress: int, blocked: int):
        local_blocked = (blocked >> self.offsets[a]) & ((1 << self.sizes[a]) - 1)
        key = (a, p, a == stress, local_blocked)
        if key not in self.cache:
            cs, stock = self.frame[stress]
            candidates = tuple(
                replace(c, parcels=c.parcels >> self.offsets[a])
                for c in cs.values()
                if c.area == a and c.policy == p and not (c.parcels & blocked)
            )
            self.cache[key] = packing_frontier(candidates, stock, self.sizes[a], 10)
        return self.cache[key]

    def evaluate(self, policy, stress: int, blocked: int, cap: int | None) -> int:
        states = {(0, 0): 0}
        for a, p in enumerate(policy):
            nxt = {}
            for (q, d), gain in states.items():
                for option in self.options(a, p, stress, blocked):
                    q2 = q + option["coordination"]
                    d2 = 0 if cap is None else d + option["exposed_units"]
                    if q2 <= 10 and (cap is None or d2 <= cap):
                        key = (q2, d2)
                        nxt[key] = max(nxt.get(key, -1), gain + option["gain"])
            states = nxt
        return max(states.values())

    def witness(self, ids, policy, stress: int, blocked: int, cap: int | None) -> int:
        cs, stock = self.frame[stress]
        used = gain = q = d = 0
        assert len(set(ids)) == len(ids)
        for cid in ids:
            c = cs[cid]
            assert not (c.parcels & (used | blocked)) and policy[c.area] == c.policy
            used |= c.parcels
            gain += c.gain
            q += c.coordination
            d += stock[cid]
        assert q <= 10 and (cap is None or d <= cap)
        return gain

    def unrestricted(self, stress: int, blocked: int, cap: int | None) -> int:
        """Maximum recourse capacity allowing scenario-specific area reforms."""
        states = {(0, 0): 0}
        for a in range(5):
            options = [v for p in range(4) for v in self.options(a, p, stress, blocked)]
            nxt = {}
            for (q, d), gain in states.items():
                for option in options:
                    q2 = q + option["coordination"]
                    d2 = 0 if cap is None else d + option["exposed_units"]
                    if q2 <= 10 and (cap is None or d2 <= cap):
                        key = (q2, d2)
                        nxt[key] = max(nxt.get(key, -1), gain + option["gain"])
            states = nxt
        return max(states.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--joint", action="store_true")
    args = parser.parse_args()

    out = ROOT / ("results/joint_resilience_v1" if args.joint else "results/availability_v1")
    evidence = json.loads((out / "results.json").read_text(encoding="utf-8"))
    frames = {}
    rows = []

    for row in evidence["rows"]:
        name = row["group"]
        frame = frames.get(name)
        if frame is None:
            frame = frames[name] = IndependentFrame(name)
        cap = row["exposure_cap"]
        result = row["result"] if args.joint else row["availability_robust"]
        stresses = (-1, 0, 1, 2, 3, 4) if args.joint else (-1,)
        cases = [(s, m) for s in stresses for m in [0] + [1 << i for i in range(frame.n)]]
        policies = sorted(
            product(range(4), repeat=5),
            key=lambda p: (sum((0, 1, 1, 2)[v] for v in p), p),
        )
        checked = 0
        best = None
        for policy in policies:
            checked += 1
            if all(frame.evaluate(policy, s, m, cap) >= frame.target for s, m in cases):
                best = sum((0, 1, 1, 2)[v] for v in policy)
                break

        if best is None:
            assert result["status"] == "INFEASIBLE"
        else:
            assert (
                result["status"] == "OPTIMAL"
                and best == result["cost_lower"] == result["cost_upper"]
            )

        checks = row["all_scenario_recourse"] if args.joint else row["all_single_parcel_recourse"]
        if best is not None:
            assert len(checks) == len(cases)
            for recourse, (stress, blocked) in zip(checks, cases):
                value = frame.evaluate(result["policy"], stress, blocked, cap)
                assert value == recourse["objective"] >= frame.target
                assert (
                    frame.witness(
                        recourse["witnesses"][0]["selected"], result["policy"], stress, blocked, cap
                    )
                    == value
                )

        attack_checked = False
        if not args.joint:
            attack = row["nominal_minimum_blocking_set"]
            assert attack["status"] == "OPTIMAL"
            policy = row["nominal"]["policy"]
            blocked = attack["blocked"]
            upper = frame.evaluate(policy, -1, blocked, cap)
            assert upper < frame.target and upper == attack["recourse"]["objective"]

            from ortools.sat.python import cp_model

            model = cp_model.CpModel()
            z = [model.NewBoolVar(f"z_{i}") for i in range(frame.n)]
            cs = frame.frame[-1][0]
            for k, packing in enumerate(attack["cuts"]):
                h = frame.witness(packing, policy, -1, 0, cap)
                assert h >= frame.target
                loss = []
                for j, cid in enumerate(packing):
                    c = cs[cid]
                    y = model.NewBoolVar(f"d_{k}_{j}")
                    incident = [z[i] for i in range(frame.n) if c.parcels & (1 << i)]
                    for zi in incident:
                        model.Add(y >= zi)
                    model.Add(y <= sum(incident))
                    loss.append(c.gain * y)
                model.Add(sum(loss) >= h - frame.target + 1)

            model.Minimize(sum(z))
            solver = cp_model.CpSolver()
            solver.parameters.num_search_workers = 1
            solver.parameters.max_time_in_seconds = 120
            assert solver.Solve(model) == cp_model.OPTIMAL
            assert (
                round(solver.ObjectiveValue())
                == blocked.bit_count()
                == attack["minimum_lower"]
                == attack["minimum_upper"]
            )
            attack_checked = True

        obstruction = None
        if best is None:
            for stress, blocked in cases:
                maximum = frame.unrestricted(stress, blocked, cap)
                if maximum < frame.target:
                    ids = [i for a in frame.data["inputs"] for i in a["ids"]]
                    obstruction = {
                        "stressed_area": stress,
                        "blocked": blocked,
                        "unavailable_ids": [ids[i] for i in range(frame.n) if blocked & (1 << i)],
                        "maximum_even_with_scenario_specific_policy": maximum,
                        "target": frame.target,
                    }
                    break

        rows.append(
            {
                "group": name,
                "exposure_cap": cap,
                "status": result["status"],
                "minimum_cost": best,
                "policies_enumerated": checked,
                "obstruction": obstruction,
                "recourse_values_recomputed": len(checks),
                "minimum_blocking_certificate_checked": attack_checked,
            }
        )
        print(name, cap, "DP verified:", best, "policies checked:", checked, flush=True)

    write_json(
        out / "verification.json",
        {
            "result": "PASS",
            "method": "exhaustive policy enumeration and exact local packing/resource DP",
            "rows": rows,
            "verification_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "evidence_sha256": hashlib.sha256((out / "results.json").read_bytes()).hexdigest(),
        },
    )


if __name__ == "__main__":
    main()
