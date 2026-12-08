"""Independent complete-universe audit of Tier 2 cold benchmark results (Table 5)."""

import argparse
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

from benchmark_lazy_real import load_case
from geopolicy.corner_geometry import CornerRectangleOracle
from geopolicy.data import write_json
from geopolicy.geometry import PlacementRules
from geopolicy.optimization import Candidate, Instance, _selection_value, solve_cpsat
from geopolicy.topology import connected_sets, vertices
from shapely import from_wkt, union_all
from witness_checks import check_catalogue_membership


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("development", "validation"), default="validation")
    args = parser.parse_args()

    out = ROOT / "results" / "implicit_pricing_v6" / args.split
    audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    p = audit["protocol"]
    score_checks = all_options = witnesses = certificates = master_checks = support_certificates = 0
    input_ids = set()

    for case in audit["instances"]:
        local = []
        offsets = []
        n = 0
        for record in case["areas"]:
            ids, geoms, adj, source = load_case(
                record["case"], {**p, "max_parcels": case["scenario"]["cap"]}
            )
            assert (
                ids == record["ids"]
                and source["source_sha256"] == record["source"]["source_sha256"]
            )
            input_ids.update((record["case"]["city"], i) for i in ids)
            oracle = CornerRectangleOracle(
                geoms, tuple(p["clearances_m"]), PlacementRules(**case["scenario"]["templates"])
            )
            local.append((ids, geoms, adj, oracle))
            offsets.append(n)
            n += len(ids)

        truth = {}

        def exact(a: int, mask: int, r: int) -> int:
            nonlocal score_checks
            cid = f"{a}:{mask}:{r}"
            if cid not in truth:
                truth[cid] = local[a][3].evaluate(
                    Candidate(cid, mask, a, r, 10_000_000, mask.bit_count() - 1)
                )
                score_checks += 1
            return truth[cid]

        rows = [
            (method, index, run)
            for method, rr in case["runs"].items()
            for index, run in enumerate(rr)
        ]
        seen_certificates = set()
        checked_masters = set()

        for method, _, run in rows:
            for cid, score in run["exact_scores"].items():
                a, mask, r = map(int, cid.split(":"))
                assert exact(a, mask, r) == score
            columns = tuple(Candidate(**c) for c in run["columns"])
            assert all(c.gain == truth[c.id] for c in columns)
            ins = Instance(
                n,
                tuple((0, 1) for _ in local),
                columns,
                case["policy_budget"],
                case["coordination_budget"],
            )
            chosen = [c for c in columns if c.id in run["selected"]]
            assert (
                len(chosen) == len(run["selected"])
                and _selection_value(ins, chosen)[0] == run["objective"]
            )
            assert (
                sum(ins.policy_costs[a][r] for a, r in enumerate(run["policies"]))
                <= ins.policy_budget
            )
            assert all(run["policies"][c.area] == c.policy for c in chosen)

            layouts = []
            for c in chosen:
                a, mask, r = map(int, c.id.split(":"))
                w = run["witnesses"][c.id]
                rectangle = from_wkt(w["rectangle_wkt"])
                site = union_all([local[a][1][i] for i in vertices(mask)])
                env = site.buffer(-p["clearances_m"][r], join_style="mitre")
                check_catalogue_membership(w, rectangle, site, case["scenario"]["templates"])
                assert (
                    rectangle.difference(env).area <= 1e-6 and abs(rectangle.area - c.gain) <= 1e-4
                )
                layouts.append(rectangle)
                witnesses += 1
            assert all(
                a.intersection(b).area <= 1e-6
                for i, a in enumerate(layouts)
                for b in layouts[i + 1 :]
            )

            if run["status"] == "OPTIMAL" and method not in checked_masters:
                reference = solve_cpsat(ins, time_limit=120)
                assert reference.status == "OPTIMAL" and reference.objective == run["objective"]
                master_checks += 1
                checked_masters.add(method)

            cert = run["certificate"]
            if method != "full" and cert and cert["kind"] == "coordination_area_support_dp":
                from ortools.sat.python import cp_model

                model = cp_model.CpModel()
                choices = []
                b_cap = ins.policy_budget
                q_cap = ins.coordination_budget
                for a, (ids, geoms, _, oracle) in enumerate(local):
                    row = []
                    for option in cert["area_tables"][a]:
                        r = option["policy"]
                        single = [exact(a, 1 << i, r) for i in range(len(ids))]
                        charges = [
                            min(
                                int(oracle.values[0]),
                                ceil(g.area + oracle.rules.upper_area_tolerance_sqm),
                            )
                            for g in geoms
                        ]
                        assert option["singletons"] == single and option["charges"] == charges
                        diffs = sorted((c - s for c, s in zip(charges, single)), reverse=True)
                        expected = [sum(single) + sum(diffs[: 2 * q]) for q in range(q_cap + 1)]
                        assert option["values"] == expected and option["cost"] == (0, 1)[r]
                        for q, value in enumerate(expected):
                            var = model.NewBoolVar(f"u_{a}_{r}_{q}")
                            row.append(var)
                            choices.append((var, option["cost"], q, value))
                    model.AddExactlyOne(row)
                model.Add(sum(v * c for v, c, _, _ in choices) <= b_cap)
                model.Add(sum(v * q for v, _, q, _ in choices) <= q_cap)
                model.Maximize(sum(v * u for v, _, _, u in choices))
                solver = cp_model.CpSolver()
                solver.parameters.num_search_workers = 1
                solver.parameters.max_time_in_seconds = 120
                assert solver.Solve(model) == cp_model.OPTIMAL
                assert round(solver.ObjectiveValue()) == cert["upper_bound"] == run["upper_bound"]
                assert run["objective"] <= run["upper_bound"]
                support_certificates += 1
                continue

            if method != "full" and cert:
                dual = cert["dual"]
                scale = dual["scale"]
                a_mat = dual["alpha"]
                b = dual["beta"]
                g = dual["gamma"]
                assert (
                    type(scale) is int
                    and scale > 0
                    and type(b) is int
                    and b >= 0
                    and type(g) is int
                    and g >= 0
                )
                assert len(a_mat) == len(local)
                for a, (ids, _, _, _) in enumerate(local):
                    assert len(a_mat[a]) == 2 and all(len(row) == len(ids) for row in a_mat[a])
                    assert all(type(v) is int and v >= 0 for row in a_mat[a] for v in row)
                d_val = (
                    sum(
                        max(sum(a_mat[a][r]) - b * (0, 1)[r] for r in range(2))
                        for a in range(len(local))
                    )
                    + b * ins.policy_budget
                    + g * ins.coordination_budget
                )
                assert d_val == cert["objective_scaled"] and d_val // scale >= run["objective"]
                if cert["kind"] == "rational_repaired_dual":
                    assert run["upper_bound"] == d_val // scale
                else:
                    threshold = cert["threshold_scaled"]
                    assert (threshold + d_val) % scale == 0
                    assert run["objective"] >= (threshold + d_val) // scale - 1

                signature = json.dumps(cert, sort_keys=True)
                if signature not in seen_certificates:
                    kept = {c.id for c in columns}
                    for a, (_, _, adj, oracle) in enumerate(local):
                        for mask in connected_sets(
                            adj, min(case["scenario"]["k"], ins.coordination_budget + 1)
                        ):
                            for r in range(2):
                                cid = f"{a}:{mask}:{r}"
                                all_options += 1
                                charge = (
                                    sum(a_mat[a][r][i] for i in vertices(mask))
                                    + (mask.bit_count() - 1) * g
                                )
                                threshold = (
                                    0
                                    if cert["kind"] == "rational_repaired_dual"
                                    else cert["threshold_scaled"]
                                )
                                if cert["kind"] != "rational_repaired_dual" and cid in kept:
                                    continue
                                ub = oracle.coarse_upper_bound(mask, r) * scale - charge
                                if (
                                    (ub <= 0)
                                    if cert["kind"] == "rational_repaired_dual"
                                    else (ub < threshold)
                                ):
                                    continue
                                value = exact(a, mask, r)
                                if value == 0:
                                    continue
                                rc = value * scale - charge
                                assert (
                                    (rc <= 0)
                                    if cert["kind"] == "rational_repaired_dual"
                                    else (rc < threshold)
                                ), (cid, rc, threshold)
                    certificates += 1
                    seen_certificates.add(signature)
        print(
            args.split,
            case["city"],
            case["scenario"]["cap"],
            case["scenario"]["k"],
            "VERIFIED",
            flush=True,
        )

    previous = set()
    if args.split == "validation":
        prior_list = json.loads(
            (ROOT / "configs" / "prior_geometric_parcels.json").read_text(encoding="utf-8")
        )
        previous = {(city, pid) for city, pid in prior_list}
        assert not (input_ids & previous)
        manifest = json.loads(
            (ROOT / "data" / "manifests" / "frontier_validation_v6.json").read_text(
                encoding="utf-8"
            )
        )
        for source in manifest["sources"]:
            path = ROOT / "data" / "raw" / "frontier_validation_v6" / source["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]

    result = {
        "result": "PASS",
        "recomputed_exact_scores": score_checks,
        "flat_universe_options_checked": all_options,
        "layout_witnesses_checked": witnesses,
        "rational_certificates_checked": certificates,
        "support_dp_certificates_checked": support_certificates,
        "restricted_integer_optima_recomputed": master_checks,
        "distinct_input_parcels": len(input_ids),
        "prior_parcel_overlap": len(input_ids & previous) if args.split == "validation" else None,
    }
    write_json(out / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
