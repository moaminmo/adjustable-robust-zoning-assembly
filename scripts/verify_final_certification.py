"""Flat-universe audit of Tier 2 warm closure optima and dual inequalities (Table 5)."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_lazy_real import load_case
from geopolicy.area_master import solve_area_master
from geopolicy.corner_geometry import CornerRectangleOracle
from geopolicy.data import write_json
from geopolicy.geometry import PlacementRules
from geopolicy.optimization import Candidate, Instance, _selection_value
from geopolicy.topology import connected, connected_sets, vertices
from shapely import from_wkt, union_all
from witness_checks import check_catalogue_membership


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--closed", action="store_true", default=True)
    args = parser.parse_args()

    output = ROOT / "results" / "final_certification" / ("closed" if args.closed else "")
    audit_file = ROOT / "results" / "implicit_pricing_v6" / "validation" / "audit.json"
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    p = audit["protocol"]
    rows = []

    for city in ("new_york", "paris"):
        path = output / f"{city}.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        case = next(c for c in audit["instances"] if c["city"] == city and c["scenario"]["k"] == 6)

        local = []
        offsets = []
        n = 0
        truth = {}
        new = 0
        options = 0
        for record in case["areas"]:
            ids, gs, adj, source = load_case(record["case"], {**p, "max_parcels": 25})
            assert (
                ids == record["ids"]
                and source["source_sha256"] == record["source"]["source_sha256"]
            )
            oracle = CornerRectangleOracle(
                gs, tuple(p["clearances_m"]), PlacementRules(**case["scenario"]["templates"])
            )
            local.append((ids, gs, adj, oracle))
            offsets.append(n)
            n += len(ids)

        for rr in case["runs"].values():
            for old in rr:
                for cid, score in old["exact_scores"].items():
                    assert cid not in truth or truth[cid] == score
                    truth[cid] = score
        reused = len(truth)

        def exact(a: int, mask: int, r: int) -> int:
            nonlocal new
            cid = f"{a}:{mask}:{r}"
            if cid not in truth:
                truth[cid] = local[a][3].evaluate(
                    Candidate(cid, mask, a, r, 10_000_000, mask.bit_count() - 1)
                )
                new += 1
            return truth[cid]

        for cid, score in run["exact_scores"].items():
            a, m, r = map(int, cid.split(":"))
            assert exact(a, m, r) == score

        columns = tuple(Candidate(**c) for c in run["columns"])
        ins = Instance(
            n,
            ((0, 1),) * len(local),
            columns,
            case["policy_budget"],
            case["coordination_budget"],
        )
        ins.validate()
        for c in columns:
            a, m, r = map(int, c.id.split(":"))
            assert connected(m, local[a][2]) and 1 <= m.bit_count() <= 6
            assert (
                c.area == a
                and c.policy == r
                and c.parcels == (m << offsets[a])
                and c.coordination == m.bit_count() - 1
                and c.gain == truth[c.id]
            )

        chosen = [c for c in columns if c.id in run["selected"]]
        assert (
            len(chosen) == len(run["selected"])
            and _selection_value(ins, chosen)[0] == run["objective"]
        )
        assert sum(run["policies"]) <= ins.policy_budget
        assert all(run["policies"][c.area] == c.policy for c in chosen)

        layouts = []
        for c in chosen:
            a, m, r = map(int, c.id.split(":"))
            w = run["witnesses"][c.id]
            rectangle = from_wkt(w["rectangle_wkt"])
            site = union_all([local[a][1][i] for i in vertices(m)])
            env = site.buffer(-p["clearances_m"][r], join_style="mitre")
            check_catalogue_membership(w, rectangle, site, case["scenario"]["templates"])
            assert rectangle.difference(env).area <= 1e-6 and abs(rectangle.area - c.gain) <= 1e-4
            layouts.append(rectangle)
        assert all(
            a.intersection(b).area <= 1e-6 for i, a in enumerate(layouts) for b in layouts[i + 1 :]
        )

        cert = run["certificate"]
        kept = {c.id for c in columns}
        if cert:
            dual = cert["dual"]
            a_mat = dual["alpha"]
            b = dual["beta"]
            g = dual["gamma"]
            scale = dual["scale"]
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
                assert len(a_mat[a]) == 2 and all(
                    len(row) == len(ids) and all(type(v) is int and v >= 0 for v in row)
                    for row in a_mat[a]
                )
            d_val = (
                sum(max(sum(a_mat[a][r]) - b * r for r in (0, 1)) for a in range(len(local)))
                + b * ins.policy_budget
                + g * ins.coordination_budget
            )
            assert d_val == cert["objective_scaled"]
            closure = cert["kind"] == "reduced_cost_integer_closure"
            threshold = cert["threshold_scaled"] if closure else 0
            if closure:
                assert (threshold + d_val) % scale == 0 and run["objective"] >= (
                    threshold + d_val
                ) // scale - 1
            else:
                assert (
                    cert["kind"] == "rational_repaired_dual"
                    and run["upper_bound"] == d_val // scale
                )

            for a, (_, _, adj, oracle) in enumerate(local):
                for m in connected_sets(adj, min(6, ins.coordination_budget + 1)):
                    for r in (0, 1):
                        options += 1
                        cid = f"{a}:{m}:{r}"
                        if closure and cid in kept:
                            continue
                        charge = sum(a_mat[a][r][i] for i in vertices(m)) + (m.bit_count() - 1) * g
                        ub = oracle.coarse_upper_bound(m, r) * scale - charge
                        if (ub < threshold) if closure else (ub <= 0):
                            continue
                        score = exact(a, m, r)
                        if score == 0:
                            continue
                        rc = score * scale - charge
                        assert (rc < threshold) if closure else (rc <= 0), (cid, rc, threshold)

            if closure:
                ref = solve_area_master(ins, workers=4, local_time_limit=60)
                assert (
                    ref.status == "OPTIMAL"
                    and ref.objective == run["objective"] == run["upper_bound"]
                )

        assert run["objective"] <= run["upper_bound"]
        assert (run["status"] == "OPTIMAL") == (run["objective"] == run["upper_bound"])
        rows.append(
            {
                "city": city,
                "status": run["status"],
                "objective": run["objective"],
                "upper_bound": run["upper_bound"],
                "inherited_verified_scores": reused,
                "new_scores_recomputed": new,
                "flat_universe_options_checked": options,
                "selected_layouts_checked": len(chosen),
                "certificate_kind": cert.get("kind", "inherited_verified"),
                "result_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        print(city, rows[-1], flush=True)

    write_json(
        output / "verification.json",
        {
            "result": "PASS",
            "rows": rows,
            "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )


if __name__ == "__main__":
    main()
