"""Cost-weight-free Pareto curves trading off upzoned areas vs. clearance relaxations."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from geopolicy.data import write_json
from geopolicy.local_frontiers import packing_frontier
from geopolicy.robust_policy import evaluate_policy
from robust_capacity_study import scenarios

OUT = ROOT / "results" / "robust_capacity_v2"


def solve_vector(cases, sizes, exposure, upzone_cap: int, cache: dict) -> dict:
    """Minimize setback-clearance relaxations (then upzonings) given ``upzone_cap``."""
    from ortools.sat.python import cp_model

    start = perf_counter()
    n_areas = len(sizes)
    model = cp_model.CpModel()
    x = [[model.NewBoolVar(f"x_{a}_{r}") for r in range(4)] for a in range(n_areas)]
    for row in x:
        model.AddExactlyOne(row)

    up = sum(row[1] + row[3] for row in x)
    setback = sum(row[2] + row[3] for row in x)
    model.Add(up <= upzone_cap)

    offsets = []
    offset = 0
    for n in sizes:
        offsets.append(offset)
        offset += n

    options_by_scenario = []
    for s, scenario in enumerate(cases):
        options = []
        for a, n in enumerate(sizes):
            row = []
            for r in range(4):
                cs = tuple(
                    replace(c, parcels=c.parcels >> offsets[a])
                    for c in scenario.instance.candidates
                    if c.area == a and c.policy == r
                )
                key = (
                    a,
                    r,
                    n,
                    tuple(
                        (c.id, c.parcels, c.gain, c.coordination, scenario.exposed_units[c.id])
                        for c in cs
                    ),
                )
                if key not in cache:
                    cache[key] = packing_frontier(cs, scenario.exposed_units, n, 10)
                for j, p in enumerate(cache[key]):
                    v = model.NewBoolVar(f"z_{s}_{a}_{r}_{j}")
                    model.Add(v <= x[a][r])
                    row.append(v)
                    options.append((v, p))
            model.AddExactlyOne(row)
        model.Add(sum(v * p["gain"] for v, p in options) >= scenario.target)
        model.Add(sum(v * p["coordination"] for v, p in options) <= 10)
        if exposure is not None:
            model.Add(sum(v * p["exposed_units"] for v, p in options) <= exposure)
        options_by_scenario.append(options)

    model.Minimize((n_areas + 1) * setback + up)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = 120
    status = solver.Solve(model)

    result = {"status": solver.StatusName(status), "seconds": perf_counter() - start}
    if status == cp_model.OPTIMAL:
        result.update(
            upzone=int(solver.Value(up)),
            setback=int(solver.Value(setback)),
            policy=tuple(next(r for r, v in enumerate(row) if solver.Value(v)) for row in x),
            witnesses=[
                {
                    "scenario": scenario.name,
                    "selected": tuple(
                        cid for v, p in options if solver.Value(v) for cid in p["selected"]
                    ),
                }
                for scenario, options in zip(cases, options_by_scenario)
            ],
        )
    return result


def main() -> None:
    p = json.loads((ROOT / "configs" / "robust_capacity_v2.json").read_text(encoding="utf-8"))
    protocol = json.loads(
        (ROOT / "configs" / "intervention_frontier_v1.json").read_text(encoding="utf-8")
    )
    for group in p["groups"]:
        name = group["name"]
        data = json.loads((OUT / name / "catalogue.json").read_text(encoding="utf-8"))
        original = json.loads((OUT / name / "results.json").read_text(encoding="utf-8"))
        sizes = [len(r["ids"]) for r in data["inputs"]]
        curves = []
        cache = {}
        for row in original["rows"]:
            if row["fraction"] != 0.25 or row["exposure_cap"] not in (20, None):
                continue
            cases = scenarios(data, p, row["target"], row["gamma"])
            points = []
            queries = []
            if row["result"]["status"] == "INFEASIBLE":
                curves.append(
                    {
                        "target": row["target"],
                        "exposure_cap": row["exposure_cap"],
                        "gamma": row["gamma"],
                        "pareto": [],
                        "status": "INFEASIBLE",
                    }
                )
                continue
            for upcap in range(len(sizes) + 1):
                result = solve_vector(cases, sizes, row["exposure_cap"], upcap, cache)
                queries.append({"upzone_cap": upcap, "result": result})
                assert result["status"] in ("OPTIMAL", "INFEASIBLE")
                if result["status"] == "OPTIMAL":
                    point = {"upzone": result["upzone"], "setback": result["setback"]}
                    if not any(
                        v["upzone"] <= point["upzone"] and v["setback"] <= point["setback"]
                        for v in points
                    ):
                        points.append(point)
            assert min(v["upzone"] + v["setback"] for v in points) == row["result"]["cost_upper"]
            curves.append(
                {
                    "target": row["target"],
                    "exposure_cap": row["exposure_cap"],
                    "gamma": row["gamma"],
                    "pareto": points,
                    "queries": queries,
                    "status": "OPTIMAL",
                }
            )
            print(
                name, row["target"], row["exposure_cap"], row["gamma"], "Pareto", points, flush=True
            )

        diagnostics = []
        for nominal in [
            r for r in original["rows"] if r["gamma"] == 0 and r["result"]["status"] == "OPTIMAL"
        ]:
            target, cap = nominal["target"], nominal["exposure_cap"]
            policy = nominal["result"]["policy"]
            cases = scenarios(data, p, target, 2)
            values = [evaluate_policy(s, policy, 10, cap, time_limit=30) for s in cases]
            assert all(r["status"] == "OPTIMAL" for r in values)
            robust = next(
                r
                for r in original["rows"]
                if r["target"] == target and r["exposure_cap"] == cap and r["gamma"] == 2
            )
            diagnostic = {
                "target": target,
                "exposure_cap": cap,
                "nominal_policy": policy,
                "worst_in_set_gain": min(v["objective"] for v in values),
                "nominal_policy_fragile": min(v["objective"] for v in values) < target,
                "scenario_values": [{"name": s.name, "result": v} for s, v in zip(cases, values)],
            }
            if robust["result"]["status"] == "OPTIMAL":
                all_stress = scenarios(data, p, target, 5)[-1]
                out_of_set = evaluate_policy(
                    all_stress, robust["result"]["policy"], 10, cap, time_limit=30
                )
                assert out_of_set["status"] == "OPTIMAL"
                diagnostic["robust_policy_all_five_stressed"] = out_of_set
                diagnostic["out_of_set_shortfall"] = max(0, target - out_of_set["objective"])
            diagnostics.append(diagnostic)

        write_json(
            OUT / name / "intervention_frontier.json",
            {"protocol": protocol, "curves": curves, "fragility_diagnostics": diagnostics},
        )


if __name__ == "__main__":
    main()
