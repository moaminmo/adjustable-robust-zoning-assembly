"""Target-slack interdiction separation (Algorithm 2) and scenario generation (Algorithm 3)."""

from dataclasses import replace
from math import ceil, floor
from time import perf_counter
from .robust_policy import Scenario, evaluate_policy, solve_robust_inverse


def blocked_scenario(scenario: Scenario, blocked: int) -> Scenario:
    """Return a copy of ``scenario`` excluding all projects intersecting ``blocked``."""
    return replace(
        scenario,
        name=f"{scenario.name}@{blocked}",
        instance=replace(
            scenario.instance,
            candidates=tuple(c for c in scenario.instance.candidates if not (c.parcels & blocked)),
        ),
    )


def minimum_blocking_set(
    scenario: Scenario,
    policy,
    coordination: int,
    exposure: int | None = None,
    *,
    max_blocked: int | None = None,
    time_limit: float = 120,
    cut_type: str = "slack",
) -> dict:
    """Find the smallest parcel-blocking set defeating ``scenario.target`` under ``policy``."""
    from ortools.sat.python import cp_model

    scenario.validate()
    n = scenario.instance.n_parcels
    target = scenario.target
    if cut_type not in ("slack", "hitting"):
        raise ValueError("slack or hitting cuts required")
    if max_blocked is not None and (type(max_blocked) is not int or not 0 <= max_blocked <= n):
        raise ValueError("valid cardinality ceiling required")
    if time_limit <= 0:
        raise ValueError("positive time required")
    if target == 0:
        return {
            "status": "UNBREAKABLE",
            "minimum_lower": n + 1,
            "minimum_upper": None,
            "iterations": [],
        }

    start = perf_counter()
    deadline = start + time_limit
    cuts = []
    history = []
    lower = 0
    columns = {c.id: c for c in scenario.instance.candidates}

    while perf_counter() < deadline:
        model = cp_model.CpModel()
        z = [model.NewBoolVar(f"z_{i}") for i in range(n)]
        if max_blocked is not None:
            model.Add(sum(z) <= max_blocked)

        for k, packing in enumerate(cuts):
            if cut_type == "hitting":
                union = 0
                for c in packing:
                    union |= c.parcels
                model.Add(sum(z[i] for i in range(n) if union & (1 << i)) >= 1)
            else:
                lost = []
                for j, c in enumerate(packing):
                    d = model.NewBoolVar(f"d_{k}_{j}")
                    incident = [z[i] for i in range(n) if c.parcels & (1 << i)]
                    model.AddMaxEquality(d, incident)
                    lost.append(c.gain * d)
                model.Add(sum(lost) >= sum(c.gain for c in packing) - target + 1)

        model.Minimize(sum(z))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        solver.parameters.max_time_in_seconds = max(0.001, deadline - perf_counter())
        status = solver.Solve(model)

        if status == cp_model.INFEASIBLE:
            assert max_blocked is not None
            return {
                "status": "RESILIENT_WITHIN_BUDGET",
                "minimum_lower": max_blocked + 1,
                "minimum_upper": n,
                "iterations": history,
                "seconds": perf_counter() - start,
            }
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break

        lower = max(lower, ceil(solver.BestObjectiveBound() - 1e-7))
        blocked = sum(1 << i for i, v in enumerate(z) if solver.Value(v))
        if perf_counter() >= deadline:
            break

        recourse = evaluate_policy(
            blocked_scenario(scenario, blocked),
            policy,
            coordination,
            exposure,
            time_limit=min(30, deadline - perf_counter()),
        )
        history.append(
            {
                "blocked": blocked,
                "cardinality": blocked.bit_count(),
                "master_lower": lower,
                "recourse_status": recourse["status"],
                "recourse_objective": recourse.get("objective"),
                "recourse_upper": recourse.get("bound"),
            }
        )
        if (
            recourse["status"] in ("OPTIMAL", "FEASIBLE")
            and floor(recourse["bound"] + 1e-7) < target
        ):
            upper = blocked.bit_count()
            return {
                "status": "OPTIMAL" if upper == lower else "BOUNDED",
                "minimum_lower": lower,
                "minimum_upper": upper,
                "blocked": blocked,
                "recourse": recourse,
                "iterations": history,
                "cuts": [tuple(c.id for c in row) for row in cuts],
                "seconds": perf_counter() - start,
            }
        if recourse["status"] not in ("OPTIMAL", "FEASIBLE") or recourse["objective"] < target:
            break

        packing = tuple(columns[cid] for cid in recourse["witnesses"][0]["selected"])
        assert sum(c.gain for c in packing) >= target
        cuts.append(packing)

    return {
        "status": "UNRESOLVED",
        "minimum_lower": lower,
        "minimum_upper": n,
        "iterations": history,
        "seconds": perf_counter() - start,
    }


def solve_availability_robust(
    scenarios,
    coordination: int,
    exposure: int | None = None,
    *,
    max_blocked: int = 1,
    time_limit: float = 300,
    cut_type: str = "slack",
) -> dict:
    """Algorithm 3: minimum-credit common reform robust across scenarios and parcel blocking."""
    scenarios = tuple(scenarios)
    start = perf_counter()
    deadline = start + time_limit
    active = [blocked_scenario(scenarios[0], 0)]
    names = {active[0].name}
    history = []
    lower = 0

    while perf_counter() < deadline:
        master = solve_robust_inverse(
            active,
            coordination,
            exposure,
            time_limit=deadline - perf_counter(),
            monolithic=True,
        )
        if master["status"] == "INFEASIBLE":
            return {
                "status": "INFEASIBLE",
                "cost_lower": None,
                "cost_upper": None,
                "iterations": history,
                "seconds": perf_counter() - start,
            }
        if master["status"] not in ("OPTIMAL", "FEASIBLE"):
            break

        lower = max(lower, master["cost_lower"])
        failed = None
        separations = []
        for scenario in scenarios:
            if perf_counter() >= deadline:
                break
            attack = minimum_blocking_set(
                scenario,
                master["policy"],
                coordination,
                exposure,
                max_blocked=max_blocked,
                time_limit=min(90, deadline - perf_counter()),
                cut_type=cut_type,
            )
            separations.append({"scenario": scenario.name, "result": attack})
            if (
                attack["status"] in ("OPTIMAL", "BOUNDED")
                and attack["minimum_upper"] <= max_blocked
            ):
                failed = blocked_scenario(scenario, attack["blocked"])
                break
            if attack["status"] not in ("RESILIENT_WITHIN_BUDGET", "UNBREAKABLE"):
                break

        history.append(
            {
                "active_scenarios": [s.name for s in active],
                "master": master,
                "separations": separations,
            }
        )
        all_pass = len(separations) == len(scenarios) and all(
            v["result"]["status"] in ("RESILIENT_WITHIN_BUDGET", "UNBREAKABLE") for v in separations
        )
        if all_pass:
            return {
                "status": "OPTIMAL" if lower == master["cost_upper"] else "FEASIBLE",
                "cost_lower": lower,
                "cost_upper": master["cost_upper"],
                "policy": master["policy"],
                "iterations": history,
                "seconds": perf_counter() - start,
            }
        if failed is None:
            break
        if failed.name in names:
            raise ArithmeticError("separation contradicts active scenario feasibility")
        active.append(failed)
        names.add(failed.name)

    return {
        "status": "UNRESOLVED",
        "cost_lower": lower,
        "cost_upper": None,
        "iterations": history,
        "seconds": perf_counter() - start,
    }
