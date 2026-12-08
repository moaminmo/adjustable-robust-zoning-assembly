"""Two-stage adjustable robust reform solver over finite scenario sets."""

from dataclasses import dataclass
from math import ceil
from time import perf_counter
from .optimization import Instance


@dataclass(frozen=True)
class Scenario:
    name: str
    instance: Instance
    exposed_units: dict
    target: int

    def validate(self) -> None:
        self.instance.validate()
        if type(self.target) is not int or self.target < 0:
            raise ValueError("nonnegative integer target required")
        if any(
            type(self.exposed_units.get(c.id)) is not int or self.exposed_units[c.id] < 0
            for c in self.instance.candidates
        ):
            raise ValueError("observed stock exposure required for every project")


def _solve_master(
    scenarios,
    coordination: int,
    exposure: int | None,
    remaining: float,
    *,
    fixed_policy=None,
) -> dict:
    from ortools.sat.python import cp_model

    first = scenarios[0].instance
    model = cp_model.CpModel()
    x = [
        [model.NewBoolVar(f"x_{a}_{r}") for r in range(len(costs))]
        for a, costs in enumerate(first.policy_costs)
    ]
    for a, row in enumerate(x):
        model.AddExactlyOne(row)
        if fixed_policy is not None:
            model.Add(row[fixed_policy[a]] == 1)

    cost = sum(v * first.policy_costs[a][r] for a, row in enumerate(x) for r, v in enumerate(row))
    model.Add(cost <= first.policy_budget)

    ys = []
    gains = []
    for s, scenario in enumerate(scenarios):
        cs = scenario.instance.candidates
        row = [model.NewBoolVar(f"y_{s}_{j}") for j in range(len(cs))]
        incident = [[] for _ in range(first.n_parcels)]
        for c, v in zip(cs, row):
            model.Add(v <= x[c.area][c.policy])
            mask = c.parcels
            while mask:
                bit = mask & -mask
                incident[bit.bit_length() - 1].append(v)
                mask ^= bit
        for variables in incident:
            if variables:
                model.AddAtMostOne(variables)
        model.Add(sum(c.coordination * v for c, v in zip(cs, row)) <= coordination)
        if exposure is not None:
            model.Add(sum(scenario.exposed_units[c.id] * v for c, v in zip(cs, row)) <= exposure)
        gain = sum(c.gain * v for c, v in zip(cs, row))
        gains.append(gain)
        ys.append(row)
        if fixed_policy is None:
            model.Add(gain >= scenario.target)

    if fixed_policy is None:
        model.Minimize(cost)
    else:
        model.Maximize(gains[0])

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = max(0.001, remaining)
    status = solver.Solve(model)
    result = {"status": solver.StatusName(status)}

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        result.update(
            policy=tuple(next(r for r, v in enumerate(row) if solver.Value(v)) for row in x),
            cost=int(solver.Value(cost)),
            objective=round(solver.ObjectiveValue()),
            bound=solver.BestObjectiveBound(),
            witnesses=[
                {
                    "scenario": s.name,
                    "selected": tuple(
                        c.id for c, v in zip(s.instance.candidates, row) if solver.Value(v)
                    ),
                    "gain": int(solver.Value(gain)),
                    "exposed_units": sum(
                        s.exposed_units[c.id]
                        for c, v in zip(s.instance.candidates, row)
                        if solver.Value(v)
                    ),
                    "coordination": sum(
                        c.coordination
                        for c, v in zip(s.instance.candidates, row)
                        if solver.Value(v)
                    ),
                }
                for s, row, gain in zip(scenarios, ys, gains)
            ],
        )
    return result


def evaluate_policy(
    scenario: Scenario,
    policy,
    coordination: int,
    exposure: int | None = None,
    *,
    time_limit: float = 30,
) -> dict:
    """Solve exact second-stage project selection for a fixed policy and scenario."""
    scenario.validate()
    return _solve_master((scenario,), coordination, exposure, time_limit, fixed_policy=policy)


def solve_robust_inverse(
    scenarios,
    coordination: int,
    exposure: int | None = None,
    *,
    time_limit: float = 120,
    monolithic: bool = False,
) -> dict:
    """Find a minimum-credit common policy guaranteeing targets across all ``scenarios``."""
    scenarios = tuple(scenarios)
    if not scenarios:
        raise ValueError("at least one scenario required")
    for s in scenarios:
        s.validate()
    first = scenarios[0].instance
    if len({s.name for s in scenarios}) != len(scenarios):
        raise ValueError("unique scenario names required")
    if any(
        (s.instance.n_parcels, s.instance.policy_costs, s.instance.policy_budget)
        != (first.n_parcels, first.policy_costs, first.policy_budget)
        for s in scenarios
    ):
        raise ValueError("same parcels, policies and reform budget required across scenarios")
    if (
        type(coordination) is not int
        or coordination < 0
        or (exposure is not None and (type(exposure) is not int or exposure < 0))
    ):
        raise ValueError("nonnegative integer resource ceilings required")
    if time_limit <= 0:
        raise ValueError("positive time limit required")

    start = perf_counter()
    deadline = start + time_limit
    active = list(range(len(scenarios))) if monolithic else [0]
    history = []
    lower = 0

    while perf_counter() < deadline:
        master = _solve_master(
            tuple(scenarios[i] for i in active),
            coordination,
            exposure,
            deadline - perf_counter(),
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

        lower = max(lower, ceil(master["bound"] - 1e-7))
        witnesses = {i: w for i, w in zip(active, master["witnesses"])}
        failed = None

        for i, scenario in enumerate(scenarios):
            if i in witnesses:
                continue
            if perf_counter() >= deadline:
                failed = i
                break
            oracle = evaluate_policy(
                scenario,
                master["policy"],
                coordination,
                exposure,
                time_limit=min(30, deadline - perf_counter()),
            )
            if (
                oracle["status"] in ("OPTIMAL", "FEASIBLE")
                and oracle["objective"] >= scenario.target
            ):
                witnesses[i] = oracle["witnesses"][0]
            else:
                failed = i
                break

        history.append(
            {
                "active_scenarios": [scenarios[i].name for i in active],
                "master_status": master["status"],
                "cost_lower": lower,
                "candidate_cost": master["cost"],
                "added_scenario": None if failed is None else scenarios[failed].name,
            }
        )
        if failed is None:
            upper = master["cost"]
            return {
                "status": "OPTIMAL" if upper == lower else "FEASIBLE",
                "cost_lower": lower,
                "cost_upper": upper,
                "policy": master["policy"],
                "witnesses": [witnesses[i] for i in range(len(scenarios))],
                "iterations": history,
                "seconds": perf_counter() - start,
            }
        active.append(failed)

    return {
        "status": "UNRESOLVED",
        "cost_lower": lower,
        "cost_upper": None,
        "iterations": history,
        "seconds": perf_counter() - start,
    }
