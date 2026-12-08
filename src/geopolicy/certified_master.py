"""Warm-started CP-SAT master constrained by an externally certified upper bound."""

from time import perf_counter
from .optimization import Instance, Solution, _selection_value


def solve_certified_master(
    instance: Instance,
    selected,
    policies,
    upper: int,
    *,
    time_limit: float = 180,
    workers: int = 8,
) -> Solution:
    """Solve the explicit master seeded with a verified incumbent and valid upper bound."""
    from ortools.sat.python import cp_model

    instance.validate()
    start = perf_counter()
    chosen = [c for c in instance.candidates if c.id in selected]
    value = _selection_value(instance, chosen)
    if value is None or len(chosen) != len(selected):
        raise ValueError("invalid incumbent")
    lower = value[0]
    if lower > upper:
        raise ValueError("incumbent exceeds certified bound")
    if len(policies) != len(instance.policy_costs) or any(
        not 0 <= r < len(instance.policy_costs[a]) for a, r in enumerate(policies)
    ):
        raise ValueError("invalid policy hint")
    if (
        any(policies[c.area] != c.policy for c in chosen)
        or sum(instance.policy_costs[a][r] for a, r in enumerate(policies)) > instance.policy_budget
    ):
        raise ValueError("policy hint contradicts incumbent")

    model = cp_model.CpModel()
    x = [
        [model.NewBoolVar(f"x_{a}_{r}") for r in range(len(costs))]
        for a, costs in enumerate(instance.policy_costs)
    ]
    for a, row in enumerate(x):
        model.AddExactlyOne(row)
        for r, v in enumerate(row):
            model.AddHint(v, int(policies[a] == r))

    incident = [[] for _ in range(instance.n_parcels)]
    ys = []
    for c in instance.candidates:
        y = model.NewBoolVar(c.id)
        ys.append(y)
        model.Add(y <= x[c.area][c.policy])
        model.AddHint(y, int(c.id in selected))
        mask = c.parcels
        while mask:
            bit = mask & -mask
            incident[bit.bit_length() - 1].append(y)
            mask ^= bit

    for row in incident:
        if row:
            model.AddAtMostOne(row)

    model.Add(
        sum(instance.policy_costs[a][r] * v for a, row in enumerate(x) for r, v in enumerate(row))
        <= instance.policy_budget
    )
    model.Add(
        sum(c.coordination * y for c, y in zip(instance.candidates, ys))
        <= instance.coordination_budget
    )
    objective = sum(c.gain * y for c, y in zip(instance.candidates, ys))
    model.Add(objective >= lower)
    model.Add(objective <= upper)
    model.Maximize(objective)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = 0
    status = solver.Solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        out_selected = tuple(c.id for c, y in zip(instance.candidates, ys) if solver.Value(y))
        out_policies = tuple(next(r for r, v in enumerate(row) if solver.Value(v)) for row in x)
        return Solution(
            round(solver.ObjectiveValue()),
            out_selected,
            out_policies,
            min(upper, solver.BestObjectiveBound()),
            solver.StatusName(status),
            solver.NumBranches(),
            0,
            0,
            perf_counter() - start,
        )
    if status == cp_model.INFEASIBLE:
        raise ArithmeticError("model contradicts validated feasible incumbent")
    return Solution(
        lower,
        tuple(selected),
        tuple(policies),
        upper,
        "FEASIBLE",
        solver.NumBranches(),
        0,
        0,
        perf_counter() - start,
    )
