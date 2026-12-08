"""Exact local Pareto-nondominated packing frontiers and scenario master."""

from dataclasses import replace
from math import ceil
from time import perf_counter


def packing_frontier(
    candidates, exposure: dict, n_parcels: int, coordination: int
) -> tuple[dict, ...]:
    """Compute Pareto-nondominated local packings indexed by ``(coordination, exposed_units)``."""
    if not 1 <= n_parcels <= 20:
        raise ValueError("local exact frontier requires 1..20 parcels per area")

    states = [{} for _ in range(1 << n_parcels)]
    states[0][0] = (0, ())
    resource = {}

    for mask, rows in enumerate(states):
        for q, (gain, ids) in tuple(rows.items()):
            exposed = sum(exposure[cid] for cid in ids) if ids else 0
            key = (q, exposed)
            if gain > resource.get(key, (-1, ()))[0]:
                resource[key] = (gain, ids)
            for c in candidates:
                q2 = q + c.coordination
                if q2 > coordination or c.parcels & mask:
                    continue
                next_mask = mask | c.parcels
                next_gain = gain + c.gain
                if next_gain > states[next_mask].get(q2, (-1, ()))[0]:
                    states[next_mask][q2] = (next_gain, ids + (c.id,))

    # Verify stock additivity across all partitions covering the same parcel subset.
    for rows in states:
        costs = {sum(exposure[cid] for cid in ids) for _, ids in rows.values()}
        if len(costs) > 1:
            raise ValueError(
                "frontier stock must be additive parcel stock, independent of project partition"
            )

    frontier = []
    for (q, d), (gain, ids) in sorted(resource.items()):
        if any(
            v["coordination"] <= q and v["exposed_units"] <= d and v["gain"] >= gain
            for v in frontier
        ):
            continue
        frontier.append(
            {
                "coordination": q,
                "exposed_units": d,
                "gain": gain,
                "selected": ids,
            }
        )
    return tuple(frontier)


def solve_frontier_master(
    scenarios,
    area_sizes,
    coordination: int,
    exposure: int | None = None,
    *,
    time_limit: float = 120,
    frontier_cache: dict | None = None,
) -> dict:
    """Solve the multi-scenario common-policy master over local Pareto frontiers."""
    from ortools.sat.python import cp_model

    scenarios = tuple(scenarios)
    first = scenarios[0].instance
    start = perf_counter()

    if any(
        (s.instance.n_parcels, s.instance.policy_costs, s.instance.policy_budget)
        != (first.n_parcels, first.policy_costs, first.policy_budget)
        for s in scenarios
    ):
        raise ValueError("shared parcel and policy frame required")
    if sum(area_sizes) != first.n_parcels or len(area_sizes) != len(first.policy_costs):
        raise ValueError("area sizes mismatch")

    offsets = []
    offset = 0
    for n in area_sizes:
        offsets.append(offset)
        offset += n

    model = cp_model.CpModel()
    x = [
        [model.NewBoolVar(f"x_{a}_{r}") for r in range(len(costs))]
        for a, costs in enumerate(first.policy_costs)
    ]
    for row in x:
        model.AddExactlyOne(row)
    cost = sum(v * first.policy_costs[a][r] for a, row in enumerate(x) for r, v in enumerate(row))
    model.Add(cost <= first.policy_budget)

    all_options = []
    cache = {} if frontier_cache is None else frontier_cache
    local_options = 0

    for s, scenario in enumerate(scenarios):
        scenario.validate()
        options = []
        for a, n in enumerate(area_sizes):
            row = []
            for r in range(len(first.policy_costs[a])):
                cs = tuple(
                    replace(c, parcels=c.parcels >> offsets[a])
                    for c in scenario.instance.candidates
                    if c.area == a and c.policy == r
                )
                if any(c.parcels >> n for c in cs):
                    raise ValueError("project crosses policy area")
                key = (
                    a,
                    r,
                    n,
                    coordination,
                    tuple(
                        (
                            c.id,
                            c.parcels,
                            c.gain,
                            c.coordination,
                            scenario.exposed_units[c.id],
                        )
                        for c in cs
                    ),
                )
                if key not in cache:
                    cache[key] = packing_frontier(cs, scenario.exposed_units, n, coordination)
                for j, option in enumerate(cache[key]):
                    v = model.NewBoolVar(f"z_{s}_{a}_{r}_{j}")
                    model.Add(v <= x[a][r])
                    row.append(v)
                    options.append((v, option))
                    local_options += 1
            model.AddExactlyOne(row)

        model.Add(sum(v * p["coordination"] for v, p in options) <= coordination)
        if exposure is not None:
            model.Add(sum(v * p["exposed_units"] for v, p in options) <= exposure)
        model.Add(sum(v * p["gain"] for v, p in options) >= scenario.target)
        all_options.append(options)

    model.Minimize(cost)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = max(0.001, time_limit - (perf_counter() - start))
    status = solver.Solve(model)

    result = {
        "status": solver.StatusName(status),
        "local_frontier_options": local_options,
        "distinct_local_frontiers": len(cache),
        "seconds": perf_counter() - start,
    }
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        result.update(
            cost_lower=ceil(solver.BestObjectiveBound() - 1e-7),
            cost_upper=int(solver.Value(cost)),
            policy=tuple(next(r for r, v in enumerate(row) if solver.Value(v)) for row in x),
            witnesses=[
                {
                    "scenario": scenario.name,
                    "selected": tuple(
                        cid for v, p in options if solver.Value(v) for cid in p["selected"]
                    ),
                    "gain": sum(p["gain"] for v, p in options if solver.Value(v)),
                    "exposed_units": sum(p["exposed_units"] for v, p in options if solver.Value(v)),
                    "coordination": sum(p["coordination"] for v, p in options if solver.Value(v)),
                }
                for scenario, options in zip(scenarios, all_options)
            ],
        )
    return result
