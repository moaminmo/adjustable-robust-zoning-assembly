"""Exact area-level CP-SAT table generation coupled by cross-area resource DP."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from .optimization import Instance, Solution


def solve_area_master(
    instance: Instance,
    *,
    workers: int = 4,
    local_time_limit: float = 30,
) -> Solution:
    """Solve an explicit parcel-disjoint instance via per-area CP packing and resource DP."""
    from ortools.sat.python import cp_model

    instance.validate()
    start = perf_counter()
    budget = instance.policy_budget
    coord = instance.coordination_budget

    masks = []
    for a in range(len(instance.policy_costs)):
        mask = 0
        for c in instance.candidates:
            if c.area == a:
                mask |= c.parcels
        if any(mask & m for m in masks):
            raise ValueError("areas must partition candidate parcels")
        masks.append(mask)

    def build_table(key: tuple[int, int]):
        a, r = key
        cs = tuple(c for c in instance.candidates if c.area == a and c.policy == r and c.gain > 0)

        def solve_local(q: int, hint=(), bound: int | None = None):
            model = cp_model.CpModel()
            ys = [model.NewBoolVar(c.id) for c in cs]
            incident = {}
            for c, y in zip(cs, ys):
                mask = c.parcels
                while mask:
                    bit = mask & -mask
                    incident.setdefault(bit, []).append(y)
                    mask ^= bit
                model.AddHint(y, int(c.id in hint))
            for row in incident.values():
                model.AddAtMostOne(row)
            model.Add(sum(c.coordination * y for c, y in zip(cs, ys)) <= q)
            obj = sum(c.gain * y for c, y in zip(cs, ys))
            if bound is not None:
                model.Add(obj <= bound)
            model.Maximize(obj)

            solver = cp_model.CpSolver()
            solver.parameters.num_search_workers = 1
            solver.parameters.random_seed = 0
            solver.parameters.max_time_in_seconds = local_time_limit
            status = solver.Solve(model)
            if status != cp_model.OPTIMAL:
                raise TimeoutError(f"local table {a}/{r}/q={q}: {solver.StatusName(status)}")
            chosen = tuple(c.id for c, y in zip(cs, ys) if solver.Value(y))
            used = sum(c.coordination for c in cs if c.id in chosen)
            return round(solver.ObjectiveValue()), chosen, used

        maximum = solve_local(coord)
        rows = []
        hint = ()
        for q in range(coord + 1):
            if q >= maximum[2]:
                rows.append((q, maximum[0], maximum[1]))
                break
            value, selected, used = solve_local(q, hint, maximum[0])
            rows.append((q, value, selected))
            hint = selected
            if value == maximum[0]:
                break

        frontier = []
        best = -1
        for q, value, selected in rows:
            if value > best:
                frontier.append((q, value, selected))
                best = value
        return key, frontier

    keys = [
        (a, r)
        for a, costs in enumerate(instance.policy_costs)
        for r, cost in enumerate(costs)
        if cost <= budget
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tables = dict(pool.map(build_table, keys))

    states = {(0, 0): (0, (), ())}
    for a, costs in enumerate(instance.policy_costs):
        nxt = {}
        for (b, q), (value, ids, policies) in states.items():
            for r, cost in enumerate(costs):
                for used, gain, chosen in tables.get((a, r), ()):
                    if b + cost > budget or q + used > coord:
                        continue
                    key = (b + cost, q + used)
                    entry = (value + gain, ids + chosen, policies + (r,))
                    if key not in nxt or entry[0] > nxt[key][0]:
                        nxt[key] = entry
        states = nxt

    value, ids, policies = max(states.values(), key=lambda v: v[0])
    return Solution(value, ids, policies, value, "OPTIMAL", 0, 0, 0, perf_counter() - start)
