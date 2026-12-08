"""Exact area frontier decomposition using memoized local packing recursion."""

from functools import lru_cache
from time import perf_counter
from .optimization import Instance, Solution
from .topology import vertices


def solve_decomposed(instance: Instance, time_limit: float = 60.0) -> Solution:
    """Solve parcel-disjoint policy areas by local branch-and-memoization plus resource DP."""
    instance.validate()
    if time_limit <= 0:
        raise ValueError("time_limit must be positive")
    start = perf_counter()

    area_masks = [0] * len(instance.policy_costs)
    for c in instance.candidates:
        area_masks[c.area] |= c.parcels
    seen = 0
    for mask in area_masks:
        if mask & seen:
            raise ValueError("decomposition requires parcel-disjoint areas")
        seen |= mask
    nodes = 0

    def check_deadline() -> None:
        if perf_counter() - start > time_limit:
            raise TimeoutError("area decomposition time limit; no optimal certificate")

    frontiers = []
    for area, costs in enumerate(instance.policy_costs):
        options = []
        for policy, cost in enumerate(costs):
            if cost > instance.policy_budget:
                continue
            cs = tuple(
                c
                for c in instance.candidates
                if c.area == area
                and c.policy == policy
                and c.gain > 0
                and c.coordination <= instance.coordination_budget
            )
            incident = {
                v: tuple(c for c in cs if c.parcels & (1 << v)) for v in vertices(area_masks[area])
            }

            @lru_cache(None)
            def pack(available: int, budget: int):
                nonlocal nodes
                nodes += 1
                if nodes % 256 == 0:
                    check_deadline()
                feasible = [
                    c for c in cs if c.parcels & available == c.parcels and c.coordination <= budget
                ]
                if not feasible:
                    return 0, ()
                active = 0
                for c in feasible:
                    active |= c.parcels
                pivot = max(
                    vertices(active),
                    key=lambda v: sum(
                        c.parcels & available == c.parcels and c.coordination <= budget
                        for c in incident[v]
                    ),
                )
                best = pack(active & ~(1 << pivot), budget)
                for c in incident[pivot]:
                    if c.parcels & active != c.parcels or c.coordination > budget:
                        continue
                    value, chosen = pack(active & ~c.parcels, budget - c.coordination)
                    proposal = (value + c.gain, chosen + (c.id,))
                    if proposal[0] > best[0]:
                        best = proposal
                return best

            previous = -1
            for capacity in range(instance.coordination_budget + 1):
                check_deadline()
                value, chosen = pack(area_masks[area], capacity)
                if value > previous:
                    options.append((cost, capacity, value, chosen, policy))
                    previous = value
            pack.cache_clear()
        frontiers.append(options)

    states = {(0, 0): (0, (), ())}
    for options in frontiers:
        check_deadline()
        following = {}
        for (spent, coord), (value, chosen, policies) in states.items():
            for cost, capacity, gain, ids, policy in options:
                key = (spent + cost, coord + capacity)
                if key[0] > instance.policy_budget or key[1] > instance.coordination_budget:
                    continue
                proposal = (value + gain, chosen + ids, policies + (policy,))
                if key not in following or proposal[0] > following[key][0]:
                    following[key] = proposal
        states = following

    value, chosen, policies = max(states.values(), key=lambda s: s[0])
    return Solution(
        value,
        chosen,
        policies,
        value,
        "OPTIMAL",
        nodes,
        0,
        0,
        perf_counter() - start,
    )
