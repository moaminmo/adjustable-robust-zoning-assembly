"""Geometry-aware implicit column generation with frontier dual repair and support bounds."""

from dataclasses import dataclass, replace
import heapq
from time import perf_counter
from .column_generation import (
    ColumnResult,
    Dual,
    ImplicitCatalogue as BaseImplicitCatalogue,
    _seed_singletons,
    restricted_lp,
)
from .optimization import solve_cpsat
from .support_bounds import support_bound
from .topology import vertices


@dataclass
class PriceResult:
    columns: list
    complete: bool
    maximum_rc_upper: int
    stats: dict
    frontier: tuple = ()


class ImplicitCatalogue(BaseImplicitCatalogue):
    """Records root-and-cardinality frontier upper bounds during pricing."""

    def price(
        self, dual: Dual, threshold: int, *, deadline: float, batch_limit=None
    ) -> PriceResult:
        stats = {
            "nodes": 0,
            "completion_prunes": 0,
            "score_prunes": 0,
            "geometry_calls": 0,
        }
        heap = []
        found = []
        maximum = 0
        cover = {}

        def record(a: int, r: int, mask: int, upper: int) -> None:
            root = (mask & -mask).bit_length() - 1
            key = (a, r, root, mask.bit_count() - 1)
            cover[key] = max(cover.get(key, upper), upper)

        def finish(complete: bool, extra=None) -> PriceResult:
            if extra is not None:
                record(*extra)
            for neg, a, r, mask in heap:
                record(a, r, mask, -neg)
            bound = max(
                [maximum] + [-row[0] for row in heap] + ([] if extra is None else [extra[-1]])
            )
            frontier = tuple((*key, value) for key, value in cover.items())
            return PriceResult(found, complete, bound, stats, frontier)

        for a, area in enumerate(self.areas):
            for r, cost in enumerate(area.costs):
                if cost > self.budget:
                    continue
                for root in range(len(area.adj)):
                    mask = 1 << root
                    ub = self.trees[a].upper(mask) * dual.scale - dual.alpha[a][r][root]
                    heapq.heappush(heap, (-ub, a, r, mask))

        while heap:
            neg, a, r, mask = heapq.heappop(heap)
            upper = -neg
            if upper < threshold:
                stats["completion_prunes"] += len(heap) + 1
                maximum = max(maximum, upper)
                return finish(True, (a, r, mask, upper))
            if perf_counter() >= deadline:
                return finish(False, (a, r, mask, upper))

            stats["nodes"] += 1
            indices = tuple(vertices(mask))
            charge = sum(dual.alpha[a][r][i] for i in indices) + (len(indices) - 1) * dual.gamma
            oracle = self.areas[a].oracle
            current_upper = oracle.coarse_upper_bound(mask, r) * dual.scale - charge
            if current_upper >= threshold:
                before = len(self.scores)
                cand = self.exact(a, mask, r)
                stats["geometry_calls"] += len(self.scores) - before
                rc = cand.gain * dual.scale - charge
                maximum = max(maximum, rc)
                record(a, r, mask, rc)
                if rc >= threshold and cand.gain > 0 and cand.id not in self.columns:
                    found.append(cand)
            else:
                stats["score_prunes"] += 1
                record(a, r, mask, current_upper)

            for child in self.trees[a].children(mask):
                extra = (
                    sum(dual.alpha[a][r][i] for i in vertices(child))
                    + (child.bit_count() - 1) * dual.gamma
                )
                ub = self.trees[a].upper(child) * dual.scale - extra
                if ub >= threshold:
                    heapq.heappush(heap, (-ub, a, r, child))
                else:
                    maximum = max(maximum, ub)
                    stats["completion_prunes"] += 1
                    record(a, r, child, ub)

            if batch_limit and len(found) >= batch_limit:
                return finish(not heap)

        return finish(True)


def repair_frontier(dual: Dual, priced: PriceResult, areas, budget: int, coordination: int) -> Dual:
    """Repair unexplored subtree bounds by convex integer search over ``gamma`` increments."""
    groups = {}
    for a, r, root, q, upper in priced.frontier:
        groups.setdefault((a, r, root), []).append((q, upper))

    quantum = dual.scale
    high = max(
        [0]
        + [
            (max(0, u) + q * quantum - 1) // (q * quantum)
            for rows in groups.values()
            for q, u in rows
            if q
        ]
    )

    def build(step: int) -> Dual:
        t = step * quantum
        alpha = [[list(row) for row in rows] for rows in dual.alpha]
        for (a, r, i), rows in groups.items():
            alpha[a][r][i] += max([0] + [u - t * q for q, u in rows])
        return replace(
            dual,
            alpha=tuple(tuple(tuple(row) for row in rows) for rows in alpha),
            gamma=dual.gamma + t,
        )

    cache = {}

    def value(step: int) -> int:
        if step not in cache:
            cache[step] = build(step).objective(areas, budget, coordination)
        return cache[step]

    low = 0
    while low < high:
        middle = (low + high) // 2
        if value(middle + 1) >= value(middle):
            high = middle
        else:
            low = middle + 1

    root_repaired = build(low)
    uniform = dual.repair(max(0, priced.maximum_rc_upper))
    return min(
        (root_repaired, uniform),
        key=lambda d: d.objective(areas, budget, coordination),
    )


def solve_columns(
    areas,
    max_assembly: int,
    policy_budget: int,
    coordination_budget: int,
    *,
    time_limit: float = 120.0,
    batch_size: int = 32,
    scale: int = 1_000_000,
    use_completion_bound: bool = True,
    use_support_bound: bool = True,
    use_frontier_repair: bool = True,
) -> ColumnResult:
    """Algorithm 1: implicit column generation with support bounds and frontier dual repair."""
    if (
        time_limit <= 0
        or type(batch_size) is not int
        or batch_size < 1
        or type(scale) is not int
        or scale < 1
    ):
        raise ValueError("positive time, integer batch size and rational scale required")

    start = perf_counter()
    deadline = start + time_limit
    cat = ImplicitCatalogue(
        areas,
        max_assembly,
        policy_budget,
        coordination_budget,
        use_completion_bound=use_completion_bound,
    )
    incumbent = 0
    selected = ()
    policies = (0,) * len(areas)
    history = []
    certificate = {}
    upper = sum(len(a.adj) * int(a.oracle.values[0]) for a in areas)
    certified = False

    def integer_master(limit: float):
        nonlocal incumbent, selected, policies
        try:
            result = solve_cpsat(
                cat.instance(),
                time_limit=max(0.001, min(limit, deadline - perf_counter())),
            )
        except RuntimeError as error:
            if "UNKNOWN" not in str(error):
                raise
            return None
        if result.objective >= incumbent:
            incumbent = result.objective
            selected = result.selected
            policies = result.policies
        return result

    _seed_singletons(cat, policy_budget, deadline)
    if perf_counter() < deadline:
        integer_master(2.0)

    if use_support_bound and perf_counter() < deadline:
        support = support_bound(cat)
        if support is not None and support["upper_bound"] < upper:
            upper = support["upper_bound"]
            certificate = support

    final_dual = None
    while perf_counter() < deadline:
        try:
            lp, dual = restricted_lp(cat, deadline - perf_counter(), scale)
        except TimeoutError:
            break

        priced = cat.price(dual, 1, deadline=deadline, batch_limit=batch_size)
        repaired = (
            repair_frontier(dual, priced, areas, policy_budget, coordination_budget)
            if use_frontier_repair
            else dual.repair(max(0, priced.maximum_rc_upper))
        )
        d = repaired.objective(areas, policy_budget, coordination_budget)
        bound = d // scale
        if bound < upper:
            upper = bound
            certificate = {
                "kind": "rational_repaired_dual",
                "dual": repaired.__dict__,
                "objective_scaled": d,
            }
        for c in priced.columns:
            cat.columns[c.id] = c
        history.append(
            {
                "phase": "pricing",
                "restricted_lp": lp,
                "incumbent": incumbent,
                "upper_bound": upper,
                "new_columns": len(priced.columns),
                "master_columns": len(cat.columns),
                "complete": priced.complete,
                "stats": priced.stats,
                "elapsed_seconds": perf_counter() - start,
            }
        )
        if perf_counter() < deadline and (len(history) % 3 == 0 or not priced.columns):
            integer_master(2.0)
        if incumbent >= upper:
            certified = True
            break
        if priced.complete and not priced.columns:
            final_dual = repaired
            break
        if not priced.complete and perf_counter() >= deadline:
            break

    if final_dual is not None and not certified and perf_counter() < deadline:
        d = final_dual.objective(areas, policy_budget, coordination_budget)
        threshold = (incumbent + 1) * scale - d
        closure = cat.price(final_dual, threshold, deadline=deadline)
        for c in closure.columns:
            cat.columns[c.id] = c
        history.append(
            {
                "phase": "integer_closure",
                "threshold_scaled": threshold,
                "new_columns": len(closure.columns),
                "complete": closure.complete,
                "stats": closure.stats,
                "elapsed_seconds": perf_counter() - start,
            }
        )
        if closure.complete and perf_counter() < deadline:
            result = integer_master(deadline - perf_counter())
            if result is not None and result.status == "OPTIMAL":
                upper = incumbent
                certified = True
                certificate = {
                    "kind": "reduced_cost_integer_closure",
                    "dual": final_dual.__dict__,
                    "objective_scaled": d,
                    "threshold_scaled": threshold,
                    "closure_complete": True,
                }
        elif perf_counter() < deadline:
            integer_master(deadline - perf_counter())

    if not certified and perf_counter() < deadline:
        integer_master(deadline - perf_counter())
    if incumbent >= upper:
        certified = True
    if upper < incumbent:
        raise RuntimeError("invalid implicit upper bound")

    return ColumnResult(
        incumbent,
        upper,
        "OPTIMAL" if certified else "TIME_LIMIT",
        selected,
        policies,
        tuple(cat.columns.values()),
        cat.scores,
        history,
        certificate,
        perf_counter() - start,
    )
