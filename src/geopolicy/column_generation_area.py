"""Implicit column generation with fractional area-cover pricing and coordination dual repair."""

from dataclasses import replace
from fractions import Fraction
import heapq
from math import ceil
from time import perf_counter
from .column_generation import (
    ColumnResult,
    Dual,
    ImplicitCatalogue as BaseImplicitCatalogue,
    PriceResult,
    _seed_singletons,
    restricted_lp,
)
from .fast_geometry import FastRectangleOracle
from .optimization import solve_cpsat
from .topology import vertices


class ImplicitCatalogue(BaseImplicitCatalogue):
    """Extends base pricing with fractional area-cover bounds and coordination repair tracking."""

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
        coord_repair = 0
        orders = {}
        integer_areas = {}
        area_scale = 1000

        for a, area in enumerate(self.areas):
            if not getattr(self, "area_bound", True) or not isinstance(
                area.oracle, FastRectangleOracle
            ):
                continue
            sizes = tuple(max(1, ceil(v * area_scale)) for v in area.oracle.parcel_areas)
            integer_areas[a] = sizes
            for r in range(len(area.costs)):
                orders[a, r] = tuple(
                    sorted(
                        range(len(area.adj)),
                        key=lambda i: Fraction(dual.alpha[a][r][i] + dual.gamma, sizes[i]),
                    )
                )

        def reduced_upper(a: int, r: int, mask: int) -> int:
            current_charge = (
                sum(dual.alpha[a][r][i] for i in vertices(mask))
                + (mask.bit_count() - 1) * dual.gamma
            )
            score_upper = self.trees[a].upper(mask)
            plain = score_upper * dual.scale - current_charge
            if a not in integer_areas:
                return plain

            sizes = integer_areas[a]
            reachable = self.trees[a].reachable(mask) & ~mask
            present = sum(sizes[i] for i in vertices(mask)) + ceil(
                self.areas[a].oracle.rules.upper_area_tolerance_sqm * area_scale
            )
            items = [
                (sizes[i], dual.alpha[a][r][i] + dual.gamma)
                for i in orders[a, r]
                if reachable & (1 << i)
            ]
            values = sorted(set(int(v) for v in self.areas[a].oracle.values if v <= score_upper))
            maximum_value = -current_charge
            index = 0
            bought_area = bought_cost = 0
            for value in values:
                needed = max(0, value * area_scale - present)
                while index < len(items) and bought_area + items[index][0] < needed:
                    weight, cost = items[index]
                    bought_area += weight
                    bought_cost += cost
                    index += 1
                if needed <= bought_area:
                    cost = bought_cost
                elif index < len(items):
                    weight, price = items[index]
                    cost = bought_cost + (needed - bought_area) * price // weight
                else:
                    continue
                maximum_value = max(maximum_value, value * dual.scale - current_charge - cost)
            return min(plain, maximum_value)

        def finish(complete: bool, upper: int = 0, active_mask: int | None = None) -> PriceResult:
            nonlocal coord_repair
            if active_mask is not None:
                q = max(1, active_mask.bit_count() - 1)
                coord_repair = max(coord_repair, (max(0, upper) + q - 1) // q)
            for neg, _, _, m in heap:
                q = max(1, m.bit_count() - 1)
                coord_repair = max(coord_repair, (max(0, -neg) + q - 1) // q)
            stats["coordination_repair"] = coord_repair
            return PriceResult(found, complete, max(maximum, upper), stats)

        for a, area in enumerate(self.areas):
            for r, cost in enumerate(area.costs):
                if cost > self.budget:
                    continue
                for root in range(len(area.adj)):
                    mask = 1 << root
                    heapq.heappush(heap, (-reduced_upper(a, r, mask), a, r, mask))

        while heap:
            neg, a, r, mask = heapq.heappop(heap)
            upper = -neg
            if upper < threshold:
                stats["completion_prunes"] += len(heap) + 1
                maximum = max(maximum, upper)
                break
            if perf_counter() >= deadline:
                return finish(False, upper, mask)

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
                if len(indices) > 1:
                    q = len(indices) - 1
                    coord_repair = max(coord_repair, (max(0, rc) + q - 1) // q)
                if rc >= threshold and cand.gain > 0 and cand.id not in self.columns:
                    found.append(cand)
            else:
                stats["score_prunes"] += 1

            for child in self.trees[a].children(mask):
                ub = reduced_upper(a, r, child)
                if ub >= threshold:
                    heapq.heappush(heap, (-ub, a, r, child))
                else:
                    maximum = max(maximum, ub)
                    stats["completion_prunes"] += 1

            if batch_limit and len(found) >= batch_limit:
                return finish(not heap, max(maximum, -heap[0][0] if heap else 0))

        return finish(True, maximum)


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
    use_area_bound: bool = True,
) -> ColumnResult:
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
    cat.area_bound = use_area_bound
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

    final_dual = None
    while perf_counter() < deadline:
        try:
            lp, dual = restricted_lp(cat, deadline - perf_counter(), scale)
        except TimeoutError:
            break

        # Enforce exact singleton coverage constraints before gamma-based coordination repair.
        alpha = [[list(row) for row in rows] for rows in dual.alpha]
        for a, area in enumerate(areas):
            for r, cost in enumerate(area.costs):
                if cost > policy_budget:
                    continue
                for i in range(len(area.adj)):
                    cid = cat.identity(a, 1 << i, r)
                    if cid in cat.scores:
                        alpha[a][r][i] = max(alpha[a][r][i], cat.scores[cid] * scale)
        dual = replace(dual, alpha=tuple(tuple(tuple(row) for row in rows) for rows in alpha))

        priced = cat.price(dual, 1, deadline=deadline, batch_limit=batch_size)
        repaired = dual.repair(max(0, priced.maximum_rc_upper))
        alternative = replace(dual, gamma=dual.gamma + priced.stats["coordination_repair"])
        if alternative.objective(areas, policy_budget, coordination_budget) < repaired.objective(
            areas, policy_budget, coordination_budget
        ):
            repaired = alternative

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
