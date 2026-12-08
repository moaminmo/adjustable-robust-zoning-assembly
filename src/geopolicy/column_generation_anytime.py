"""Anytime time-sliced scheduling over frontier column generation."""

from time import perf_counter
from .column_generation_frontier import (
    ColumnResult,
    ImplicitCatalogue,
    repair_frontier,
    restricted_lp,
)
from .optimization import solve_cpsat
from .support_bounds import support_bound


def solve_columns(
    areas,
    max_assembly: int,
    policy_budget: int,
    coordination_budget: int,
    *,
    time_limit: float = 120,
    batch_size: int = 64,
    scale: int = 1_000_000,
    use_completion_bound: bool = True,
    pricing_slice_seconds: float = 2.0,
    reserve_master_fraction: float = 0.08,
) -> ColumnResult:
    """Interleave short pricing slices and master solves while reserving closing IP time."""
    if (
        time_limit <= 0
        or pricing_slice_seconds <= 0
        or not 0 <= reserve_master_fraction < 0.5
        or type(batch_size) is not int
        or batch_size < 1
        or type(scale) is not int
        or scale < 1
    ):
        raise ValueError("positive times/integers and reserve fraction in [0, 0.5) required")

    start = perf_counter()
    deadline = start + time_limit
    search_end = deadline - min(5, time_limit * reserve_master_fraction)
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

    def master(limit: float):
        nonlocal incumbent, selected, policies
        if perf_counter() >= deadline:
            return None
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
            incumbent, selected, policies = (
                result.objective,
                result.selected,
                result.policies,
            )
        return result

    for a, area in enumerate(areas):
        for r, cost in enumerate(area.costs):
            if cost > policy_budget:
                continue
            for i in range(len(area.adj)):
                if perf_counter() >= search_end:
                    break
                cand = cat.exact(a, 1 << i, r)
                if cand.gain > 0:
                    cat.columns[cand.id] = cand

    master(min(1, time_limit * 0.04))
    if perf_counter() < search_end:
        support = support_bound(cat)
        if support is not None and support["upper_bound"] < upper:
            upper = support["upper_bound"]
            certificate = support

    final_dual = None
    closure_complete = False
    while perf_counter() < search_end and incumbent < upper:
        try:
            lp, dual = restricted_lp(cat, search_end - perf_counter(), scale)
        except TimeoutError:
            break
        slice_end = min(search_end, perf_counter() + pricing_slice_seconds)
        priced = cat.price(dual, 1, deadline=slice_end, batch_limit=batch_size)
        repaired = repair_frontier(dual, priced, areas, policy_budget, coordination_budget)
        d = repaired.objective(areas, policy_budget, coordination_budget)
        if d // scale < upper:
            upper = d // scale
            certificate = {
                "kind": "rational_repaired_dual",
                "dual": repaired.__dict__,
                "objective_scaled": d,
            }
        for c in priced.columns:
            cat.columns[c.id] = c
        if priced.columns:
            master(min(0.5, time_limit * 0.02))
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
        if priced.complete and not priced.columns:
            final_dual = repaired
            break

    d = threshold = None
    if final_dual is not None and incumbent < upper and perf_counter() < search_end:
        d = final_dual.objective(areas, policy_budget, coordination_budget)
        threshold = (incumbent + 1) * scale - d
        closure = cat.price(final_dual, threshold, deadline=search_end)
        for c in closure.columns:
            cat.columns[c.id] = c
        closure_complete = closure.complete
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

    if incumbent < upper and perf_counter() < deadline:
        result = master(deadline - perf_counter())
        if closure_complete and result is not None and result.status == "OPTIMAL":
            upper = incumbent
            certificate = {
                "kind": "reduced_cost_integer_closure",
                "dual": final_dual.__dict__,
                "objective_scaled": d,
                "threshold_scaled": threshold,
                "closure_complete": True,
            }

    if incumbent > upper:
        raise ArithmeticError("invalid certified bound")

    return ColumnResult(
        incumbent,
        upper,
        "OPTIMAL" if incumbent == upper else "TIME_LIMIT",
        selected,
        policies,
        tuple(cat.columns.values()),
        cat.scores,
        history,
        certificate,
        perf_counter() - start,
    )
