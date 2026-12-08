"""Warm-started dual repair and reduced-cost closure for large instances."""

from dataclasses import replace
from time import perf_counter
from .column_generation_frontier import (
    ColumnResult,
    ImplicitCatalogue,
    repair_frontier,
    restricted_lp,
)
from .optimization import solve_cpsat


def singleton_split(cat: ImplicitCatalogue, dual, priced):
    """Split unresolved root entries so descendants carry coordination ``q >= 1``."""
    records = []
    for a, r, root, q, upper in priced.frontier:
        cid = cat.identity(a, 1 << root, r)
        if q == 0 and cid in cat.scores:
            records.append((a, r, root, 0, cat.scores[cid] * dual.scale - dual.alpha[a][r][root]))
            records.append((a, r, root, 1, upper))
        else:
            records.append((a, r, root, q, upper))
    return replace(priced, frontier=tuple(records))


def certify(
    areas,
    k: int,
    budget: int,
    coordination: int,
    seed_scores: dict,
    *,
    time_limit: float = 600,
    known_upper: int | None = None,
    batch_size: int = 1024,
) -> ColumnResult:
    """Close remaining dual/primal gaps from pre-evaluated exact score caches."""
    start = perf_counter()
    deadline = start + time_limit
    scale = 1_000_000
    cat = ImplicitCatalogue(areas, k, budget, coordination)

    for cid, score in seed_scores.items():
        a, mask, r = map(int, cid.split(":"))
        if (
            mask.bit_count() > k
            or mask.bit_count() - 1 > coordination
            or areas[a].costs[r] > budget
        ):
            continue
        if type(score) is not int or score < 0:
            raise ValueError("validated nonnegative integer seed scores required")
        cat.scores[cid] = score
        if score > 0:
            cat.columns[cid] = cat.exact(a, mask, r)

    for a, area in enumerate(areas):
        for r, cost in enumerate(area.costs):
            if cost > budget:
                continue
            for i in range(len(area.adj)):
                cand = cat.exact(a, 1 << i, r)
                if cand.gain > 0:
                    cat.columns[cand.id] = cand

    incumbent = 0
    selected = ()
    policies = (0,) * len(areas)
    history = []
    certificate = {}
    upper = (
        sum(len(a.adj) * int(a.oracle.values[0]) for a in areas)
        if known_upper is None
        else known_upper
    )

    def master(seconds: float):
        nonlocal incumbent, selected, policies
        if perf_counter() >= deadline:
            return None
        try:
            result = solve_cpsat(
                cat.instance(),
                time_limit=max(0.001, min(seconds, deadline - perf_counter())),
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

    master(3.0)
    final_dual = None
    while perf_counter() < deadline - 2 and incumbent < upper:
        try:
            lp, dual = restricted_lp(cat, deadline - perf_counter(), scale)
        except TimeoutError:
            break
        priced = cat.price(
            dual,
            1,
            deadline=min(deadline - 2, perf_counter() + 10),
            batch_limit=batch_size,
        )
        repaired = repair_frontier(
            dual, singleton_split(cat, dual, priced), areas, budget, coordination
        )
        d = repaired.objective(areas, budget, coordination)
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
            master(1.0)
        history.append(
            {
                "phase": "pricing",
                "restricted_lp": lp,
                "incumbent": incumbent,
                "upper_bound": upper,
                "complete": priced.complete,
                "new_columns": len(priced.columns),
                "master_columns": len(cat.columns),
                "stats": priced.stats,
                "elapsed_seconds": perf_counter() - start,
            }
        )
        if priced.complete and not priced.columns:
            final_dual = repaired
            break

    if final_dual is not None and incumbent < upper and perf_counter() < deadline:
        d = final_dual.objective(areas, budget, coordination)
        threshold = (incumbent + 1) * scale - d
        closure = cat.price(final_dual, threshold, deadline=deadline - 1)
        for c in closure.columns:
            cat.columns[c.id] = c
        history.append(
            {
                "phase": "integer_closure",
                "complete": closure.complete,
                "threshold_scaled": threshold,
                "new_columns": len(closure.columns),
                "stats": closure.stats,
                "elapsed_seconds": perf_counter() - start,
            }
        )
        if closure.complete:
            result = master(deadline - perf_counter())
            if result is not None and result.status == "OPTIMAL":
                upper = incumbent
                certificate = {
                    "kind": "reduced_cost_integer_closure",
                    "dual": final_dual.__dict__,
                    "objective_scaled": d,
                    "threshold_scaled": threshold,
                    "closure_complete": True,
                }

    if incumbent < upper:
        master(deadline - perf_counter())
    if incumbent > upper:
        raise ArithmeticError("certificate below feasible objective")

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
