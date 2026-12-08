"""Minimum-budget inverse search using implicit column generation."""

from dataclasses import dataclass
from math import ceil, log2
from time import perf_counter
from .column_generation import solve_columns
from .completion import PricingArea


class BaselineView:
    """Restricts a geometry oracle to package 0 (baseline clearance)."""

    def __init__(self, oracle):
        self.oracle = oracle
        self.clearances = oracle.clearances[:1]

    def __getattr__(self, name: str):
        return getattr(self.oracle, name)


@dataclass
class InverseColumnResult:
    status: str
    baseline: int | None
    target: int | None
    minimum_budget_lower: int
    minimum_budget_upper: int | None
    solution: object
    queries: list
    seconds: float


def solve_inverse_columns(
    areas,
    k: int,
    coordination_budget: int,
    target_increase: int,
    *,
    time_limit: float = 180,
    batch_size: int = 64,
) -> InverseColumnResult:
    """Binary search for the minimum reform budget certifying ``baseline + target_increase``."""
    if type(target_increase) is not int or target_increase < 0 or time_limit <= 0:
        raise ValueError("nonnegative integer target increase and positive time required")

    start = perf_counter()
    deadline = start + time_limit
    high = sum(max(a.costs) for a in areas)
    allowance = time_limit / (ceil(log2(high + 1)) + 3)
    queries = []

    def forward(group, budget: int, kind: str):
        result = solve_columns(
            group,
            k,
            budget,
            coordination_budget,
            time_limit=max(1e-9, min(allowance, deadline - perf_counter())),
            batch_size=batch_size,
        )
        queries.append(
            {
                "kind": kind,
                "budget": budget,
                "objective": result.objective,
                "upper_bound": result.upper_bound,
                "status": result.status,
                "seconds": result.seconds,
            }
        )
        return result

    baseline_areas = [PricingArea(a.key, a.adj, BaselineView(a.oracle), (0,)) for a in areas]
    baseline = forward(baseline_areas, 0, "baseline")
    if baseline.status != "OPTIMAL":
        return InverseColumnResult(
            "BASELINE_UNRESOLVED",
            None,
            None,
            0,
            None,
            None,
            queries,
            perf_counter() - start,
        )

    target = baseline.objective + target_increase
    if target_increase == 0:
        return InverseColumnResult(
            "OPTIMAL",
            baseline.objective,
            target,
            0,
            0,
            baseline,
            queries,
            perf_counter() - start,
        )

    result = forward(areas, high, "reachability")
    if result.upper_bound < target:
        return InverseColumnResult(
            "INFEASIBLE",
            baseline.objective,
            target,
            high + 1,
            None,
            None,
            queries,
            perf_counter() - start,
        )

    best = result if result.objective >= target else None
    low = 0
    upper = high if best is not None else None
    if best is not None:
        right = high - 1
        while low <= right and perf_counter() < deadline:
            middle = (low + right) // 2
            result = forward(areas, middle, "budget_search")
            if result.objective >= target:
                upper = middle
                best = result
                right = middle - 1
            elif result.upper_bound < target:
                low = middle + 1
            else:
                break

    status = "OPTIMAL" if upper is not None and low == upper else "UNRESOLVED"
    return InverseColumnResult(
        status,
        baseline.objective,
        target,
        low,
        upper,
        best,
        queries,
        perf_counter() - start,
    )
