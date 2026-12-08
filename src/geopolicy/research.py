"""Public entry points for geometry-aware assembly pricing and robust policy optimization."""

from .capacity import CapacityOracle, Typology
from .column_generation import solve_columns as solve_completion
from .column_generation_anytime import solve_columns as solve_anytime
from .column_generation_area import solve_columns as solve_area_bound
from .completion import PricingArea
from .corner_geometry import CornerRectangleOracle
from .geometry import PlacementRules
from .inverse_columns import solve_inverse_columns
from .robust_policy import Scenario, evaluate_policy, solve_robust_inverse


def solve(
    areas,
    max_assembly: int,
    policy_budget: int,
    coordination_budget: int,
    *,
    method: str = "completion",
    **options,
):
    """Run one of the implicit assembly column-generation backends."""
    backends = {
        "completion": solve_completion,
        "area_bound": solve_area_bound,
        "anytime": solve_anytime,
    }
    if method not in backends:
        raise ValueError(f"unknown research method: {method}")
    return backends[method](areas, max_assembly, policy_budget, coordination_budget, **options)


__all__ = [
    "PricingArea",
    "Typology",
    "CapacityOracle",
    "CornerRectangleOracle",
    "PlacementRules",
    "solve",
    "solve_inverse_columns",
    "Scenario",
    "solve_robust_inverse",
    "evaluate_policy",
]
