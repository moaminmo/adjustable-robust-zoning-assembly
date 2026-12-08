import pytest
from shapely.geometry import box
from geopolicy.geometry import PlacementRules
from geopolicy.corner_geometry import CornerRectangleOracle
from geopolicy.capacity import Typology, CapacityOracle
from geopolicy.optimization import Candidate
from geopolicy.completion import PricingArea
from geopolicy.column_generation import solve_columns
from geopolicy.topology import graph_masks


def test_observed_demolition_is_not_gross_capacity():
    geometry = CornerRectangleOracle(
        [box(0, 0, 20, 20)],
        (0,),
        PlacementRules(widths=(18,), depths=(18,), angles=(0,), fractions=(0.5,)),
    )
    oracle = CapacityOracle(geometry, [Typology(1000, 2, 1000, 50)], [6])
    c = Candidate("a", 1, 0, 0, 100, 0)
    assert oracle.evaluate(c) == 2  # min(648,400)/50 = 8 gross, less 6 observed.
    assert oracle.witnesses["a"]["gross_modeled_units"] == 8
    assert oracle.witnesses["a"]["observed_units_removed"] == 6


def test_floors_far_and_net_policy_alternatives_are_jointly_respected():
    geometry = CornerRectangleOracle(
        [box(0, 0, 20, 20)],
        (0, 0),
        PlacementRules(widths=(18,), depths=(18,), angles=(0,), fractions=(0.5,)),
    )
    oracle = CapacityOracle(
        geometry, [Typology(1000, 2, 1000, 50), Typology(2000, 3, 1000, 50)], [6]
    )
    area = PricingArea("a", graph_masks(1, []), oracle, (0, 1))
    assert solve_columns([area], 1, 0, 0).objective == 2
    assert solve_columns([area], 1, 1, 0).objective == 10  # min(972,800)/50 - 6


def test_missing_stock_rejected_and_negative_net_can_be_retained():
    geometry = CornerRectangleOracle([box(0, 0, 20, 20)], (0,))
    with pytest.raises(ValueError, match="missing"):
        CapacityOracle(geometry, [Typology(1000, 2)], [None])
    oracle = CapacityOracle(geometry, [Typology(1000, 2)], [100])
    assert oracle.evaluate(Candidate("a", 1, 0, 0, 100, 0)) == 0
