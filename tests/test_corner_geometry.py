import random
import pytest
from shapely.geometry import Polygon, box
from geopolicy.geometry import RectangleOracle, PlacementRules
from geopolicy.corner_geometry import CornerRectangleOracle
from geopolicy.optimization import Candidate


@pytest.mark.parametrize("seed", range(20))
def test_batch_corner_filter_matches_independent_full_scan(seed):
    rng = random.Random(seed)
    # Holes and concavity specifically invalidate corner tests as sufficiency.
    outer = box(0, 0, 35, 40)
    hole = box(10, 12, 25, 25)
    holed = Polygon(outer.exterior.coords, [hole.exterior.coords])
    cut = rng.randrange(8, 25)
    concave = Polygon([(40, 0), (70, 0), (70, cut), (55, cut), (55, 40), (40, 40)])
    rules = PlacementRules(
        widths=(6, 12, 24, 36),
        depths=(9, 18, 36),
        angles=(0, 30, 60, 90),
        fractions=(0.25, 0.5, 0.75),
    )
    old = RectangleOracle([holed, concave], (0, 1, 3), rules)
    new = CornerRectangleOracle([holed, concave], (0, 1, 3), rules)
    for mask in (1, 2, 3):
        for p in range(3):
            c = Candidate(f"{mask}:{p}", mask, 0, p, 10000, mask.bit_count() - 1)
            assert old.evaluate(c) == new.evaluate(c)
            assert old.witnesses[c.id] == new.witnesses[c.id]


def test_corner_inside_hole_does_not_replace_polygon_test():
    outer = box(0, 0, 20, 20)
    hole = box(8, 8, 12, 12)
    site = Polygon(outer.exterior.coords, [hole.exterior.coords])
    rules = PlacementRules(widths=(18,), depths=(18,), angles=(0,), fractions=(0.5,))
    oracle = CornerRectangleOracle([site], (0,), rules)
    assert oracle.evaluate(Candidate("a", 1, 0, 0, 324, 0)) == 0
