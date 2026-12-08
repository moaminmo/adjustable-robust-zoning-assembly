from dataclasses import replace
import random
import pytest
from shapely.geometry import box
from geopolicy.fast_geometry import FastRectangleOracle
from geopolicy.completion import PricingArea
from geopolicy.inverse_columns import solve_inverse_columns
from geopolicy.optimization import Candidate, Instance, solve_exhaustive
from geopolicy.topology import graph_masks


class Scores(FastRectangleOracle):
    def __init__(self, truth):
        super().__init__([box(0, 0, 12, 12)], (2, 1))
        self.truth = truth

    def coarse_upper_bound(self, *args):
        return 100

    def evaluate(self, c):
        return self.truth[c.policy]


@pytest.mark.parametrize("seed", range(12))
def test_inverse_minimum_and_infeasibility_against_exhaustive(seed):
    rng = random.Random(seed)
    areas = []
    cs = []
    for a in range(3):
        scores = (rng.randrange(30), rng.randrange(100))
        costs = (0, rng.randrange(1, 4))
        areas.append(PricingArea(str(a), graph_masks(1, []), Scores(scores), costs))
        cs.extend(Candidate(f"{a}:1:{r}", 1 << a, a, r, scores[r], 0) for r in range(2))
    ins = Instance(3, tuple(a.costs for a in areas), tuple(cs), 0, 0)
    baseline = solve_exhaustive(
        replace(ins, candidates=tuple(c for c in cs if c.policy == 0))
    ).objective
    increase = rng.randrange(80)
    maximum = sum(max(a.costs) for a in areas)
    expected = next(
        (
            b
            for b in range(maximum + 1)
            if solve_exhaustive(replace(ins, policy_budget=b)).objective >= baseline + increase
        ),
        None,
    )
    result = solve_inverse_columns(areas, 1, 0, increase, time_limit=20)
    assert result.baseline == baseline and result.target == baseline + increase
    if expected is None:
        assert result.status == "INFEASIBLE"
    else:
        assert result.status == "OPTIMAL"
        assert result.minimum_budget_lower == result.minimum_budget_upper == expected


def test_baseline_timeout_does_not_fabricate_target():
    area = PricingArea("a", graph_masks(1, []), Scores((10, 20)))
    result = solve_inverse_columns([area], 1, 0, 10, time_limit=1e-9)
    assert result.status == "BASELINE_UNRESOLVED" and result.target is None
