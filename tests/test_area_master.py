import random
import pytest
from geopolicy.optimization import Candidate, Instance, solve_exhaustive
from geopolicy.area_master import solve_area_master


@pytest.mark.parametrize("seed", range(20))
def test_resource_decomposition_matches_global_exhaustive_search(seed):
    rng = random.Random(seed)
    cs = tuple(
        Candidate(f"{a}:{m}:{r}", m << (2 * a), a, r, rng.randrange(40), m.bit_count() - 1)
        for a in range(2)
        for m in (1, 2, 3)
        for r in range(2)
    )
    ins = Instance(4, ((0, 1), (0, 2)), cs, rng.randrange(4), rng.randrange(3))
    result = solve_area_master(ins, workers=1)
    assert result.objective == result.upper_bound == solve_exhaustive(ins).objective
