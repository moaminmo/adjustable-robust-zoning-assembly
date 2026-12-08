import random
import pytest
from geopolicy.optimization import Candidate, Instance, solve_exhaustive
from geopolicy.certified_master import solve_certified_master


@pytest.mark.parametrize("seed", range(15))
def test_hints_and_external_bound_preserve_exact_finite_optimum(seed):
    rng = random.Random(seed)
    cs = tuple(
        Candidate(f"{a}:{m}:{r}", m << (2 * a), a, r, rng.randrange(50), m.bit_count() - 1)
        for a in range(2)
        for m in (1, 2, 3)
        for r in range(2)
    )
    ins = Instance(4, ((0, 1),) * 2, cs, rng.randrange(3), rng.randrange(3))
    reference = solve_exhaustive(ins)
    result = solve_certified_master(
        ins, (), (0, 0), reference.objective + 5, time_limit=10, workers=1
    )
    assert result.status == "OPTIMAL" and result.objective == reference.objective
