from dataclasses import replace
import random
import pytest
from geopolicy.optimization import (
    Candidate,
    Instance,
    solve_exhaustive,
    solve_cpsat,
    _selection_value,
)
from geopolicy.decomposition import solve_decomposed


@pytest.mark.parametrize("seed", range(35))
def test_decomposition_independent_references(seed):
    rng = random.Random(seed)
    candidates = []
    for area in range(3):
        for index in range(4):
            mask = rng.randint(1, 7) << (3 * area)
            candidates.append(
                Candidate(
                    f"{area}_{index}",
                    mask,
                    area,
                    rng.randrange(2),
                    rng.randint(-2, 30),
                    rng.randrange(4),
                )
            )
    ins = Instance(
        9,
        ((0, 2), (0, 1), (0, 3)),
        tuple(candidates),
        rng.randrange(7),
        rng.randrange(6),
    )
    result = solve_decomposed(ins)
    assert result.objective == solve_exhaustive(ins).objective == solve_cpsat(ins).objective
    chosen = [c for c in candidates if c.id in result.selected]
    assert _selection_value(ins, chosen)[0] == result.objective
    assert len(result.policies) == 3


def test_shared_cost_once_and_global_competition():
    cs = (
        Candidate("a", 1, 0, 1, 10, 0),
        Candidate("b", 2, 0, 1, 11, 0),
        Candidate("c", 4, 1, 1, 19, 0),
    )
    ins = Instance(3, ((0, 1), (0, 1)), cs, 1, 0)
    assert solve_decomposed(ins).objective == 21
    assert solve_decomposed(replace(ins, policy_budget=2)).objective == 40


def test_reject_cross_area_parcel_conflicts():
    ins = Instance(
        1,
        ((0,), (0,)),
        (Candidate("a", 1, 0, 0, 1, 0), Candidate("b", 1, 1, 0, 1, 0)),
        0,
        0,
    )
    with pytest.raises(ValueError, match="parcel-disjoint"):
        solve_decomposed(ins)


def test_empty_instance():
    assert solve_decomposed(Instance(0, (), (), 0, 0)).objective == 0
