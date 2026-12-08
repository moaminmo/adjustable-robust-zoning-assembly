import random
from dataclasses import replace
import pytest
from geopolicy.optimization import Candidate, Instance, solve_exhaustive
from geopolicy.screening import solve_screened


@pytest.mark.parametrize("seed", range(30))
def test_screening_matches_independent_full_reference(seed):
    rng = random.Random(seed)
    cs = []
    scores = {}
    for area in range(2):
        for policy in range(2):
            for mask in (1, 2, 3):
                cid = f"{area}_{policy}_{mask}"
                value = rng.randrange(25)
                scores[cid] = value
                cs.append(
                    Candidate(
                        cid,
                        mask << (2 * area),
                        area,
                        policy,
                        value + rng.randrange(10),
                        mask.bit_count() - 1,
                    )
                )
    ins = Instance(4, ((0, 1), (0, 2)), tuple(cs), rng.randrange(4), rng.randrange(3))
    result = solve_screened(ins, lambda c: scores[c.id])
    full = replace(ins, candidates=tuple(replace(c, gain=scores[c.id]) for c in cs))
    assert result.solution.objective == solve_exhaustive(full).objective
    byid = {c.id: c for c in cs}
    for cid, ids in result.replacements.items():
        c = byid[cid]
        assert sum(scores[i] for i in ids) >= c.gain
        assert all(
            byid[i].area == c.area and byid[i].policy == c.policy and byid[i].coordination == 0
            for i in ids
        )


def test_bound_screen_skips_expensive_assembly():
    cs = (
        Candidate("a", 1, 0, 0, 10, 0),
        Candidate("b", 2, 0, 0, 12, 0),
        Candidate("ab", 3, 0, 0, 20, 1),
    )

    def oracle(c):
        assert c.id != "ab"
        return c.gain

    result = solve_screened(Instance(2, ((0,),), cs, 0, 1), oracle)
    assert result.solution.objective == 22 and result.replacements == {"ab": ("a", "b")}


def test_no_replacement_across_policies():
    cs = (
        Candidate("a", 1, 0, 0, 30, 0),
        Candidate("b", 2, 0, 0, 30, 0),
        Candidate("ab", 3, 0, 1, 20, 1),
    )
    result = solve_screened(Instance(2, ((0, 1),), cs, 1, 1), lambda c: c.gain)
    assert "ab" in result.evaluations


def test_invalid_bound_rejected():
    with pytest.raises(ValueError, match="upper bound"):
        solve_screened(Instance(1, ((0,),), (Candidate("a", 1, 0, 0, 2, 0),), 0, 0), lambda c: 3)
