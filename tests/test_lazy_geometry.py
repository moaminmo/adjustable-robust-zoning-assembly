from dataclasses import replace
import random
import pytest
from shapely.geometry import box, Polygon
from geopolicy.geometry import RectangleOracle, PlacementRules
from geopolicy.lazy_geometry import solve_lazy
from geopolicy.optimization import Candidate, Instance, solve_exhaustive


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("extra_batch", [0, 4, 16])
def test_lazy_matches_independent_full_scores(seed, extra_batch):
    rng = random.Random(seed)
    cs = tuple(
        Candidate(
            str(i),
            rng.randrange(1, 32),
            rng.randrange(2),
            rng.randrange(2),
            rng.randrange(1, 30),
            rng.randrange(3),
        )
        for i in range(10)
    )
    truth = {c.id: rng.randrange(c.gain + 1) for c in cs}
    ins = Instance(5, ((0, 1), (0, 2)), cs, 2, 3)
    actual = replace(ins, candidates=tuple(replace(c, gain=truth[c.id]) for c in cs))
    result = solve_lazy(ins, lambda c: truth[c.id], extra_batch=extra_batch)
    assert result.status == "OPTIMAL"
    assert result.objective == result.upper_bound == solve_exhaustive(actual).objective
    assert sum(truth[cid] for cid in result.selected) == result.objective


def test_bad_oracle_is_rejected():
    ins = Instance(1, ((0,),), (Candidate("a", 1, 0, 0, 1, 0),), 0, 0)
    with pytest.raises(ValueError, match="upper bound"):
        solve_lazy(ins, lambda c: 2)


def test_lazy_can_avoid_expensive_overlapping_option():
    ins = Instance(
        2,
        ((0,),),
        (
            Candidate("a", 1, 0, 0, 100, 0),
            Candidate("b", 2, 0, 0, 100, 0),
            Candidate("dominated", 3, 0, 0, 199, 0),
        ),
        0,
        0,
    )
    called = []

    def oracle(c):
        called.append(c.id)
        return c.gain

    result = solve_lazy(ins, oracle)
    assert result.objective == 200
    assert "dominated" not in called


@pytest.mark.parametrize("seed", range(8))
def test_relaxation_keeps_same_anchor_catalogue(seed):
    parcel = Polygon([(0, 0), (28, 0), (28, 12 + seed), (12, 12 + seed), (12, 30), (0, 30)])
    oracle = RectangleOracle([parcel], clearances=(2, 1))
    a = Candidate("a", 1, 0, 0, oracle.upper_bound(1, 0), 0)
    b = Candidate("b", 1, 0, 1, oracle.upper_bound(1, 1), 0)
    assert oracle.evaluate(b) >= oracle.evaluate(a)


@pytest.mark.parametrize("cut", [7, 11, 16, 22])
def test_finer_catalogue_contains_standard(cut):
    parcel = Polygon([(0, 0), (32, 0), (32, cut), (14, cut), (14, 35), (0, 35)])
    standard = RectangleOracle([parcel], clearances=(1,))
    fine = RectangleOracle(
        [parcel],
        clearances=(1,),
        rules=PlacementRules(
            angles=tuple(range(0, 180, 15)), fractions=(0.125, 0.25, 0.5, 0.75, 0.875)
        ),
    )
    c = Candidate("p", 1, 0, 0, 10000, 0)
    assert fine.evaluate(c) >= standard.evaluate(c)


def test_coarse_bound_needs_no_overlay_geometry():
    oracle = RectangleOracle([box(0, 0, 8, 20), box(8, 0, 16, 20)])
    assert oracle.coarse_upper_bound(3, 0) > 0
    assert oracle.envelopes == {} and oracle.sites == {}


def test_known_rectangle_and_assembly_rescue():
    rules = PlacementRules(widths=(6,), depths=(9,), angles=(0,), fractions=(0.5,))
    oracle = RectangleOracle([box(0, 0, 4, 12), box(4, 0, 8, 12)], clearances=(0,), rules=rules)
    single = Candidate("single", 1, 0, 0, 0, 0)
    joined = Candidate("joined", 3, 0, 0, 54, 1)
    assert oracle.evaluate(single) == 0
    assert oracle.evaluate(joined) == 54
    assert oracle.upper_bound(1, 0) == 0
    assert oracle.upper_bound(3, 0) == 54


@pytest.mark.parametrize("seed", range(12))
def test_geometric_upper_against_full_catalogue(seed):
    rng = random.Random(seed)
    cut = rng.randrange(4, 15)
    parcel = Polygon([(0, 0), (30, 0), (30, cut), (cut, cut), (cut, 30), (0, 30)])
    oracle = RectangleOracle([parcel], clearances=(0, 1, 2))
    for policy in range(3):
        c = Candidate(str(policy), 1, 0, policy, oracle.upper_bound(1, policy), 0)
        assert oracle.coarse_upper_bound(1, policy) >= c.gain
        assert oracle.evaluate(c) <= c.gain
        w = oracle.witnesses[c.id]
        if w:
            from shapely import from_wkt

            assert from_wkt(w["envelope_wkt"]).covers(from_wkt(w["rectangle_wkt"]))
