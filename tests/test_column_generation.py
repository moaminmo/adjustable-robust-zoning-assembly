import random
import pytest
from shapely.geometry import box, Polygon
from geopolicy.geometry import RectangleOracle, PlacementRules
from geopolicy.fast_geometry import FastRectangleOracle
from geopolicy.completion import PricingArea, CompletionTree
from geopolicy.column_generation import solve_columns, ImplicitCatalogue, Dual
from geopolicy.optimization import (
    Candidate,
    Instance,
    solve_cpsat,
    solve_exhaustive,
    _selection_value,
)
from geopolicy.topology import graph_masks, connected_sets


@pytest.mark.parametrize("seed", range(12))
def test_native_optimization_preserves_full_reference(seed):
    rng = random.Random(seed)
    cut = rng.randint(4, 19)
    geoms = [
        Polygon([(0, 0), (32, 0), (32, cut), (cut, cut), (cut, 31), (0, 31)]),
        box(32, 0, 41, 25),
    ]
    rules = PlacementRules(widths=(6, 12, 24), depths=(9, 18), angles=tuple(range(0, 180, 30)))
    original = RectangleOracle(geoms, (0, 1, 3), rules)
    fast = FastRectangleOracle(geoms, (0, 1, 3), rules)
    for mask in (1, 2, 3):
        for policy in range(3):
            c = Candidate(f"{mask}:{policy}", mask, 0, policy, 10000, 0)
            assert original.evaluate(c) == fast.evaluate(c)
            assert original.witnesses[c.id] == fast.witnesses[c.id]
            assert original.upper_bound(mask, policy) == fast.upper_bound(mask, policy)


@pytest.mark.parametrize("seed", range(12))
def test_completion_bound_contains_every_permitted_completion(seed):
    rng = random.Random(seed)
    n = 5
    adj = graph_masks(n, [(i, j) for i in range(n) for j in range(i) if rng.random() < 0.6])
    geoms = [box(12 * i, 0, 12 * i + rng.randint(5, 14), rng.randint(10, 40)) for i in range(n)]
    oracle = FastRectangleOracle(geoms, (0, 1))
    tree = CompletionTree(PricingArea("a", adj, oracle), 4)
    masks = list(connected_sets(adj, 4))
    for s in masks:
        for t in masks:
            if s & t == s and (s & -s) == (t & -t):
                assert t & ~tree.reachable(s) == 0
                assert tree.upper(s) >= oracle.coarse_upper_bound(t, 0)
    assert oracle.sites == {} and oracle.envelopes == {}


class RandomOracle(FastRectangleOracle):
    def __init__(self, truth):
        super().__init__(
            [box(0, 0, 20, 20), box(20, 0, 40, 20)],
            (2, 1),
            PlacementRules(widths=(10,), depths=(10,), angles=(0,)),
        )
        self.truth = truth

    def metadata_upper(self, *args):
        return 100

    def coarse_upper_bound(self, *args):
        return 100

    def evaluate(self, c):
        self.calls += 1
        return self.truth[c.parcels, c.policy]


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("completion", [True, False])
def test_implicit_integer_solution_and_rational_certificate(seed, completion):
    rng = random.Random(seed)
    areas = []
    cs = []
    for a in range(2):
        truth = {(m, p): rng.randrange(101) for m in (1, 2, 3) for p in range(2)}
        oracle = RandomOracle(truth)
        costs = (0, rng.randint(1, 3))
        areas.append(PricingArea(str(a), graph_masks(2, [(0, 1)]), oracle, costs))
        cs.extend(
            Candidate(f"{a}:{m}:{p}", m << (2 * a), a, p, truth[m, p], m.bit_count() - 1)
            for m in (1, 2, 3)
            for p in range(2)
        )
    budget = rng.randrange(6)
    coord = rng.randrange(3)
    full = Instance(4, tuple(a.costs for a in areas), tuple(cs), budget, coord)
    result = solve_columns(areas, 2, budget, coord, batch_size=2, use_completion_bound=completion)
    assert result.status == "OPTIMAL"
    assert (
        result.objective
        == result.upper_bound
        == solve_exhaustive(full).objective
        == solve_cpsat(full).objective
    )
    assert _selection_value(full, [c for c in cs if c.id in result.selected])[0] == result.objective
    cert = result.certificate
    if cert:
        dual = Dual(**cert["dual"])
        assert dual.objective(areas, budget, coord) >= result.objective * dual.scale
        kept = {c.id for c in result.columns}
        for c in cs:
            if c.gain <= 0 or areas[c.area].costs[c.policy] > budget or c.coordination > coord:
                continue
            mask = c.parcels >> (2 * c.area)
            rc = (
                c.gain * dual.scale
                - sum(dual.alpha[c.area][c.policy][i] for i in range(2) if mask & (1 << i))
                - c.coordination * dual.gamma
            )
            if cert["kind"] == "rational_repaired_dual":
                assert rc <= 0
            elif c.id not in kept:
                assert rc < cert["threshold_scaled"]


def test_partial_pricing_repairs_dual_for_all_unvisited_columns():
    area = PricingArea(
        "a",
        graph_masks(2, [(0, 1)]),
        RandomOracle({(m, p): 80 for m in (1, 2, 3) for p in range(2)}),
    )
    cat = ImplicitCatalogue([area], 2, 1, 1)
    zero = Dual((((0, 0), (0, 0)),), 0, 0, 1000000)
    result = cat.price(zero, 1, deadline=float("inf"), batch_limit=1)
    assert not result.complete
    repaired = zero.repair(result.maximum_rc_upper)
    for mask in (1, 2, 3):
        for p in range(2):
            assert (
                sum(repaired.alpha[0][p][i] for i in range(2) if mask & (1 << i)) >= 80 * zero.scale
            )


def test_timeout_has_valid_bound_and_no_fake_optimality():
    area = PricingArea(
        "a",
        graph_masks(2, [(0, 1)]),
        RandomOracle({(m, p): 80 for m in (1, 2, 3) for p in range(2)}),
    )
    result = solve_columns([area], 2, 1, 1, time_limit=1e-9)
    assert result.status == "TIME_LIMIT" and result.objective <= 160 <= result.upper_bound
