import random
from dataclasses import replace
import pytest
from shapely.geometry import box
from geopolicy.geometry import PlacementRules
from geopolicy.corner_geometry import CornerRectangleOracle
from geopolicy.capacity import CapacityOracle, Typology
from geopolicy.completion import PricingArea
from geopolicy.column_generation_frontier import (
    ImplicitCatalogue,
    Dual,
    repair_frontier,
    solve_columns,
)
from geopolicy.column_generation_anytime import solve_columns as solve_anytime
from geopolicy.support_bounds import support_bound
from geopolicy.optimization import Instance, Candidate, solve_cpsat
from geopolicy.topology import graph_masks, connected_sets


def example(seed, capacity=False):
    rng = random.Random(seed)
    areas = []
    cs = []
    rules = PlacementRules(
        widths=(3, 6, 9),
        depths=(6, 12, 18),
        angles=(0, 90),
        fractions=(0.25, 0.5, 0.75),
    )
    for a in range(2):
        geoms = [box(6 * i, 0, 6 * i + 6, rng.randint(6, 25)) for i in range(3)]
        oracle = CornerRectangleOracle(geoms, (1, 0), rules)
        if capacity:
            oracle = CapacityOracle(
                oracle,
                (Typology(2000, 6, 800, 60), Typology(3000, 9, 800, 60)),
                tuple(rng.randrange(4) for _ in geoms),
            )
        adj = graph_masks(3, [(0, 1), (1, 2)])
        areas.append(PricingArea(str(a), adj, oracle, (0, 1)))
        for mask in connected_sets(adj, 3):
            for r in range(2):
                c = Candidate(f"{a}:{mask}:{r}", mask, a, r, 10000, mask.bit_count() - 1)
                cs.append(replace(c, parcels=mask << (3 * a), gain=oracle.evaluate(c)))
    return areas, tuple(cs)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("capacity", [False, True])
def test_support_bound_for_every_policy_and_coordination_budget(seed, capacity):
    areas, cs = example(seed, capacity)
    for budget in range(3):
        for coord in range(5):
            cat = ImplicitCatalogue(areas, 3, budget, coord)
            for a, area in enumerate(areas):
                for r, cost in enumerate(area.costs):
                    if cost <= budget:
                        for i in range(3):
                            cat.exact(a, 1 << i, r)
            upper = support_bound(cat)["upper_bound"]
            optimum = solve_cpsat(Instance(6, ((0, 1), (0, 1)), cs, budget, coord)).objective
            assert upper >= optimum
            if coord == 0:
                assert upper == optimum


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("partial", [True, False])
def test_root_frontier_repair_covers_even_unvisited_columns(seed, partial):
    areas, cs = example(seed)
    rng = random.Random(seed)
    scale = 1000000
    cat = ImplicitCatalogue(areas, 3, 1, 3)
    dual = Dual(
        tuple(
            tuple(tuple(rng.randrange(100 * scale) for _ in range(3)) for _ in range(2))
            for _ in areas
        ),
        0,
        rng.randrange(5 * scale),
        scale,
    )
    priced = cat.price(
        dual,
        rng.randrange(-30, 50) * scale,
        deadline=float("inf"),
        batch_limit=1 if partial else None,
    )
    repaired = repair_frontier(dual, priced, areas, 1, 3)
    assert repaired.objective(areas, 1, 3) <= dual.repair(
        max(0, priced.maximum_rc_upper)
    ).objective(areas, 1, 3)
    for c in cs:
        mask = c.parcels >> (3 * c.area)
        assert (
            c.gain * scale
            <= sum(repaired.alpha[c.area][c.policy][i] for i in range(3) if mask & (1 << i))
            + repaired.gamma * c.coordination
        )


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("capacity", [False, True])
def test_full_solver_matches_independent_cpsat(seed, capacity):
    areas, cs = example(seed, capacity)
    budget = seed % 3
    coord = seed % 5
    result = solve_columns(areas, 3, budget, coord, batch_size=2)
    truth = solve_cpsat(Instance(6, ((0, 1), (0, 1)), cs, budget, coord)).objective
    assert result.status == "OPTIMAL" and result.objective == result.upper_bound == truth


def test_repair_with_no_search_time_still_covers_complete_universe():
    areas, cs = example(0)
    cat = ImplicitCatalogue(areas, 3, 1, 3)
    dual = Dual(tuple(((0, 0, 0), (0, 0, 0)) for _ in areas), 0, 0, 1000000)
    priced = cat.price(dual, 1, deadline=0)
    assert not priced.complete and priced.stats["nodes"] == 0
    repaired = repair_frontier(dual, priced, areas, 1, 3)
    for c in cs:
        mask = c.parcels >> (3 * c.area)
        assert (
            c.gain * dual.scale
            <= sum(repaired.alpha[c.area][c.policy][i] for i in range(3) if mask & (1 << i))
            + repaired.gamma * c.coordination
        )


@pytest.mark.parametrize("seed", range(12))
def test_anytime_slices_preserve_exact_integer_answer(seed):
    areas, cs = example(seed, capacity=seed % 2 == 0)
    budget = seed % 3
    coord = seed % 5
    result = solve_anytime(areas, 3, budget, coord, batch_size=1, pricing_slice_seconds=0.002)
    reference = solve_cpsat(Instance(6, ((0, 1), (0, 1)), cs, budget, coord))
    assert (
        result.status == "OPTIMAL" and result.objective == result.upper_bound == reference.objective
    )
