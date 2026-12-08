import random
import pytest
from shapely.geometry import box
from geopolicy.corner_geometry import CornerRectangleOracle
from geopolicy.geometry import PlacementRules
from geopolicy.completion import PricingArea
from geopolicy.column_generation_area import solve_columns, ImplicitCatalogue, Dual
from geopolicy.optimization import Instance, Candidate, solve_cpsat
from geopolicy.topology import graph_masks, connected_sets


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("enabled", [True, False])
def test_fractional_area_pricing_and_coordination_repair(seed, enabled):
    rng = random.Random(seed)
    rules = PlacementRules(
        widths=(3, 6, 9),
        depths=(6, 12, 18),
        angles=(0, 90),
        fractions=(0.25, 0.5, 0.75),
    )
    areas = []
    full = []
    offset = 0
    for a in range(2):
        geoms = [box(6 * i, 0, 6 * i + 6, rng.randint(6, 20)) for i in range(3)]
        oracle = CornerRectangleOracle(geoms, (1, 0), rules)
        adj = graph_masks(3, [(0, 1), (1, 2)])
        areas.append(PricingArea(str(a), adj, oracle, (0, 1)))
        for mask in connected_sets(adj, 3):
            for r in range(2):
                c = Candidate(f"{a}:{mask}:{r}", mask, a, r, 10000, mask.bit_count() - 1)
                full.append(
                    Candidate(c.id, mask << offset, a, r, oracle.evaluate(c), c.coordination)
                )
        offset += 3
    budget = rng.randrange(3)
    coord = rng.randrange(5)
    truth = Instance(6, ((0, 1), (0, 1)), tuple(full), budget, coord)
    result = solve_columns(areas, 3, budget, coord, batch_size=1, use_area_bound=enabled)
    assert (
        result.status == "OPTIMAL"
        and result.objective == result.upper_bound == solve_cpsat(truth).objective
    )
    cert = result.certificate
    if cert:
        dual = Dual(**cert["dual"])
        kept = {c.id for c in result.columns}
        for c in full:
            if c.gain <= 0 or c.coordination > coord or c.policy > budget:
                continue
            mask = c.parcels >> (3 * c.area)
            rc = (
                c.gain * dual.scale
                - sum(dual.alpha[c.area][c.policy][i] for i in range(3) if mask & (1 << i))
                - dual.gamma * c.coordination
            )
            if cert["kind"] == "rational_repaired_dual":
                assert rc <= 0
            elif c.id not in kept:
                assert rc < cert["threshold_scaled"]


def test_partial_gamma_repair_does_not_depend_on_fractional_lp_tolerance():
    rules = PlacementRules(widths=(6, 12), depths=(12, 24), angles=(0,), fractions=(0.5,))
    oracle = CornerRectangleOracle(
        [box(0, 0, 6, 24), box(6, 0, 12, 24), box(12, 0, 18, 24)], (0,), rules
    )
    area = PricingArea("a", graph_masks(3, [(0, 1), (1, 2)]), oracle, (0,))
    cat = ImplicitCatalogue([area], 3, 0, 2)
    alpha = []
    for i in range(3):
        c = cat.exact(0, 1 << i, 0)
        cat.columns[c.id] = c
        alpha.append(c.gain * 1000000)
    dual = Dual(((tuple(alpha),),), 0, 0, 1000000)
    result = cat.price(dual, 1, deadline=float("inf"), batch_limit=1)
    gamma = result.stats["coordination_repair"]
    for mask in connected_sets(area.adj, 3):
        c = cat.exact(0, mask, 0)
        assert (
            c.gain * dual.scale
            <= sum(alpha[i] for i in range(3) if mask & (1 << i)) + gamma * c.coordination
        )


@pytest.mark.parametrize("seed", range(15))
def test_all_priced_columns_under_arbitrary_duals_and_rounding(seed):
    rng = random.Random(seed)
    geoms = [box(i * 5.123, 0, i * 5.123 + 5.123, 6 + rng.random() * 12) for i in range(5)]
    rules = PlacementRules(
        widths=(3, 6, 9),
        depths=(6, 9, 12),
        angles=(0, 45, 90),
        fractions=(0.25, 0.5, 0.75),
    )
    area = PricingArea(
        "a",
        graph_masks(5, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2)]),
        CornerRectangleOracle(geoms, (1, 0), rules),
    )
    cat = ImplicitCatalogue([area], 4, 1, 3)
    scale = 1000000
    dual = Dual(
        (
            (
                tuple(rng.randrange(60 * scale) for _ in range(5)),
                tuple(rng.randrange(60 * scale) for _ in range(5)),
            ),
        ),
        rng.randrange(scale),
        rng.randrange(10 * scale),
        scale,
    )
    threshold = rng.randint(-50, 30) * scale
    found = cat.price(dual, threshold, deadline=float("inf"))
    expected = set()
    actual_max = 0
    for mask in connected_sets(area.adj, 4):
        for r in range(2):
            c = cat.exact(0, mask, r)
            rc = (
                c.gain * scale
                - sum(dual.alpha[0][r][i] for i in range(5) if mask & (1 << i))
                - (mask.bit_count() - 1) * dual.gamma
            )
            actual_max = max(actual_max, rc)
            if c.gain > 0 and rc >= threshold:
                expected.add(c.id)
    assert found.complete and {c.id for c in found.columns} == expected
    assert found.maximum_rc_upper >= actual_max
