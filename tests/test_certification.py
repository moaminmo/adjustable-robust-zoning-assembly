"""Complete tiny universes check warm continuation and interrupted dual repair."""

import random
import pytest
from test_column_generation import RandomOracle
from geopolicy.certification import certify, singleton_split
from geopolicy.column_generation_frontier import (
    ImplicitCatalogue,
    Dual,
    repair_frontier,
)
from geopolicy.completion import PricingArea
from geopolicy.optimization import Candidate, Instance, solve_exhaustive
from geopolicy.topology import graph_masks, vertices


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("warm", (False, True))
def test_warm_certification_matches_exhaustive_full_universe(seed, warm):
    rng = random.Random(seed)
    areas = []
    columns = []
    scores = {}
    for a in range(2):
        truth = {(m, r): rng.randrange(101) for m in (1, 2, 3) for r in range(2)}
        areas.append(
            PricingArea(
                str(a),
                graph_masks(2, [(0, 1)]),
                RandomOracle(truth),
                (0, rng.randrange(1, 4)),
            )
        )
        for (mask, r), gain in truth.items():
            cid = f"{a}:{mask}:{r}"
            scores[cid] = gain
            columns.append(Candidate(cid, mask << (2 * a), a, r, gain, mask.bit_count() - 1))
    B = rng.randrange(5)
    Q = rng.randrange(3)
    exact = solve_exhaustive(Instance(4, tuple(a.costs for a in areas), tuple(columns), B, Q))
    result = certify(areas, 2, B, Q, scores if warm else {}, time_limit=10, batch_size=1)
    assert result.status == "OPTIMAL" and result.objective == result.upper_bound == exact.objective
    cert = result.certificate
    if cert:
        dual = Dual(**cert["dual"])
        kept = {c.id for c in result.columns}
        for c in columns:
            if c.gain <= 0 or c.coordination > Q or areas[c.area].costs[c.policy] > B:
                continue
            local = c.parcels >> (2 * c.area)
            rc = (
                c.gain * dual.scale
                - sum(dual.alpha[c.area][c.policy][i] for i in vertices(local))
                - c.coordination * dual.gamma
            )
            if cert["kind"] == "rational_repaired_dual":
                assert rc <= 0
            elif c.id not in kept:
                assert rc < cert["threshold_scaled"]


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("immediate", (False, True))
def test_singleton_split_repairs_every_column_after_interruption(seed, immediate):
    rng = random.Random(seed)
    truth = {(m, r): rng.randrange(101) for m in (1, 2, 3) for r in range(2)}
    area = PricingArea("a", graph_masks(2, [(0, 1)]), RandomOracle(truth))
    cat = ImplicitCatalogue([area], 2, 1, 1)
    for mask in (1, 2):
        for r in range(2):
            cat.exact(0, mask, r)
    dual = Dual(
        (tuple(tuple(rng.randrange(3000) for _ in range(2)) for _ in range(2)),),
        rng.randrange(1000),
        rng.randrange(1000),
        100,
    )
    priced = cat.price(dual, 1, deadline=0 if immediate else float("inf"), batch_limit=1)
    repaired = repair_frontier(dual, singleton_split(cat, dual, priced), [area], 1, 1)
    for (mask, r), gain in truth.items():
        charge = (
            sum(repaired.alpha[0][r][i] for i in vertices(mask))
            + (mask.bit_count() - 1) * repaired.gamma
        )
        assert gain * dual.scale <= charge
