import random
import pytest
from geopolicy.optimization import Candidate, Instance
from geopolicy.robust_policy import Scenario, solve_robust_inverse
from geopolicy.local_frontiers import packing_frontier, solve_frontier_master


@pytest.mark.parametrize("seed", range(16))
def test_packing_frontier_against_all_subsets(seed):
    rng = random.Random(seed)
    stock = [rng.randrange(4) for _ in range(3)]
    cs = tuple(
        Candidate(str(m), m, 0, 0, rng.randrange(15), m.bit_count() - 1) for m in range(1, 8)
    )
    exposure = {c.id: sum(stock[i] for i in range(3) if c.parcels & (1 << i)) for c in cs}
    frontier = packing_frontier(cs, exposure, 3, 2)
    for qcap in range(3):
        for dcap in range(sum(stock) + 1):
            best = 0
            for subset in range(1 << len(cs)):
                used = q = d = g = 0
                feasible = True
                for j, c in enumerate(cs):
                    if subset & (1 << j):
                        if used & c.parcels:
                            feasible = False
                            break
                        used |= c.parcels
                        q += c.coordination
                        d += exposure[c.id]
                        g += c.gain
                if feasible and q <= qcap and d <= dcap:
                    best = max(best, g)
            assert (
                max(
                    (
                        v["gain"]
                        for v in frontier
                        if v["coordination"] <= qcap and v["exposed_units"] <= dcap
                    ),
                    default=0,
                )
                == best
            )


@pytest.mark.parametrize("seed", range(16))
def test_whole_packing_master_equals_project_master(seed):
    rng = random.Random(seed)
    scenarios = []
    stock = [rng.randrange(4) for _ in range(4)]
    for s in range(3):
        cs = tuple(
            Candidate(f"{a}:{m}:{r}", m << (a * 2), a, r, rng.randrange(15), m.bit_count() - 1)
            for a in range(2)
            for m in (1, 2, 3)
            for r in range(2)
        )
        exposure = {c.id: sum(stock[i] for i in range(4) if c.parcels & (1 << i)) for c in cs}
        scenarios.append(
            Scenario(
                str(s),
                Instance(4, ((0, 1), (0, 1)), cs, 2, 2),
                exposure,
                rng.randrange(5, 30),
            )
        )
    a = solve_robust_inverse(scenarios, 2, 4, monolithic=True)
    b = solve_frontier_master(scenarios, (2, 2), 2, 4)
    assert a["status"] == b["status"]
    if a["status"] == "OPTIMAL":
        assert a["cost_upper"] == b["cost_upper"] == b["cost_lower"]
