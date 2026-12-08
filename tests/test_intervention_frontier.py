from itertools import product
from pathlib import Path
import random
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from intervention_frontier_study import solve_vector
from geopolicy.optimization import Candidate, Instance
from geopolicy.robust_policy import Scenario


@pytest.mark.parametrize("seed", range(10))
def test_two_reform_objectives_against_exhaustive_policies(seed):
    rng = random.Random(seed)
    cases = []
    for s in range(2):
        cs = tuple(
            Candidate(f"{a}:{r}", 1 << a, a, r, rng.randrange(10), 0)
            for a in range(2)
            for r in range(4)
        )
        cases.append(
            Scenario(
                str(s),
                Instance(2, ((0, 1, 1, 2),) * 2, cs, 4, 10),
                {c.id: 1 for c in cs},
                rng.randrange(5, 15),
            )
        )
    cache = {}
    for cap in range(3):
        expected = []
        for policy in product(range(4), repeat=2):
            u = sum(r in (1, 3) for r in policy)
            v = sum(r in (2, 3) for r in policy)
            if u > cap:
                continue
            if all(
                sum(c.gain for c in case.instance.candidates if c.policy == policy[c.area])
                >= case.target
                for case in cases
            ):
                expected.append((3 * v + u, u, v))
        result = solve_vector(cases, (1, 1), 2, cap, cache)
        if not expected:
            assert result["status"] == "INFEASIBLE"
        else:
            _, u, v = min(expected)
            assert result["status"] == "OPTIMAL" and (
                result["upzone"],
                result["setback"],
            ) == (u, v)
