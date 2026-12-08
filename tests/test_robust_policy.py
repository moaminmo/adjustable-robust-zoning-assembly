from itertools import product
import random
import pytest
from geopolicy.optimization import Candidate, Instance
from geopolicy.robust_policy import Scenario, solve_robust_inverse, evaluate_policy


def test_common_policy_can_cost_more_than_each_adaptive_policy():
    cases = []
    for s in range(2):
        cs = tuple(Candidate(str(a), 1 << a, a, 1, 10 if s == a else 0, 0) for a in range(2))
        cases.append(
            Scenario(str(s), Instance(2, ((0, 1), (0, 1)), cs, 2, 0), {"0": 0, "1": 0}, 10)
        )
    singles = [solve_robust_inverse([s], 0) for s in cases]
    robust = solve_robust_inverse(cases, 0)
    full = solve_robust_inverse(cases, 0, monolithic=True)
    assert [r["cost_upper"] for r in singles] == [1, 1]
    assert (
        robust["status"] == full["status"] == "OPTIMAL"
        and robust["cost_lower"] == robust["cost_upper"] == full["cost_upper"] == 2
    )
    assert len(robust["iterations"]) == 2


def test_exposure_ceiling_uses_observed_units_not_population():
    cs = (
        Candidate("occupied_stock", 1, 0, 0, 10, 0),
        Candidate("zero_stock", 2, 0, 0, 8, 0),
    )
    case = Scenario("s", Instance(2, ((0,),), cs, 0, 0), {"occupied_stock": 20, "zero_stock": 0}, 8)
    result = evaluate_policy(case, (0,), 0, 0)
    assert result["objective"] == 8 and result["witnesses"][0]["selected"] == ("zero_stock",)


@pytest.mark.parametrize("seed", range(20))
def test_scenario_generation_equals_full_master_and_exhaustive_policies(seed):
    rng = random.Random(seed)
    cases = []
    for s in range(3):
        cs = tuple(
            Candidate(f"{a}:{r}", 1 << a, a, r, rng.randrange(11), 0)
            for a in range(2)
            for r in range(2)
        )
        cases.append(
            Scenario(
                str(s),
                Instance(2, ((0, 1), (0, 1)), cs, 2, 0),
                {c.id: rng.randrange(4) for c in cs},
                rng.randrange(5, 14),
            )
        )
    cap = 4
    expected = []
    for policy in product(range(2), repeat=2):
        all_pass = True
        for s in cases:
            cs = [c for c in s.instance.candidates if c.policy == policy[c.area]]
            best = max(
                (
                    sum(c.gain for j, c in enumerate(cs) if mask & (1 << j))
                    for mask in range(1 << len(cs))
                    if sum(s.exposed_units[c.id] for j, c in enumerate(cs) if mask & (1 << j))
                    <= cap
                ),
                default=0,
            )
            all_pass &= best >= s.target
        if all_pass:
            expected.append(sum(policy))
    a = solve_robust_inverse(cases, 0, cap)
    b = solve_robust_inverse(cases, 0, cap, monolithic=True)
    if not expected:
        assert a["status"] == b["status"] == "INFEASIBLE"
    else:
        assert a["status"] == b["status"] == "OPTIMAL" and a["cost_lower"] == a["cost_upper"] == b[
            "cost_upper"
        ] == min(expected)


def test_invalid_missing_stock_is_rejected():
    case = Scenario("s", Instance(1, ((0,),), (Candidate("c", 1, 0, 0, 1, 0),), 0, 0), {}, 1)
    with pytest.raises(ValueError):
        solve_robust_inverse([case], 0)
