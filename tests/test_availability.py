import random
import pytest
from geopolicy.availability import (
    minimum_blocking_set,
    blocked_scenario,
    solve_availability_robust,
)
from geopolicy.robust_policy import Scenario, evaluate_policy, solve_robust_inverse
from geopolicy.optimization import Candidate, Instance


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("cut_type", ("slack", "hitting"))
def test_minimal_attack_matches_exhaustive_parcel_subsets(seed, cut_type):
    rng = random.Random(seed)
    stock = [rng.randrange(3) for _ in range(4)]
    cs = tuple(
        Candidate(str(m), m, 0, 0, rng.randrange(1, 16), m.bit_count() - 1) for m in range(1, 16)
    )
    scenario = Scenario(
        "s",
        Instance(4, ((0,),), cs, 0, 3),
        {c.id: sum(stock[i] for i in range(4) if c.parcels & (1 << i)) for c in cs},
        rng.randrange(5, 24),
    )
    failures = [
        m.bit_count()
        for m in range(16)
        if evaluate_policy(blocked_scenario(scenario, m), (0,), 3, 3)["objective"] < scenario.target
    ]
    result = minimum_blocking_set(scenario, (0,), 3, 3, cut_type=cut_type)
    assert result["status"] == "OPTIMAL" and result["minimum_lower"] == result[
        "minimum_upper"
    ] == min(failures)
    bounded = minimum_blocking_set(scenario, (0,), 3, 3, max_blocked=1, cut_type=cut_type)
    if min(failures) > 1:
        assert bounded["status"] == "RESILIENT_WITHIN_BUDGET" and bounded["minimum_lower"] == 2
    else:
        assert bounded["status"] == "OPTIMAL" and bounded["minimum_upper"] == min(failures)


@pytest.mark.parametrize("seed", range(12))
def test_robust_policy_separation_matches_all_unavailability_scenarios(seed):
    rng = random.Random(seed)
    cs = tuple(
        Candidate(f"{a}:{r}", 1 << a, a, r, rng.randrange(3, 12), 0)
        for a in range(3)
        for r in range(2)
    )
    scenario = Scenario(
        "s",
        Instance(3, ((0, 1),) * 3, cs, 3, 0),
        {c.id: 0 for c in cs},
        rng.randrange(8, 19),
    )
    result = solve_availability_robust([scenario], 0, max_blocked=1)
    reference = solve_robust_inverse(
        [blocked_scenario(scenario, m) for m in (0, 1, 2, 4)], 0, monolithic=True
    )
    assert result["status"] == reference["status"]
    if result["status"] == "OPTIMAL":
        assert result["cost_lower"] == result["cost_upper"] == reference["cost_upper"]


def test_zero_target_cannot_be_broken_by_removing_parcels():
    s = Scenario("s", Instance(1, ((0,),), (Candidate("p", 1, 0, 0, 3, 0),), 0, 0), {"p": 0}, 0)
    assert minimum_blocking_set(s, (0,), 0)["status"] == "UNBREAKABLE"


@pytest.mark.parametrize("seed", range(12))
def test_joint_scenarios_and_availability_match_cartesian_reference(seed):
    rng = random.Random(seed)
    scenarios = []
    for s in range(2):
        cs = tuple(
            Candidate(f"{a}:{r}", 1 << a, a, r, rng.randrange(3, 12), 0)
            for a in range(3)
            for r in range(2)
        )
        scenarios.append(
            Scenario(str(s), Instance(3, ((0, 1),) * 3, cs, 3, 0), {c.id: 0 for c in cs}, 12)
        )
    result = solve_availability_robust(scenarios, 0, max_blocked=1)
    full = [blocked_scenario(s, m) for s in scenarios for m in (0, 1, 2, 4)]
    reference = solve_robust_inverse(full, 0, monolithic=True)
    assert result["status"] == reference["status"]
    if result["status"] == "OPTIMAL":
        assert result["cost_lower"] == result["cost_upper"] == reference["cost_upper"]
