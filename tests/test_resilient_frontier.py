from itertools import product
from dataclasses import replace
import random
import pytest

from geopolicy.optimization import Candidate, Instance
from geopolicy.robust_policy import Scenario
from geopolicy.resilient_frontier import (
    RecourseBank,
    solve_capacity,
    enumerate_capacity_frontier,
)


def tiny(seed):
    rng = random.Random(seed)
    stock = [rng.randrange(4) for _ in range(4)]
    scenarios = []
    for s in range(2):
        cs = tuple(
            Candidate(f"{a}:{r}:{m}", m << (2 * a), a, r, rng.randrange(18), m.bit_count() - 1)
            for a in range(2)
            for r in range(2)
            for m in (1, 2, 3)
        )
        exposed = {c.id: sum(stock[i] for i in range(4) if c.parcels & (1 << i)) for c in cs}
        scenarios.append(Scenario(str(s), Instance(4, ((0, 1),) * 2, cs, 2, 1), exposed, 0))
    return scenarios, stock


def brute_recourse(scenario, policy, blocked, cap):
    cs = [
        c
        for c in scenario.instance.candidates
        if policy[c.area] == c.policy and not c.parcels & blocked
    ]
    best = 0
    for bits in product((0, 1), repeat=len(cs)):
        mask = q = d = g = 0
        valid = True
        for c, take in zip(cs, bits):
            if take:
                if mask & c.parcels:
                    valid = False
                    break
                mask |= c.parcels
                q += c.coordination
                d += scenario.exposed_units[c.id]
                g += c.gain
        if valid and q <= 1 and (cap is None or d <= cap):
            best = max(best, g)
    return best


@pytest.mark.parametrize("seed", range(8))
def test_capacity_and_all_budgets_match_direct_subset_enumeration(seed):
    scenarios, stock = tiny(seed)
    bank = RecourseBank(scenarios, (2, 2), stock, 1)
    for cap in (0, 3, None):
        truth = {
            p: min(brute_recourse(scenarios[s], p, m, cap) for s, m in bank.events)
            for p in product(range(2), repeat=2)
        }
        proof = enumerate_capacity_frontier(bank, cap, (0, 1, 2))
        hint = None
        for budget in range(3):
            expected = max(v for p, v in truth.items() if sum(p) <= budget)
            result = solve_capacity(bank, budget, cap, time_limit=20, initial_policy=hint)
            assert result["status"] == "OPTIMAL"
            assert result["capacity_lower"] == result["capacity_upper"] == expected
            assert proof["frontier"][budget]["capacity"] == expected
            assert truth[tuple(result["policy"])] == expected
            hint = result["policy"]
            for event in bank.events:
                witness = bank.recourse(hint, event, cap, witness=True)
                cs = {c.id: c for c in scenarios[event[0]].instance.candidates}
                mask = 0
                for cid in witness["selected"]:
                    c = cs[cid]
                    assert not c.parcels & (mask | event[1])
                    mask |= c.parcels
                    assert hint[c.area] == c.policy
                assert witness["gain"] == sum(cs[c].gain for c in witness["selected"])
                assert witness["gain"] >= expected
                assert witness["coordination"] <= 1
                assert cap is None or witness["exposed_units"] <= cap


def test_timeout_retains_safe_bounds_not_false_resilience():
    scenarios, stock = tiny(9)
    bank = RecourseBank(scenarios, (2, 2), stock, 1)
    result = solve_capacity(bank, 1, 3, time_limit=0)
    assert result["status"] == "BOUNDED" and result["capacity_lower"] == 0
    assert result["full_policy_check"] is None
    assert result["capacity_upper"] >= max(
        min(brute_recourse(scenarios[s], p, m, 3) for s, m in bank.events)
        for p in product(range(2), repeat=2)
        if sum(p) <= 1
    )


def test_reference_full_master_and_generated_master_agree():
    scenarios, stock = tiny(51)
    bank = RecourseBank(scenarios, (2, 2), stock, 1)
    a = solve_capacity(bank, 1, None, monolithic=True)
    b = solve_capacity(bank, 1, None)
    assert a["status"] == b["status"] == "OPTIMAL"
    assert a["capacity_lower"] == b["capacity_lower"]


def test_nonadditive_exposure_rejected_before_dominance_pruning():
    scenarios, stock = tiny(3)
    bad = dict(scenarios[0].exposed_units)
    bad[next(iter(bad))] += 1
    scenarios[0] = replace(scenarios[0], exposed_units=bad)
    with pytest.raises(ValueError, match="additive"):
        RecourseBank(scenarios, (2, 2), stock, 1)


def test_cross_area_project_rejected():
    scenarios, stock = tiny(2)
    c = replace(scenarios[0].instance.candidates[0], parcels=5)
    inst = replace(scenarios[0].instance, candidates=(c,) + scenarios[0].instance.candidates[1:])
    scenarios[0] = replace(scenarios[0], instance=inst)
    with pytest.raises(ValueError, match="cross"):
        RecourseBank(scenarios, (2, 2), stock, 1)


def test_invalid_budget_warm_start_and_cap_rejected():
    scenarios, stock = tiny(1)
    bank = RecourseBank(scenarios, (2, 2), stock, 1)
    with pytest.raises(ValueError):
        solve_capacity(bank, 0, None, initial_policy=(1, 1))
    with pytest.raises(ValueError):
        solve_capacity(bank, -1, None)
    with pytest.raises(ValueError):
        solve_capacity(bank, 1, -2)


def test_event_cache_keeps_different_scenario_gains_distinct():
    scenarios, stock = tiny(17)
    bank = RecourseBank(scenarios, (2, 2), stock, 1)
    for policy in product(range(2), repeat=2):
        for event in bank.events:
            assert bank.recourse(policy, event, None) == brute_recourse(
                scenarios[event[0]], policy, event[1], None
            )
