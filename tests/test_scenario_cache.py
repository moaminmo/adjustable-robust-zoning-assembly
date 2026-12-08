"""Check cache reuse against direct feasible-subset enumeration, not its own DP."""

from itertools import product
import pytest
from geopolicy.scenario_cache import PrefixRecourseBank
from test_resilient_frontier import tiny, brute_recourse


@pytest.mark.parametrize("seed", range(12))
def test_prefix_reuse_across_policies_caps_and_double_parcel_events(seed):
    scenarios, stock = tiny(seed)
    masks = [m for m in range(16) if m.bit_count() <= 2]
    bank = PrefixRecourseBank(scenarios, (2, 2), stock, 1, blocked_masks=masks)
    for cap in (0, 3, None, 3):
        for policy in product(range(2), repeat=2):
            for event in reversed(bank.events):
                expected = brute_recourse(scenarios[event[0]], policy, event[1], cap)
                assert bank.recourse(policy, event, cap) == expected
                if event[1] in (0, 3):
                    assert bank.recourse(policy, event, cap, witness=True)["gain"] == expected
    assert bank.cache_hits > 0 and bank.prefix_states
