import random
import pytest
from geopolicy.topology import graph_masks, connected_sets, exhaustive_connected_sets
from geopolicy.optimization import (
    Candidate,
    Instance,
    solve_branch_bound,
    solve_inverse,
    solve_exhaustive,
    solve_cpsat,
    _selection_value,
)
from dataclasses import replace


@pytest.mark.parametrize("seed", range(30))
def test_connected_enumeration(seed):
    rng = random.Random(seed)
    n = rng.randrange(1, 10)
    adj = graph_masks(n, [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.35])
    for k in range(1, min(5, n) + 1):
        actual = list(connected_sets(adj, k))
        assert len(actual) == len(set(actual))
        assert set(actual) == set(exhaustive_connected_sets(adj, k))


@pytest.mark.parametrize("seed", range(35))
def test_three_independent_solvers(seed):
    rng = random.Random(seed)
    n = rng.randrange(2, 8)
    candidates = tuple(
        Candidate(
            str(i),
            rng.randrange(1, 1 << n),
            rng.randrange(2),
            rng.randrange(3),
            rng.randrange(-5, 35),
            rng.randrange(4),
        )
        for i in range(rng.randrange(4, 13))
    )
    ins = Instance(n, ((0, 2, 4), (0, 1, 3)), candidates, rng.randrange(7), rng.randrange(7))
    reference = solve_exhaustive(ins)
    for solver in (solve_branch_bound, solve_cpsat):
        result = solver(ins)
        assert result.status == "OPTIMAL"
        assert result.objective == reference.objective == result.upper_bound
        chosen = [c for c in candidates if c.id in result.selected]
        assert _selection_value(ins, chosen)[0] == result.objective
    assert solve_branch_bound(ins, use_bound=False).objective == reference.objective


def test_shared_cost_and_policy_conflict():
    ins = Instance(
        3,
        ((0, 2, 3),),
        (
            Candidate("a", 1, 0, 1, 10, 0),
            Candidate("b", 2, 0, 1, 10, 0),
            Candidate("incompatible", 4, 0, 2, 19, 0),
        ),
        3,
        0,
    )
    assert solve_branch_bound(ins).objective == 20
    assert solve_cpsat(ins).objective == 20


def test_empty_and_invalid():
    assert solve_branch_bound(Instance(0, (), (), 0, 0)).objective == 0
    with pytest.raises(ValueError):
        solve_branch_bound(Instance(1, ((0,),), (Candidate("bad", 2, 0, 0, 1, 0),), 0, 0))


@pytest.mark.parametrize("target", range(10))
def test_inverse_against_exhaustive_budget_scan(target):
    ins = Instance(
        3,
        ((0, 2, 5),),
        (
            Candidate("base", 1, 0, 0, 3, 0),
            Candidate("r1", 3, 0, 1, 7, 1),
            Candidate("r2", 7, 0, 2, 11, 2),
        ),
        0,
        2,
    )
    result = solve_inverse(ins, target)
    assert result.baseline == 3
    feasible = [
        b
        for b in range(6)
        if solve_exhaustive(replace(ins, policy_budget=b)).objective >= 3 + target
    ]
    if feasible:
        assert result.status == "OPTIMAL"
        assert result.minimum_policy_budget == min(feasible)
        assert result.solution.objective >= 3 + target
    else:
        assert result.status == "INFEASIBLE"


def test_all_simple_graphs_up_to_five_vertices():
    for n in range(6):
        possible = [(a, b) for a in range(n) for b in range(a + 1, n)]
        for edge_mask in range(1 << len(possible)):
            edges = [e for i, e in enumerate(possible) if edge_mask & (1 << i)]
            adj = graph_masks(n, edges)
            actual = list(connected_sets(adj, 3))
            assert len(actual) == len(set(actual))
            assert set(actual) == set(exhaustive_connected_sets(adj, 3))
