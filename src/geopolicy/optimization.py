"""Exact finite-catalog packing solvers under shared policy and coordination budgets."""

from dataclasses import dataclass, replace
from math import lcm
from time import perf_counter
from .topology import vertices


@dataclass(frozen=True)
class Candidate:
    id: str
    parcels: int
    area: int
    policy: int
    gain: int
    coordination: int


@dataclass(frozen=True)
class Instance:
    n_parcels: int
    policy_costs: tuple[tuple[int, ...], ...]
    candidates: tuple[Candidate, ...]
    policy_budget: int
    coordination_budget: int

    def validate(self) -> None:
        ints = [self.n_parcels, self.policy_budget, self.coordination_budget]
        if any(type(v) is not int or v < 0 for v in ints):
            raise ValueError("counts and budgets must be nonnegative integers")
        for row in self.policy_costs:
            if not row or row[0] != 0 or any(type(c) is not int or c < 0 for c in row):
                raise ValueError("nonnegative integer costs; package 0 must cost zero")
        ids = set()
        for c in self.candidates:
            if c.id in ids:
                raise ValueError("duplicate candidate ID")
            ids.add(c.id)
            if any(
                type(v) is not int for v in (c.parcels, c.area, c.policy, c.gain, c.coordination)
            ):
                raise ValueError("candidate numeric fields must be integers")
            if c.parcels <= 0 or c.parcels >> self.n_parcels:
                raise ValueError("invalid parcel mask")
            if not 0 <= c.area < len(self.policy_costs):
                raise ValueError("invalid policy area")
            if not 0 <= c.policy < len(self.policy_costs[c.area]) or c.coordination < 0:
                raise ValueError("invalid policy or coordination")


@dataclass
class Solution:
    objective: int
    selected: tuple[str, ...]
    policies: tuple[int, ...]
    upper_bound: float
    status: str
    nodes: int
    bound_prunes: int
    dominance_prunes: int
    seconds: float


@dataclass
class InverseSolution:
    status: str
    baseline: int
    target_gain: int
    minimum_policy_budget: int | None
    solution: Solution | None
    oracle_calls: int


def solve_inverse(instance: Instance, target_gain: int) -> InverseSolution:
    """Binary search for the minimum policy budget achieving ``baseline + target_gain``."""
    instance.validate()
    if type(target_gain) is not int or target_gain < 0:
        raise ValueError("target_gain must be a nonnegative integer")
    status_quo = tuple(c for c in instance.candidates if c.policy == 0)
    baseline = solve_branch_bound(
        replace(instance, candidates=status_quo, policy_budget=0)
    ).objective
    calls = 1
    target = baseline + target_gain
    high = sum(max(row) for row in instance.policy_costs)
    result = solve_branch_bound(replace(instance, policy_budget=high))
    calls += 1
    if result.objective < target:
        return InverseSolution("INFEASIBLE", baseline, target_gain, None, None, calls)
    low = 0
    while low < high:
        middle = (low + high) // 2
        attempt = solve_branch_bound(replace(instance, policy_budget=middle))
        calls += 1
        if attempt.objective >= target:
            high, result = middle, attempt
        else:
            low = middle + 1
    return InverseSolution("OPTIMAL", baseline, target_gain, low, result, calls)


def _selection_value(instance: Instance, chosen):
    """Return ``(total_gain, policies)`` if ``chosen`` is feasible, else ``None``."""
    used = coord = value = 0
    policies = [-1] * len(instance.policy_costs)
    for c in chosen:
        if used & c.parcels or policies[c.area] not in (-1, c.policy):
            return None
        used |= c.parcels
        policies[c.area] = c.policy
        coord += c.coordination
        value += c.gain
    cost = sum(instance.policy_costs[j][r] for j, r in enumerate(policies) if r >= 0)
    if cost > instance.policy_budget or coord > instance.coordination_budget:
        return None
    return value, tuple(max(0, p) for p in policies)


def solve_exhaustive(instance: Instance) -> Solution:
    """Reference solver enumerating all subsets on small instances (<= 24 candidates)."""
    instance.validate()
    if len(instance.candidates) > 24:
        raise ValueError("exhaustive reference limited to 24 candidates")
    start = perf_counter()
    best, chosen, policies = 0, (), (0,) * len(instance.policy_costs)
    count = 1 << len(instance.candidates)
    for mask in range(count):
        items = tuple(instance.candidates[i] for i in vertices(mask))
        result = _selection_value(instance, items)
        if result is not None and result[0] > best:
            best, policies = result
            chosen = tuple(c.id for c in items)
    return Solution(best, chosen, policies, best, "OPTIMAL", count, 0, 0, perf_counter() - start)


def solve_branch_bound(instance: Instance, *, use_bound: bool = True) -> Solution:
    """Exact combinatorial branch-and-bound solver with memoized dominance pruning."""
    instance.validate()
    start = perf_counter()
    cs = tuple(
        sorted(
            (c for c in instance.candidates if c.gain > 0),
            key=lambda c: (-c.gain, c.id),
        )
    )
    scale = lcm(*(c.parcels.bit_count() for c in cs)) if cs else 1
    charges = [c.gain * scale // c.parcels.bit_count() for c in cs]
    incident = [0] * instance.n_parcels
    for i, c in enumerate(cs):
        for v in vertices(c.parcels):
            incident[v] |= 1 << i
    conflict = []
    for c in cs:
        mask = 0
        for v in vertices(c.parcels):
            mask |= incident[v]
        conflict.append(mask)

    best, chosen, best_policy = 0, (), (0,) * len(instance.policy_costs)
    nodes = bound_prunes = dominance_prunes = 0
    memo = {}

    def visit(
        active: int,
        policies: tuple[int, ...],
        budget: int,
        coord: int,
        value: int,
        selected,
    ):
        nonlocal best, chosen, best_policy, nodes, bound_prunes, dominance_prunes
        nodes += 1
        if value > best:
            best, chosen = value, selected
            best_policy = tuple(max(0, p) for p in policies)

        for i in tuple(vertices(active)):
            c = cs[i]
            r = policies[c.area]
            extra = instance.policy_costs[c.area][c.policy] if r == -1 else 0
            if r not in (-1, c.policy) or extra > budget or c.coordination > coord:
                active &= ~(1 << i)
        if not active:
            return

        key = (active, policies, budget, coord)
        if memo.get(key, -1) >= value:
            dominance_prunes += 1
            return
        memo[key] = value

        if use_bound:
            max_charge = [0] * instance.n_parcels
            for i in vertices(active):
                for v in vertices(cs[i].parcels):
                    max_charge[v] = max(max_charge[v], charges[i])
            upper = sum(max_charge) // scale
            if value + upper <= best:
                bound_prunes += 1
                return

        pivot = max(
            range(instance.n_parcels),
            key=lambda v: (active & incident[v]).bit_count(),
        )
        options = active & incident[pivot]
        for i in vertices(options):
            c = cs[i]
            new_policies = list(policies)
            extra = 0
            if policies[c.area] == -1:
                extra = instance.policy_costs[c.area][c.policy]
                new_policies[c.area] = c.policy
            visit(
                active & ~conflict[i],
                tuple(new_policies),
                budget - extra,
                coord - c.coordination,
                value + c.gain,
                selected + (c.id,),
            )
        visit(active & ~options, policies, budget, coord, value, selected)

    visit(
        (1 << len(cs)) - 1,
        (-1,) * len(instance.policy_costs),
        instance.policy_budget,
        instance.coordination_budget,
        0,
        (),
    )
    return Solution(
        best,
        chosen,
        best_policy,
        best,
        "OPTIMAL",
        nodes,
        bound_prunes,
        dominance_prunes,
        perf_counter() - start,
    )


def solve_cpsat(instance: Instance, time_limit: float = 60.0) -> Solution:
    """Solve the finite-catalog integer program via OR-Tools CP-SAT."""
    from ortools.sat.python import cp_model

    instance.validate()
    start = perf_counter()
    model = cp_model.CpModel()
    x = [
        [model.new_bool_var(f"x_{j}_{r}") for r in range(len(row))]
        for j, row in enumerate(instance.policy_costs)
    ]
    y = [model.new_bool_var(f"y_{i}") for i in range(len(instance.candidates))]
    for row in x:
        model.add_exactly_one(row)
    for v in range(instance.n_parcels):
        model.add(sum(y[i] for i, c in enumerate(instance.candidates) if c.parcels & (1 << v)) <= 1)
    for i, c in enumerate(instance.candidates):
        model.add(y[i] <= x[c.area][c.policy])
    model.add(
        sum(
            instance.policy_costs[j][r] * var
            for j, row in enumerate(x)
            for r, var in enumerate(row)
        )
        <= instance.policy_budget
    )
    model.add(
        sum(c.coordination * y[i] for i, c in enumerate(instance.candidates))
        <= instance.coordination_budget
    )
    model.maximize(sum(c.gain * y[i] for i, c in enumerate(instance.candidates)))

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = time_limit
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT returned {solver.status_name(status)}")

    selected = tuple(c.id for i, c in enumerate(instance.candidates) if solver.value(y[i]))
    policies = tuple(next(r for r, var in enumerate(row) if solver.value(var)) for row in x)
    return Solution(
        round(solver.objective_value),
        selected,
        policies,
        solver.best_objective_bound,
        solver.status_name(status),
        solver.num_branches,
        0,
        0,
        perf_counter() - start,
    )
