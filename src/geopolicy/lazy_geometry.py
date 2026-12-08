"""Delayed geometry evaluation via iterative optimistic master refinement."""

from dataclasses import dataclass, replace
from time import perf_counter
from typing import Callable
from .optimization import Candidate, Instance, solve_cpsat


@dataclass
class LazyResult:
    objective: int
    upper_bound: float
    status: str
    selected: tuple[str, ...]
    evaluations: dict[str, int]
    iterations: list[dict]
    seconds: float


def solve_lazy(
    instance: Instance,
    evaluate: Callable[[Candidate], int],
    *,
    time_limit: float = 60.0,
    extra_batch: int = 0,
) -> LazyResult:
    """Solve an explicit packing catalog while deferring expensive geometric evaluations.

    Candidates initially carry admissible upper scores in ``candidate.gain``. Each
    iteration solves an optimistic master and evaluates selected unverified items
    (plus an optional ``extra_batch`` of compatible high-score candidates) until
    the feasible incumbent matches the global upper bound.
    """
    instance.validate()
    if any(c.gain < 0 for c in instance.candidates):
        raise ValueError("lazy score upper bounds must be nonnegative")
    if time_limit <= 0:
        raise ValueError("time_limit must be positive")
    if type(extra_batch) is not int or extra_batch < 0:
        raise ValueError("extra_batch must be a nonnegative integer")

    start = perf_counter()
    evaluated = {c.id: 0 for c in instance.candidates if c.gain == 0}
    incumbent, selected = 0, ()
    upper = sum(c.gain for c in instance.candidates)
    history = []
    original = {c.id: c for c in instance.candidates}

    for iteration in range(len(instance.candidates) + 1):
        remaining = time_limit - (perf_counter() - start)
        if remaining <= 0:
            break
        optimistic = replace(
            instance,
            candidates=tuple(
                replace(c, gain=evaluated.get(c.id, c.gain)) for c in instance.candidates
            ),
        )
        try:
            master = solve_cpsat(optimistic, time_limit=remaining)
        except RuntimeError as error:
            if "UNKNOWN" not in str(error):
                raise
            break

        upper = min(upper, master.upper_bound)
        known = tuple(cid for cid in master.selected if cid in evaluated and evaluated[cid] > 0)
        value = sum(evaluated[cid] for cid in known)
        if value > incumbent:
            incumbent, selected = value, known

        unknown = [cid for cid in master.selected if cid not in evaluated]
        selected_policies = {original[cid].area: original[cid].policy for cid in master.selected}
        extras = [
            c
            for c in instance.candidates
            if c.id not in evaluated
            and c.id not in unknown
            and selected_policies.get(c.area) == c.policy
            and c.coordination <= instance.coordination_budget
            and instance.policy_costs[c.area][c.policy] <= instance.policy_budget
        ]
        extras.sort(key=lambda c: (-c.gain / c.parcels.bit_count(), -c.gain, c.id))
        pending = unknown + [c.id for c in extras[:extra_batch]]

        called = []
        for cid in pending:
            if perf_counter() - start >= time_limit:
                break
            score = evaluate(original[cid])
            if type(score) is not int or not 0 <= score <= original[cid].gain:
                raise ValueError(f"oracle violated upper bound for {cid}: {score}")
            evaluated[cid] = score
            called.append(cid)

        known = tuple(cid for cid in master.selected if cid in evaluated and evaluated[cid] > 0)
        value = sum(evaluated[cid] for cid in known)
        if value > incumbent:
            incumbent, selected = value, known

        history.append(
            {
                "iteration": iteration,
                "master_status": master.status,
                "master_objective": master.objective,
                "global_upper": upper,
                "feasible_lower": incumbent,
                "evaluated_ids": called,
                "evaluated_total": len(evaluated),
                "elapsed_seconds": perf_counter() - start,
            }
        )
        if incumbent >= upper:
            return LazyResult(
                incumbent,
                upper,
                "OPTIMAL",
                selected,
                evaluated,
                history,
                perf_counter() - start,
            )
        if not unknown and master.status == "OPTIMAL":
            raise RuntimeError("master/exact incumbent inconsistency")
        if len(called) < len(unknown):
            break

    return LazyResult(
        incumbent,
        upper,
        "TIME_LIMIT",
        selected,
        evaluated,
        history,
        perf_counter() - start,
    )
