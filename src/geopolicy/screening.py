"""Singleton replacement screening prior to full integer optimization."""

from dataclasses import dataclass, replace
from time import perf_counter
from .optimization import Instance, Solution, solve_cpsat
from .topology import vertices


@dataclass
class ScreeningResult:
    solution: Solution
    evaluations: dict[str, int]
    replacements: dict[str, tuple[str, ...]]
    seconds: float


def solve_screened(instance: Instance, evaluate, *, time_limit: float = 60.0) -> ScreeningResult:
    """Evaluate singletons first and prune multi-parcel candidates dominated by them."""
    instance.validate()
    if time_limit <= 0 or any(c.gain < 0 for c in instance.candidates):
        raise ValueError("positive time limit and nonnegative upper scores required")

    start = perf_counter()
    known = {}
    singles = {}
    replacements = {}

    def exact(c) -> int:
        if perf_counter() - start >= time_limit:
            raise TimeoutError("screening time limit before exact certificate")
        score = evaluate(c)
        if type(score) is not int or not 0 <= score <= c.gain:
            raise ValueError(f"oracle violated upper bound for {c.id}: {score}")
        known[c.id] = score
        return score

    for c in instance.candidates:
        if c.parcels.bit_count() == 1 and c.coordination == 0:
            value = exact(c)
            key = (c.area, c.policy, c.parcels)
            if key not in singles or value > known[singles[key].id]:
                singles[key] = c

    retained = []
    for c in instance.candidates:
        if c.id in known:
            retained.append(replace(c, gain=known[c.id]))
            continue
        substitute = tuple(
            singles[key]
            for v in vertices(c.parcels)
            if (key := (c.area, c.policy, 1 << v)) in singles
        )
        if sum(known[s.id] for s in substitute) >= c.gain:
            replacements[c.id] = tuple(s.id for s in substitute)
        else:
            retained.append(replace(c, gain=exact(c)))

    remaining = time_limit - (perf_counter() - start)
    if remaining <= 0:
        raise TimeoutError("screening time limit before exact master")
    solution = solve_cpsat(replace(instance, candidates=tuple(retained)), time_limit=remaining)
    return ScreeningResult(solution, known, replacements, perf_counter() - start)
