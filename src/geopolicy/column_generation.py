"""Implicit connected-assembly column generation with scaled-integer dual certificates."""

from dataclasses import dataclass, replace
import heapq
from math import ceil, isfinite
from time import perf_counter
from .completion import CompletionTree
from .optimization import Candidate, Instance, solve_cpsat
from .topology import vertices


@dataclass
class Dual:
    alpha: tuple
    beta: int
    gamma: int
    scale: int

    def objective(self, areas, budget: int, coordination: int) -> int:
        mu = [
            max(sum(self.alpha[a][r]) - self.beta * cost for r, cost in enumerate(area.costs))
            for a, area in enumerate(areas)
        ]
        return sum(mu) + self.beta * budget + self.gamma * coordination

    def repair(self, delta: int):
        return replace(
            self,
            alpha=tuple(
                tuple(tuple(v + delta for v in row) for row in rows) for rows in self.alpha
            ),
        )


@dataclass
class PriceResult:
    columns: list
    complete: bool
    maximum_rc_upper: int
    stats: dict


@dataclass
class ColumnResult:
    objective: int
    upper_bound: int
    status: str
    selected: tuple
    policies: tuple
    columns: tuple
    exact_scores: dict
    iterations: list
    certificate: dict
    seconds: float


class ImplicitCatalogue:
    """Lazy repository of evaluated parcel assemblies and canonical pricing trees."""

    def __init__(
        self,
        areas,
        max_assembly: int,
        policy_budget: int,
        coordination_budget: int,
        *,
        use_completion_bound: bool = True,
    ):
        if not areas or any(not a.adj or len(a.adj) != len(a.oracle.parcels) for a in areas):
            raise ValueError("nonempty policy areas and matching parcel geometries/graphs required")
        if any(len(a.costs) != len(a.oracle.clearances) for a in areas):
            raise ValueError("one geometry clearance per package required")

        self.areas = tuple(areas)
        self.budget = policy_budget
        self.coord = coordination_budget
        self.offsets = []
        self.n = 0
        self.scores = {}
        self.columns = {}
        for area in areas:
            self.offsets.append(self.n)
            self.n += len(area.adj)
        self.trees = tuple(
            CompletionTree(a, min(max_assembly, coordination_budget + 1), use_completion_bound)
            for a in areas
        )
        self.instance().validate()

    def instance(self) -> Instance:
        return Instance(
            self.n,
            tuple(tuple(a.costs) for a in self.areas),
            tuple(self.columns.values()),
            self.budget,
            self.coord,
        )

    def identity(self, a: int, mask: int, r: int) -> str:
        return f"{a}:{mask}:{r}"

    def exact(self, a: int, mask: int, r: int) -> Candidate:
        cid = self.identity(a, mask, r)
        if cid not in self.scores:
            upper = self.areas[a].oracle.coarse_upper_bound(mask, r)
            local = Candidate(cid, mask, a, r, upper, mask.bit_count() - 1)
            score = self.areas[a].oracle.evaluate(local)
            if type(score) is not int or not 0 <= score <= upper:
                raise ValueError(f"geometry upper-score violation: {cid}")
            self.scores[cid] = score
        return Candidate(
            cid,
            mask << self.offsets[a],
            a,
            r,
            self.scores[cid],
            mask.bit_count() - 1,
        )

    def price(
        self, dual: Dual, threshold: int, *, deadline: float, batch_limit=None
    ) -> PriceResult:
        """Search canonical trees for columns with scaled reduced cost >= ``threshold``."""
        stats = {
            "nodes": 0,
            "completion_prunes": 0,
            "score_prunes": 0,
            "geometry_calls": 0,
        }
        heap = []
        found = []
        maximum = 0

        for a, area in enumerate(self.areas):
            for r, cost in enumerate(area.costs):
                if cost > self.budget:
                    continue
                for root in range(len(area.adj)):
                    mask = 1 << root
                    ub = self.trees[a].upper(mask) * dual.scale - dual.alpha[a][r][root]
                    heapq.heappush(heap, (-ub, a, r, mask))

        while heap:
            neg, a, r, mask = heapq.heappop(heap)
            upper = -neg
            if upper < threshold:
                stats["completion_prunes"] += len(heap) + 1
                maximum = max(maximum, upper)
                break
            if perf_counter() >= deadline:
                return PriceResult(found, False, max(maximum, upper), stats)

            stats["nodes"] += 1
            indices = tuple(vertices(mask))
            charge = sum(dual.alpha[a][r][i] for i in indices) + (len(indices) - 1) * dual.gamma
            oracle = self.areas[a].oracle
            current_upper = oracle.coarse_upper_bound(mask, r) * dual.scale - charge
            if current_upper >= threshold:
                before = len(self.scores)
                cand = self.exact(a, mask, r)
                stats["geometry_calls"] += len(self.scores) - before
                rc = cand.gain * dual.scale - charge
                maximum = max(maximum, rc)
                if rc >= threshold and cand.gain > 0 and cand.id not in self.columns:
                    found.append(cand)
            else:
                stats["score_prunes"] += 1

            for child in self.trees[a].children(mask):
                extra = (
                    sum(dual.alpha[a][r][i] for i in vertices(child))
                    + (child.bit_count() - 1) * dual.gamma
                )
                ub = self.trees[a].upper(child) * dual.scale - extra
                if ub >= threshold:
                    heapq.heappush(heap, (-ub, a, r, child))
                else:
                    maximum = max(maximum, ub)
                    stats["completion_prunes"] += 1

            if batch_limit and len(found) >= batch_limit:
                return PriceResult(
                    found,
                    not heap,
                    max(maximum, -heap[0][0] if heap else 0),
                    stats,
                )
        return PriceResult(found, True, maximum, stats)


def restricted_lp(catalogue: ImplicitCatalogue, remaining: float, scale: int) -> tuple[float, Dual]:
    """Solve the LP relaxation over generated columns and quantize duals upward."""
    from ortools.linear_solver import pywraplp

    solver = pywraplp.Solver.CreateSolver("GLOP")
    solver.SetNumThreads(1)
    solver.SetTimeLimit(max(1, int(1000 * remaining)))
    inf = solver.infinity()
    areas = catalogue.areas

    x = [
        [solver.NumVar(0, inf, f"x_{a}_{r}") for r in range(len(area.costs))]
        for a, area in enumerate(areas)
    ]
    for row in x:
        eq = solver.Constraint(1, 1)
        for var in row:
            eq.SetCoefficient(var, 1)

    links = []
    for a, area in enumerate(areas):
        rows = []
        for r in range(len(area.costs)):
            constraints = []
            for _ in range(len(area.adj)):
                row = solver.Constraint(-inf, 0)
                row.SetCoefficient(x[a][r], -1)
                constraints.append(row)
            rows.append(constraints)
        links.append(rows)

    b = solver.Constraint(-inf, catalogue.budget)
    q = solver.Constraint(-inf, catalogue.coord)
    for a, area in enumerate(areas):
        for r, cost in enumerate(area.costs):
            b.SetCoefficient(x[a][r], cost)

    obj = solver.Objective()
    obj.SetMaximization()
    for c in catalogue.columns.values():
        var = solver.NumVar(0, inf, c.id)
        obj.SetCoefficient(var, c.gain)
        q.SetCoefficient(var, c.coordination)
        local = c.parcels >> catalogue.offsets[c.area]
        for i in vertices(local):
            links[c.area][c.policy][i].SetCoefficient(var, 1)

    status = solver.Solve()
    if status != pywraplp.Solver.OPTIMAL:
        raise TimeoutError("restricted LP did not finish optimally")

    def quantize(value: float) -> int:
        if not isfinite(value):
            raise ArithmeticError("nonfinite LP dual")
        return max(0, ceil(value * scale))

    alpha = tuple(
        tuple(tuple(quantize(c.dual_value()) for c in rows) for rows in area) for area in links
    )
    return obj.Value(), Dual(alpha, quantize(b.dual_value()), quantize(q.dual_value()), scale)


def _seed_singletons(cat: ImplicitCatalogue, policy_budget: int, deadline: float) -> None:
    for a, area in enumerate(cat.areas):
        for r, cost in enumerate(area.costs):
            if cost > policy_budget:
                continue
            for i in range(len(area.adj)):
                if perf_counter() >= deadline:
                    return
                cand = cat.exact(a, 1 << i, r)
                if cand.gain > 0:
                    cat.columns[cand.id] = cand


def solve_columns(
    areas,
    max_assembly: int,
    policy_budget: int,
    coordination_budget: int,
    *,
    time_limit: float = 120.0,
    batch_size: int = 32,
    scale: int = 1_000_000,
    use_completion_bound: bool = True,
) -> ColumnResult:
    """Solve the implicit assembly packing model with dual-repair certificates."""
    if (
        time_limit <= 0
        or type(batch_size) is not int
        or batch_size < 1
        or type(scale) is not int
        or scale < 1
    ):
        raise ValueError("positive time, integer batch size and rational scale required")

    start = perf_counter()
    deadline = start + time_limit
    cat = ImplicitCatalogue(
        areas,
        max_assembly,
        policy_budget,
        coordination_budget,
        use_completion_bound=use_completion_bound,
    )
    incumbent = 0
    selected = ()
    policies = (0,) * len(areas)
    history = []
    certificate = {}
    upper = sum(len(a.adj) * int(a.oracle.values[0]) for a in areas)
    certified = False

    def integer_master(limit: float):
        nonlocal incumbent, selected, policies
        try:
            result = solve_cpsat(
                cat.instance(),
                time_limit=max(0.001, min(limit, deadline - perf_counter())),
            )
        except RuntimeError as error:
            if "UNKNOWN" not in str(error):
                raise
            return None
        if result.objective >= incumbent:
            incumbent = result.objective
            selected = result.selected
            policies = result.policies
        return result

    _seed_singletons(cat, policy_budget, deadline)
    if perf_counter() < deadline:
        integer_master(2.0)

    final_dual = None
    while perf_counter() < deadline:
        try:
            lp, dual = restricted_lp(cat, deadline - perf_counter(), scale)
        except TimeoutError:
            break
        priced = cat.price(dual, 1, deadline=deadline, batch_limit=batch_size)
        repaired = dual.repair(max(0, priced.maximum_rc_upper))
        d = repaired.objective(areas, policy_budget, coordination_budget)
        bound = d // scale
        if bound < upper:
            upper = bound
            certificate = {
                "kind": "rational_repaired_dual",
                "dual": repaired.__dict__,
                "objective_scaled": d,
            }
        for c in priced.columns:
            cat.columns[c.id] = c
        history.append(
            {
                "phase": "pricing",
                "restricted_lp": lp,
                "incumbent": incumbent,
                "upper_bound": upper,
                "new_columns": len(priced.columns),
                "master_columns": len(cat.columns),
                "complete": priced.complete,
                "stats": priced.stats,
                "elapsed_seconds": perf_counter() - start,
            }
        )
        if perf_counter() < deadline and (len(history) % 3 == 0 or not priced.columns):
            integer_master(2.0)
        if incumbent >= upper:
            certified = True
            break
        if priced.complete and not priced.columns:
            final_dual = repaired
            break
        if not priced.complete and perf_counter() >= deadline:
            break

    if final_dual is not None and not certified and perf_counter() < deadline:
        # Any integer solution strictly improving `incumbent` must score >= incumbent + 1
        # and can only include columns whose scaled reduced cost reaches `threshold`.
        d = final_dual.objective(areas, policy_budget, coordination_budget)
        threshold = (incumbent + 1) * scale - d
        closure = cat.price(final_dual, threshold, deadline=deadline)
        for c in closure.columns:
            cat.columns[c.id] = c
        history.append(
            {
                "phase": "integer_closure",
                "threshold_scaled": threshold,
                "new_columns": len(closure.columns),
                "complete": closure.complete,
                "stats": closure.stats,
                "elapsed_seconds": perf_counter() - start,
            }
        )
        if closure.complete and perf_counter() < deadline:
            result = integer_master(deadline - perf_counter())
            if result is not None and result.status == "OPTIMAL":
                upper = incumbent
                certified = True
                certificate = {
                    "kind": "reduced_cost_integer_closure",
                    "dual": final_dual.__dict__,
                    "objective_scaled": d,
                    "threshold_scaled": threshold,
                    "closure_complete": True,
                }
        elif perf_counter() < deadline:
            integer_master(deadline - perf_counter())

    if not certified and perf_counter() < deadline:
        integer_master(deadline - perf_counter())
    if incumbent >= upper:
        certified = True
    if upper < incumbent:
        raise RuntimeError("invalid implicit upper bound")

    return ColumnResult(
        incumbent,
        upper,
        "OPTIMAL" if certified else "TIME_LIMIT",
        selected,
        policies,
        tuple(cat.columns.values()),
        cat.scores,
        history,
        certificate,
        perf_counter() - start,
    )
