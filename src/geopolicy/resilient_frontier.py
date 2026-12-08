"""Certified worst-case capacity frontier solver and exhaustive verifier (Algorithm 4)."""

from dataclasses import replace
from itertools import product
from math import floor
from time import perf_counter
from .local_frontiers import packing_frontier


class RecourseBank:
    """Exact local Pareto packings and cross-area resource DP across stress events."""

    def __init__(self, scenarios, area_sizes, parcel_stock, coordination: int, blocked_masks=None):
        self.scenarios = tuple(scenarios)
        self.sizes = tuple(area_sizes)
        self.stock = tuple(parcel_stock)
        if not self.scenarios:
            raise ValueError("at least one scenario required")
        self.first = self.scenarios[0].instance
        if (
            any(type(n) is not int or not 1 <= n <= 20 for n in self.sizes)
            or sum(self.sizes) != self.first.n_parcels
            or len(self.sizes) != len(self.first.policy_costs)
        ):
            raise ValueError("disjoint area sizes of 1..20 required")
        if len(self.stock) != self.first.n_parcels or any(
            type(v) is not int or v < 0 for v in self.stock
        ):
            raise ValueError("nonnegative observed integer parcel stock required")
        if type(coordination) is not int or coordination < 0:
            raise ValueError("nonnegative integer coordination required")
        if len({s.name for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("unique scenario names required")

        self.q = coordination
        self.offsets = tuple(sum(self.sizes[:a]) for a in range(len(self.sizes)))
        self.costs = self.first.policy_costs
        self.local = {}

        for s, scenario in enumerate(self.scenarios):
            scenario.validate()
            if (
                scenario.instance.n_parcels != self.first.n_parcels
                or scenario.instance.policy_costs != self.costs
            ):
                raise ValueError("same parcels and policy costs required")
            for c in scenario.instance.candidates:
                allowed = ((1 << self.sizes[c.area]) - 1) << self.offsets[c.area]
                if c.parcels & ~allowed:
                    raise ValueError("projects may not cross policy areas")
                expected = sum(v for i, v in enumerate(self.stock) if c.parcels & (1 << i))
                if scenario.exposed_units[c.id] != expected:
                    raise ValueError("project exposure must equal additive parcel stock")
            for a in range(len(self.sizes)):
                for r in range(len(self.costs[a])):
                    self.local[s, a, r] = tuple(
                        c
                        for c in scenario.instance.candidates
                        if c.area == a and c.policy == r and c.gain > 0
                    )

        masks = (
            (0, *(1 << i for i in range(self.first.n_parcels)))
            if blocked_masks is None
            else tuple(blocked_masks)
        )
        if (
            not masks
            or len(set(masks)) != len(masks)
            or any(type(m) is not int or m < 0 or m >> self.first.n_parcels for m in masks)
        ):
            raise ValueError("unique valid blocked parcel masks required")

        self.events = tuple((s, m) for s in range(len(self.scenarios)) for m in masks)
        self.option_cache = {}
        self.value_cache = {}
        self.evaluations = 0
        self.cache_hits = 0
        self.upper = min(sum(max(0, c.gain) for c in s.instance.candidates) for s in self.scenarios)

    def policy_cost(self, policy) -> int:
        if len(policy) != len(self.costs) or any(
            type(r) is not int or not 0 <= r < len(self.costs[a]) for a, r in enumerate(policy)
        ):
            raise ValueError("invalid policy")
        return sum(self.costs[a][r] for a, r in enumerate(policy))

    def options(self, event, area: int, package: int):
        s, blocked = event
        offset = self.offsets[area]
        candidates = tuple(
            replace(c, parcels=c.parcels >> offset)
            for c in self.local[s, area, package]
            if not (c.parcels & blocked)
        )
        exposure = self.scenarios[s].exposed_units
        key = (
            self.sizes[area],
            self.q,
            tuple((c.id, c.parcels, c.gain, c.coordination, exposure[c.id]) for c in candidates),
        )
        if key not in self.option_cache:
            self.option_cache[key] = packing_frontier(
                candidates, exposure, self.sizes[area], self.q
            )
        return self.option_cache[key]

    def recourse(self, policy, event, cap: int | None, *, witness: bool = False):
        self.policy_cost(policy)
        if cap is not None and (type(cap) is not int or cap < 0):
            raise ValueError("nonnegative integer exposure cap required")
        if event not in self.events:
            raise ValueError("unknown event")

        key = (tuple(policy), event, cap)
        if not witness and key in self.value_cache:
            self.cache_hits += 1
            return self.value_cache[key]

        self.evaluations += 1
        states = {(0, 0): (0, ())}
        for a, r in enumerate(policy):
            nxt = {}
            options = self.options(event, a, r)
            for (q, d), (gain, ids) in states.items():
                for v in options:
                    q2 = q + v["coordination"]
                    d2 = 0 if cap is None else d + v["exposed_units"]
                    if q2 <= self.q and (cap is None or d2 <= cap):
                        new_gain = gain + v["gain"]
                        resource = (q2, d2)
                        if new_gain > nxt.get(resource, (-1, ()))[0]:
                            nxt[resource] = (
                                new_gain,
                                ids + v["selected"] if witness else (),
                            )
            states = nxt

        value, selected = max(states.values(), key=lambda row: row[0])
        self.value_cache[key] = value
        if not witness:
            return value

        cs = {c.id: c for c in self.scenarios[event[0]].instance.candidates}
        return {
            "event": list(event),
            "scenario": self.scenarios[event[0]].name,
            "blocked": event[1],
            "gain": value,
            "selected": list(selected),
            "coordination": sum(cs[c].coordination for c in selected),
            "exposed_units": sum(self.scenarios[event[0]].exposed_units[c] for c in selected),
        }

    def worst(self, policy, cap: int | None, *, deadline: float = float("inf")) -> dict | None:
        values = []
        for event in self.events:
            if perf_counter() >= deadline:
                return None
            values.append(self.recourse(policy, event, cap))
        k = min(range(len(values)), key=values.__getitem__)
        return {"capacity": values[k], "worst_event": self.events[k], "values": values}


def capacity_master(
    bank: RecourseBank,
    events,
    budget: int,
    cap: int | None,
    time_limit: float,
    hint=None,
) -> dict:
    """Solve the restricted-event max-min CP-SAT master over cached local frontiers."""
    from ortools.sat.python import cp_model

    start = perf_counter()
    model = cp_model.CpModel()
    x = [
        [model.NewBoolVar(f"x_{a}_{r}") for r in range(len(costs))]
        for a, costs in enumerate(bank.costs)
    ]
    for row in x:
        model.AddExactlyOne(row)
    model.Add(
        sum(v * bank.costs[a][r] for a, row in enumerate(x) for r, v in enumerate(row)) <= budget
    )
    capacity = model.NewIntVar(0, bank.upper, "guaranteed_capacity")

    for j, event in enumerate(events):
        terms = []
        for a in range(len(bank.sizes)):
            row = []
            for r in range(len(x[a])):
                for k, p in enumerate(bank.options(event, a, r)):
                    if p["coordination"] > bank.q or (cap is not None and p["exposed_units"] > cap):
                        continue
                    v = model.NewBoolVar(f"z_{j}_{a}_{r}_{k}")
                    model.Add(v <= x[a][r])
                    terms.append((v, p))
                    row.append(v)
            model.AddExactlyOne(row)
        model.Add(sum(v * p["coordination"] for v, p in terms) <= bank.q)
        if cap is not None:
            model.Add(sum(v * p["exposed_units"] for v, p in terms) <= cap)
        model.Add(capacity <= sum(v * p["gain"] for v, p in terms))

    model.Maximize(capacity)
    if hint is not None:
        for a, row in enumerate(x):
            for r, v in enumerate(row):
                model.AddHint(v, int(hint[a] == r))

    remaining = time_limit - (perf_counter() - start)
    if remaining <= 0:
        return {"status": "NOT_SOLVED", "upper": bank.upper}

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = remaining
    status = solver.Solve(model)
    out = {"status": solver.StatusName(status), "upper": bank.upper}
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        out.update(
            upper=floor(solver.BestObjectiveBound() + 1e-6),
            master_capacity=int(solver.Value(capacity)),
            policy=tuple(next(r for r, v in enumerate(row) if solver.Value(v)) for row in x),
        )
    return out


def solve_capacity(
    bank: RecourseBank,
    budget: int,
    cap: int | None,
    *,
    time_limit: float = 120,
    initial_policy=None,
    seed_events=None,
    monolithic: bool = False,
) -> dict:
    """Algorithm 4: evaluate certified worst-case capacity ``C(budget, cap)``."""
    if type(budget) is not int or budget < 0:
        raise ValueError("nonnegative integer reform budget required")
    if cap is not None and (type(cap) is not int or cap < 0):
        raise ValueError("nonnegative integer exposure cap required")
    if time_limit < 0:
        raise ValueError("nonnegative time limit required")

    start = perf_counter()
    deadline = start + time_limit
    zero = (0,) * len(bank.sizes)
    policy = zero if initial_policy is None else tuple(initial_policy)
    if bank.policy_cost(policy) > budget:
        raise ValueError("initial policy exceeds budget")

    lower, upper = 0, bank.upper
    best_policy = zero
    best_check = None
    active = list(bank.events if monolithic else (seed_events or [bank.events[0]]))
    if not active or len(set(active)) != len(active) or any(e not in bank.events for e in active):
        raise ValueError("valid unique active events required")

    initial = bank.worst(policy, cap, deadline=deadline)
    if initial is not None:
        lower = initial["capacity"]
        best_policy = policy
        best_check = initial
        if initial["worst_event"] not in active:
            active.append(initial["worst_event"])

    history = []
    while perf_counter() < deadline and lower < upper:
        master = capacity_master(bank, active, budget, cap, deadline - perf_counter(), policy)
        upper = min(upper, master["upper"])
        if "policy" not in master:
            history.append({"active_events": len(active), **master})
            break

        policy = master["policy"]
        checked = bank.worst(policy, cap, deadline=deadline)
        record = {"active_events": len(active), **master}
        if checked is None:
            record["separation"] = "INCOMPLETE"
            history.append(record)
            break

        record.update(
            full_capacity=checked["capacity"],
            worst_event=list(checked["worst_event"]),
        )
        history.append(record)
        if checked["capacity"] > lower or best_check is None:
            lower = checked["capacity"]
            best_policy = policy
            best_check = checked
        if lower > upper:
            raise ArithmeticError("inconsistent certified capacity bounds")
        if lower == upper:
            break
        if checked["worst_event"] in active:
            break
        active.append(checked["worst_event"])

    return {
        "status": "OPTIMAL" if lower == upper else "BOUNDED",
        "capacity_lower": lower,
        "capacity_upper": upper,
        "budget": budget,
        "exposure_cap": cap,
        "policy": list(best_policy),
        "policy_cost": bank.policy_cost(best_policy),
        "full_policy_check": best_check,
        "active_events": [list(e) for e in active],
        "history": history,
        "seconds": perf_counter() - start,
        "local_frontiers": len(bank.option_cache),
        "recourse_evaluations": bank.evaluations,
        "recourse_cache_hits": bank.cache_hits,
    }


def enumerate_capacity_frontier(bank: RecourseBank, cap: int | None, budgets) -> dict:
    """Exhaustively certify the capacity frontier across all common area policies."""
    budgets = tuple(sorted(set(budgets)))
    if not budgets or any(type(b) is not int or b < 0 for b in budgets):
        raise ValueError("nonempty integer budgets required")

    best = {b: {"capacity": 0, "policy": [0] * len(bank.sizes)} for b in budgets}
    policies = sorted(
        product(*(range(len(c)) for c in bank.costs)),
        key=lambda p: (bank.policy_cost(p), p),
    )
    audit = []

    for policy in policies:
        cost = bank.policy_cost(policy)
        eligible = [b for b in budgets if b >= cost]
        if not eligible:
            continue
        incumbent = min(best[b]["capacity"] for b in eligible)
        bound = bank.upper
        worst_event = None
        count = 0
        for event in bank.events:
            value = bank.recourse(policy, event, cap)
            count += 1
            if value < bound:
                bound = value
                worst_event = event
            if bound <= incumbent:
                break

        complete = count == len(bank.events)
        if complete:
            for b in eligible:
                if bound > best[b]["capacity"]:
                    best[b] = {"capacity": bound, "policy": list(policy)}
        audit.append(
            {
                "policy": list(policy),
                "cost": cost,
                "events_checked": count,
                "upper": bound,
                "incumbent": incumbent,
                "completed": complete,
                "worst_event": worst_event,
            }
        )

    return {
        "status": "EXHAUSTIVE_POLICY_CERTIFICATE",
        "frontier": best,
        "policies_checked": len(audit),
        "policy_audit": audit,
    }
