"""Graph-agnostic additive support upper bounds via resource dynamic programming."""

from math import ceil
from .capacity import CapacityOracle
from .fast_geometry import FastRectangleOracle


def parcel_charges(oracle, policy: int) -> tuple[int, ...]:
    """Compute subadditive per-parcel support charges ``c_{i,r}`` under ``policy``."""
    if isinstance(oracle, CapacityOracle):
        typology = oracle.typologies[policy]
        tolerance = oracle.geometry.rules.upper_area_tolerance_sqm
        ceiling = int(oracle.values[0])
        return tuple(
            min(
                ceiling,
                max(
                    0,
                    ceil(
                        (area + tolerance)
                        * typology.far_milli
                        * typology.usable_milli
                        / (1_000_000 * typology.unit_area_sqm)
                    )
                    - stock,
                ),
            )
            for area, stock in zip(oracle.parcel_areas, oracle.existing)
        )
    if isinstance(oracle, FastRectangleOracle):
        tolerance = oracle.rules.upper_area_tolerance_sqm
        ceiling = int(oracle.values[0])
        return tuple(min(ceiling, ceil(area + tolerance)) for area in oracle.parcel_areas)
    return (int(oracle.values[0]),) * len(oracle.parcels)


def support_bound(catalogue) -> dict | None:
    """Compute a global upper bound by DP over policy credits and coordination limits.

    Since every multi-parcel project has ``|S_p| <= 2 * q_p``, at most ``2q`` parcels
    in an area with local coordination ``q`` can upgrade from singleton values to their
    additive support charges. Returns ``None`` until all affordable singletons are cached.
    """
    budget = catalogue.budget
    coord = catalogue.coord
    tables = []

    for a, area in enumerate(catalogue.areas):
        options = []
        for r, cost in enumerate(area.costs):
            if cost > budget:
                continue
            ids = [catalogue.identity(a, 1 << i, r) for i in range(len(area.adj))]
            if any(cid not in catalogue.scores for cid in ids):
                return None
            single = [catalogue.scores[cid] for cid in ids]
            charges = parcel_charges(area.oracle, r)
            if any(s > c for s, c in zip(single, charges)):
                raise ArithmeticError("invalid parcel support charge")
            increments = sorted((c - s for c, s in zip(charges, single)), reverse=True)
            prefix = [0]
            for value in increments:
                prefix.append(prefix[-1] + value)
            values = [sum(single) + prefix[min(2 * q, len(increments))] for q in range(coord + 1)]
            options.append(
                {
                    "policy": r,
                    "cost": cost,
                    "singletons": single,
                    "charges": list(charges),
                    "values": values,
                }
            )
        tables.append(options)

    states = {(0, 0): 0}
    for options in tables:
        next_states = {}
        for (cost0, q0), value0 in states.items():
            for option in options:
                cost = cost0 + option["cost"]
                if cost > budget:
                    continue
                for q in range(coord - q0 + 1):
                    key = (cost, q0 + q)
                    value = value0 + option["values"][q]
                    if value > next_states.get(key, -1):
                        next_states[key] = value
        states = next_states

    if not states:
        raise ValueError("no feasible policy allocation")
    return {
        "kind": "coordination_area_support_dp",
        "upper_bound": max(states.values()),
        "policy_budget": budget,
        "coordination_budget": coord,
        "area_tables": tables,
    }
