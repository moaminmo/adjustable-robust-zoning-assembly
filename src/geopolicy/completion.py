"""Admissible completion bounds over canonical connected-assembly search trees."""

from dataclasses import dataclass
from .topology import canonical_parent, vertices


@dataclass
class PricingArea:
    key: str
    adj: tuple[int, ...]
    oracle: object
    costs: tuple[int, ...] = (0, 1)


class CompletionTree:
    """Canonical connected-set expansion tree with bounding-box and area relaxations."""

    def __init__(self, area: PricingArea, max_assembly: int, use_completion_bound: bool = True):
        if type(max_assembly) is not int or max_assembly < 1:
            raise ValueError("positive integer max_assembly required")
        self.area = area
        self.k = max_assembly
        self.use_completion_bound = use_completion_bound
        self.cache = {}

    def children(self, mask: int):
        """Yield valid canonical-tree child masks extending ``mask`` by one adjacent parcel."""
        if mask.bit_count() >= self.k:
            return
        root = (mask & -mask).bit_length() - 1
        boundary = 0
        for v in vertices(mask):
            boundary |= self.area.adj[v]
        boundary &= ~mask & ~((1 << (root + 1)) - 1)
        for v in vertices(boundary):
            child = mask | (1 << v)
            if canonical_parent(child, self.area.adj) == mask:
                yield child

    def reachable(self, mask: int) -> int:
        """Return a bitmask covering all parcels reachable in <= ``k`` hops from ``mask``."""
        hops = self.k - mask.bit_count()
        root = (mask & -mask).bit_length() - 1
        allowed = ~((1 << root) - 1)
        seen = frontier = mask
        for _ in range(hops):
            neighbors = 0
            for v in vertices(frontier):
                neighbors |= self.area.adj[v]
            frontier = neighbors & allowed & ~seen
            seen |= frontier
            if not frontier:
                break
        return seen

    def upper(self, mask: int) -> int:
        """Return an upper bound on the score of any connected descendant of ``mask``."""
        if not self.use_completion_bound:
            return int(self.area.oracle.values[0])
        if mask in self.cache:
            return self.cache[mask]

        oracle = self.area.oracle
        reachable = self.reachable(mask)
        extra = tuple(vertices(reachable & ~mask))
        present = tuple(vertices(mask))
        slots = self.k - len(present)

        area = sum(oracle.parcel_areas[i] for i in present) + sum(
            sorted((oracle.parcel_areas[i] for i in extra), reverse=True)[:slots]
        )
        possible = present + extra
        bounds = (
            min(oracle.parcel_bounds[i][0] for i in possible),
            min(oracle.parcel_bounds[i][1] for i in possible),
            max(oracle.parcel_bounds[i][2] for i in possible),
            max(oracle.parcel_bounds[i][3] for i in possible),
        )
        result = oracle.metadata_upper(area, bounds)
        self.cache[mask] = result
        return result
