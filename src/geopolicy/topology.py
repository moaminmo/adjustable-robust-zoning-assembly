"""Duplicate-free connected-set enumeration via a canonical parent tree."""

from itertools import combinations


def vertices(mask: int):
    """Yield zero-based vertex indices set in a parcel bitmask."""
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def graph_masks(n: int, edges) -> tuple[int, ...]:
    """Build adjacency bitmasks for an undirected graph on ``n`` vertices."""
    if n < 0:
        raise ValueError("n must be nonnegative")
    adj = [0] * n
    for a, b in edges:
        if not (0 <= a < n and 0 <= b < n) or a == b:
            raise ValueError("invalid edge")
        adj[a] |= 1 << b
        adj[b] |= 1 << a
    return tuple(adj)


def connected(mask: int, adj) -> bool:
    """Return True if the nonempty vertex subset ``mask`` induces a connected subgraph."""
    if not mask:
        return False
    seen = frontier = mask & -mask
    while frontier:
        neighbors = 0
        for v in vertices(frontier):
            neighbors |= adj[v]
        frontier = neighbors & mask & ~seen
        seen |= frontier
    return seen == mask


def canonical_parent(mask: int, adj) -> int:
    """Delete the largest removable non-root vertex while preserving connectivity."""
    root = mask & -mask
    for v in reversed(tuple(vertices(mask & ~root))):
        smaller = mask ^ (1 << v)
        if connected(smaller, adj):
            return smaller
    return 0


def connected_sets(adj, k: int):
    """Yield every nonempty connected subset of size at most ``k`` exactly once."""
    if k < 1:
        raise ValueError("k must be positive")

    def visit(mask: int, root: int):
        yield mask
        if mask.bit_count() >= k:
            return
        boundary = 0
        for v in vertices(mask):
            boundary |= adj[v]
        boundary &= ~mask & ~((1 << (root + 1)) - 1)
        for v in vertices(boundary):
            child = mask | (1 << v)
            if canonical_parent(child, adj) == mask:
                yield from visit(child, root)

    for root in range(len(adj)):
        yield from visit(1 << root, root)


def exhaustive_connected_sets(adj, k: int):
    """Reference enumerator scanning all vertex subsets up to size ``k``."""
    for size in range(1, min(k, len(adj)) + 1):
        for subset in combinations(range(len(adj)), size):
            mask = sum(1 << v for v in subset)
            if connected(mask, adj):
                yield mask
