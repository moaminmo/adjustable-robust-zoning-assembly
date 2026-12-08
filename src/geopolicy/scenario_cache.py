"""Memoized local-event options and prefix states for RecourseBank evaluations."""

from .resilient_frontier import RecourseBank


class PrefixRecourseBank(RecourseBank):
    """Caches local option lists per area/event mask and cross-area DP prefixes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.signature_options = {}
        self.prefix_states = {}

    def options(self, event, area: int, package: int):
        s, blocked = event
        local_blocked = (blocked >> self.offsets[area]) & ((1 << self.sizes[area]) - 1)
        key = (s, area, package, local_blocked)
        if key not in self.signature_options:
            self.signature_options[key] = super().options(event, area, package)
        return self.signature_options[key]

    def recourse(self, policy, event, cap: int | None, *, witness: bool = False):
        if witness:
            return super().recourse(policy, event, cap, witness=True)

        self.policy_cost(policy)
        if cap is not None and (type(cap) is not int or cap < 0):
            raise ValueError("nonnegative integer exposure cap required")
        if not hasattr(self, "_event_set"):
            self._event_set = frozenset(self.events)
        if event not in self._event_set:
            raise ValueError("unknown event")

        key = (tuple(policy), event, cap)
        if key in self.value_cache:
            self.cache_hits += 1
            return self.value_cache[key]

        self.evaluations += 1
        states = {(0, 0): 0}
        prefix = ()
        for a, r in enumerate(policy):
            options = self.options(event, a, r)
            prefix = prefix + (id(options),)
            cache_key = (cap, prefix)
            if cache_key not in self.prefix_states:
                nxt = {}
                for (q, d), gain in states.items():
                    for v in options:
                        q2 = q + v["coordination"]
                        d2 = 0 if cap is None else d + v["exposed_units"]
                        if q2 <= self.q and (cap is None or d2 <= cap):
                            resource = (q2, d2)
                            value = gain + v["gain"]
                            if value > nxt.get(resource, -1):
                                nxt[resource] = value
                self.prefix_states[cache_key] = nxt
            states = self.prefix_states[cache_key]

        value = max(states.values())
        self.value_cache[key] = value
        return value
