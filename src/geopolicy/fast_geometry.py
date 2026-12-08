"""Accelerated rectangle placement using prepared GEOS geometries and bounding filters."""

import numpy as np
from shapely import covers, polygons, prepare
from .geometry import RectangleOracle
from .topology import vertices


class FastRectangleOracle(RectangleOracle):
    """Filters templates against envelope bounds before invoking polygon containment."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.values = np.array([t[0] for t in self.templates], dtype=np.int64)
        self.spans = np.array([np.ptp(t[4], axis=0) for t in self.templates])
        self.metadata_bounds = {}

    def metadata_upper(self, area: float, bounds: tuple[float, float, float, float]) -> int:
        x0, y0, x1, y1 = bounds
        eligible = self.values <= area + self.rules.upper_area_tolerance_sqm
        eligible &= self.spans[:, 0] <= x1 - x0 + self.rules.upper_length_tolerance_m
        eligible &= self.spans[:, 1] <= y1 - y0 + self.rules.upper_length_tolerance_m
        found = np.flatnonzero(eligible)
        return int(self.values[found[0]]) if len(found) else 0

    def coarse_upper_bound(self, mask: int, policy: int) -> int:
        if mask not in self.metadata_bounds:
            ix = tuple(vertices(mask))
            bounds = (
                min(self.parcel_bounds[i][0] for i in ix),
                min(self.parcel_bounds[i][1] for i in ix),
                max(self.parcel_bounds[i][2] for i in ix),
                max(self.parcel_bounds[i][3] for i in ix),
            )
            total_area = sum(self.parcel_areas[i] for i in ix)
            self.metadata_bounds[mask] = self.metadata_upper(total_area, bounds)
        return self.metadata_bounds[mask]

    def upper_bound(self, mask: int, policy: int) -> int:
        env = self.envelope(mask, policy)
        return 0 if env.is_empty else self.metadata_upper(env.area, env.bounds)

    def evaluate(self, candidate) -> int:
        self.calls += 1
        env = self.envelope(candidate.parcels, candidate.policy)
        if env.is_empty:
            self.witnesses[candidate.id] = None
            return 0
        upper = self.metadata_upper(env.area, env.bounds)
        if upper == 0:
            self.witnesses[candidate.id] = None
            return 0

        centres = self._anchor_points(self.sites[candidate.parcels])
        prepare(env)
        span_limit = (
            np.array([env.bounds[2] - env.bounds[0], env.bounds[3] - env.bounds[1]])
            + self.rules.upper_length_tolerance_m
        )
        eligible = (self.values <= upper) & np.all(self.spans <= span_limit, axis=1)
        for index in np.flatnonzero(eligible):
            area, width, depth, angle, coords = self.templates[index]
            choices = polygons(coords[None, :, :] + centres[:, None, :])
            fits = np.asarray(covers(env, choices))
            if fits.any():
                i = int(np.flatnonzero(fits)[0])
                rectangle = choices[i]
                self.witnesses[candidate.id] = {
                    "area_sqm": area,
                    "width_m": width,
                    "depth_m": depth,
                    "angle_degrees": angle,
                    "centre_xy": centres[i].tolist(),
                    "rectangle_wkt": rectangle.wkt,
                    "envelope_wkt": env.wkt,
                }
                return area
        self.witnesses[candidate.id] = None
        return 0
