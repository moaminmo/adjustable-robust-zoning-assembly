"""Vectorized vertex-containment pre-screen for exact rectangle placement."""

import numpy as np
from shapely import covers, intersects_xy, polygons, prepare
from .fast_geometry import FastRectangleOracle


class CornerRectangleOracle(FastRectangleOracle):
    """Screens template-anchor pairs by checking all four corners before polygon covers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.coords = np.array([t[4] for t in self.templates])

    def evaluate(self, candidate) -> int:
        self.calls += 1
        env = self.envelope(candidate.parcels, candidate.policy)
        if env.is_empty:
            self.witnesses[candidate.id] = None
            return 0

        x0, y0, x1, y1 = env.bounds
        eligible = self.values <= env.area + self.rules.upper_area_tolerance_sqm
        eligible &= np.all(
            self.spans <= np.array([x1 - x0, y1 - y0]) + self.rules.upper_length_tolerance_m,
            axis=1,
        )
        indices = np.flatnonzero(eligible)
        if not len(indices):
            self.witnesses[candidate.id] = None
            return 0

        centres = self._anchor_points(self.sites[candidate.parcels])
        prepare(env)
        corners = self.coords[indices, None, :4, :] + centres[None, :, None, :]
        viable = np.all(intersects_xy(env, corners[:, :, :, 0], corners[:, :, :, 1]), axis=2)

        for row in np.flatnonzero(np.any(viable, axis=1)):
            index = indices[row]
            area, width, depth, angle, coords = self.templates[index]
            anchors = np.flatnonzero(viable[row])
            choices = polygons(coords[None, :, :] + centres[anchors, None, :])
            fits = np.asarray(covers(env, choices))
            if fits.any():
                fit = int(np.flatnonzero(fits)[0])
                anchor_idx = int(anchors[fit])
                rectangle = choices[fit]
                self.witnesses[candidate.id] = {
                    "area_sqm": area,
                    "width_m": width,
                    "depth_m": depth,
                    "angle_degrees": angle,
                    "centre_xy": centres[anchor_idx].tolist(),
                    "rectangle_wkt": rectangle.wkt,
                    "envelope_wkt": env.wkt,
                }
                return area

        self.witnesses[candidate.id] = None
        return 0
