"""Finite rectangular building-footprint placement oracle on cadastral assemblies."""

from dataclasses import dataclass
from math import cos, radians, sin
import numpy as np
from shapely import covers, polygons, union_all


@dataclass(frozen=True)
class PlacementRules:
    widths: tuple[int, ...] = (6, 9, 12, 18, 24)
    depths: tuple[int, ...] = (9, 12, 18, 24, 36)
    angles: tuple[int, ...] = (0, 45, 90, 135)
    fractions: tuple[float, ...] = (0.25, 0.5, 0.75)
    upper_length_tolerance_m: float = 0.001
    upper_area_tolerance_sqm: float = 1.0


class RectangleOracle:
    """Evaluates the largest feasible catalog rectangle within an inset assembly."""

    def __init__(self, parcels, clearances=(2.0, 1.0), rules=PlacementRules()):
        if any(not p.is_valid or p.is_empty or p.area <= 0 for p in parcels):
            raise ValueError("valid nonempty polygonal parcels required")
        if any(c < 0 for c in clearances):
            raise ValueError("clearance must be nonnegative")

        self.parcels = tuple(parcels)
        self.clearances = tuple(clearances)
        self.rules = rules
        self.sites = {}
        self.envelopes = {}
        self.witnesses = {}
        self.calls = 0

        self.templates = []
        for width in rules.widths:
            for depth in rules.depths:
                if type(width) is not int or type(depth) is not int or min(width, depth) <= 0:
                    raise ValueError("positive integer template dimensions required")
                for angle in rules.angles:
                    rad = radians(angle)
                    c, s = cos(rad), sin(rad)
                    coords = np.array(
                        [
                            [-width / 2, -depth / 2],
                            [width / 2, -depth / 2],
                            [width / 2, depth / 2],
                            [-width / 2, depth / 2],
                            [-width / 2, -depth / 2],
                        ]
                    )
                    rotated = coords @ np.array([[c, s], [-s, c]])
                    self.templates.append((width * depth, width, depth, angle, rotated))

        self.templates.sort(key=lambda t: (-t[0], t[1], t[2], t[3]))
        self.parcel_bounds = tuple(p.bounds for p in self.parcels)
        self.parcel_areas = tuple(p.area for p in self.parcels)

    def coarse_upper_bound(self, mask: int, policy: int) -> int:
        """Admissible metadata-only upper bound using summed parcel areas and bounding box."""
        indices = [i for i in range(len(self.parcels)) if mask & (1 << i)]
        if not indices:
            return 0
        width = max(self.parcel_bounds[i][2] for i in indices) - min(
            self.parcel_bounds[i][0] for i in indices
        )
        depth = max(self.parcel_bounds[i][3] for i in indices) - min(
            self.parcel_bounds[i][1] for i in indices
        )
        area = sum(self.parcel_areas[i] for i in indices)
        for value, _, _, _, coords in self.templates:
            spans = np.ptp(coords, axis=0)
            if (
                value <= area + self.rules.upper_area_tolerance_sqm
                and spans[0] <= width + self.rules.upper_length_tolerance_m
                and spans[1] <= depth + self.rules.upper_length_tolerance_m
            ):
                return value
        return 0

    def envelope(self, mask: int, policy: int):
        """Return the miter-inset buildable polygon for ``mask`` under ``policy``."""
        key = (mask, policy)
        if key not in self.envelopes:
            if mask not in self.sites:
                items = [p for i, p in enumerate(self.parcels) if mask & (1 << i)]
                self.sites[mask] = union_all(items)
            site = self.sites[mask]
            clearance = self.clearances[policy]
            self.envelopes[key] = site.buffer(-clearance, join_style="mitre") if clearance else site
        return self.envelopes[key]

    def upper_bound(self, mask: int, policy: int) -> int:
        """Upper bound derived from the inset envelope's area and bounding box."""
        env = self.envelope(mask, policy)
        if env.is_empty:
            return 0
        x0, y0, x1, y1 = env.bounds
        tol = self.rules.upper_length_tolerance_m
        for area, _, _, _, coords in self.templates:
            spans = np.ptp(coords, axis=0)
            if (
                area <= env.area + self.rules.upper_area_tolerance_sqm
                and spans[0] <= x1 - x0 + tol
                and spans[1] <= y1 - y0 + tol
            ):
                return area
        return 0

    def _anchor_points(self, site) -> np.ndarray:
        x0, y0, x1, y1 = site.bounds
        centres = [
            (x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy)
            for fx in self.rules.fractions
            for fy in self.rules.fractions
        ]
        centres.append((site.centroid.x, site.centroid.y))
        return np.array(sorted(set(centres)))

    def evaluate(self, candidate) -> int:
        """Find the largest catalog footprint contained in the candidate's inset envelope."""
        self.calls += 1
        env = self.envelope(candidate.parcels, candidate.policy)
        if env.is_empty:
            self.witnesses[candidate.id] = None
            return 0
        centres = self._anchor_points(self.sites[candidate.parcels])
        for area, width, depth, angle, coords in self.templates:
            choices = polygons(coords[None, :, :] + centres[:, None, :])
            fits = np.asarray(covers(env, choices))
            if fits.any():
                index = int(np.flatnonzero(fits)[0])
                rectangle = choices[index]
                self.witnesses[candidate.id] = {
                    "area_sqm": area,
                    "width_m": width,
                    "depth_m": depth,
                    "angle_degrees": angle,
                    "centre_xy": centres[index].tolist(),
                    "rectangle_wkt": rectangle.wkt,
                    "envelope_wkt": env.wkt,
                }
                return area
        self.witnesses[candidate.id] = None
        return 0
