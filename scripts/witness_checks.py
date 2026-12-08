"""Independent layout-catalog membership check for selected rectangular footprints."""

from math import cos, hypot, radians, sin
from shapely.geometry import Polygon


def check_catalogue_membership(witness: dict, rectangle, site, templates: dict) -> None:
    """Assert that ``rectangle`` matches an allowed template, orientation, and anchor."""
    width = witness["width_m"]
    depth = witness["depth_m"]
    angle = witness["angle_degrees"]
    assert width in templates["widths"]
    assert depth in templates["depths"]
    assert angle in templates["angles"]

    cx, cy = witness["centre_xy"]
    x0, y0, x1, y1 = site.bounds
    anchors = [
        (x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy)
        for fx in templates["fractions"]
        for fy in templates["fractions"]
    ]
    anchors.append((site.centroid.x, site.centroid.y))
    assert min(hypot(cx - x, cy - y) for x, y in anchors) <= 1e-6

    rad = radians(angle)
    c, s = cos(rad), sin(rad)
    points = [
        (cx + x * c - y * s, cy + x * s + y * c)
        for x, y in [
            (-width / 2, -depth / 2),
            (width / 2, -depth / 2),
            (width / 2, depth / 2),
            (-width / 2, depth / 2),
        ]
    ]
    expected = Polygon(points)
    assert expected.symmetric_difference(rectangle).area <= 1e-5
