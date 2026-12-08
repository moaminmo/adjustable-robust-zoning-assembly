"""Dwelling-unit capacity translation over geometric footprint evaluations."""

from dataclasses import dataclass
from math import floor
import numpy as np
from .topology import vertices


@dataclass(frozen=True)
class Typology:
    """Floor-area, storey, efficiency, and unit-size parameters for one reform regime."""

    far_milli: int
    floors: int
    usable_milli: int = 800
    unit_area_sqm: int = 80
    source: str = "SCENARIO_PARAMETER"

    def validate(self) -> None:
        params = (self.far_milli, self.floors, self.usable_milli, self.unit_area_sqm)
        if any(type(v) is not int or v <= 0 for v in params):
            raise ValueError("positive integer typology parameters required")
        if self.usable_milli > 1000:
            raise ValueError("usable fraction exceeds one")

    def gross_units(self, footprint: int, site_area: float) -> int:
        # Floor pooled FAR allowance before converting usable floor area to whole dwellings.
        floor_area = min(int(footprint) * self.floors, floor(site_area * self.far_milli / 1000))
        return floor_area * self.usable_milli // (1000 * self.unit_area_sqm)


class CapacityOracle:
    """Wraps a geometric placement oracle to score net dwelling additions."""

    def __init__(self, geometry, typologies, existing_units):
        if len(typologies) != len(geometry.clearances) or len(existing_units) != len(
            geometry.parcels
        ):
            raise ValueError("one typology per package and observed stock per parcel required")
        for rule in typologies:
            rule.validate()
        if any(type(v) is not int or v < 0 for v in existing_units):
            raise ValueError("missing, fractional or negative observed units are not zero")

        self.geometry = geometry
        self.typologies = tuple(typologies)
        self.existing = tuple(existing_units)
        self.parcels = geometry.parcels
        self.parcel_areas = geometry.parcel_areas
        self.parcel_bounds = geometry.parcel_bounds
        self.clearances = geometry.clearances
        self.witnesses = {}
        self.calls = 0

        max_area = int(geometry.values[0])
        ceiling = max(
            max_area * t.floors * t.usable_milli // (1000 * t.unit_area_sqm) for t in typologies
        )
        self.values = np.array([ceiling], dtype=np.int64)

    def metadata_upper(self, area: float, bounds: tuple[float, float, float, float]) -> int:
        footprint = self.geometry.metadata_upper(area, bounds)
        relaxed_area = area + self.geometry.rules.upper_area_tolerance_sqm
        return max(t.gross_units(footprint, relaxed_area) for t in self.typologies)

    def coarse_upper_bound(self, mask: int, policy: int) -> int:
        indices = tuple(vertices(mask))
        area = (
            sum(self.parcel_areas[i] for i in indices)
            + self.geometry.rules.upper_area_tolerance_sqm
        )
        removed = sum(self.existing[i] for i in indices)
        footprint = self.geometry.coarse_upper_bound(mask, policy)
        return max(0, self.typologies[policy].gross_units(footprint, area) - removed)

    def evaluate(self, candidate) -> int:
        self.calls += 1
        footprint = self.geometry.evaluate(candidate)
        site = self.geometry.sites[candidate.parcels]
        rule = self.typologies[candidate.policy]
        gross = rule.gross_units(footprint, site.area)
        removed = sum(self.existing[i] for i in vertices(candidate.parcels))
        net = max(0, gross - removed)
        witness = self.geometry.witnesses[candidate.id]
        self.witnesses[candidate.id] = (
            None
            if witness is None
            else {
                **witness,
                "gross_modeled_units": gross,
                "observed_units_removed": removed,
                "net_modeled_units": net,
                "typology": rule.__dict__,
            }
        )
        return net
