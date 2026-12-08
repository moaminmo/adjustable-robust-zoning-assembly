"""Independent verification of all 30 targeted sensitivity cells and equal-allocation bounds."""

from decimal import Decimal
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geopolicy.optimization import Candidate, Instance
from geopolicy.robust_policy import Scenario
from geopolicy.scenario_cache import PrefixRecourseBank
from pyproj import Transformer
from shapely import from_wkt, transform
from shapely.geometry import shape


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LocalCaps(PrefixRecourseBank):
    """Enforces equal per-borough limits ``q <= 2`` and ``d <= 4``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.filtered = {}

    def options(self, event, area: int, package: int):
        options = super().options(event, area, package)
        key = id(options)
        if key not in self.filtered:
            self.filtered[key] = [
                v for v in options if v["coordination"] <= 2 and v["exposed_units"] <= 4
            ]
        return self.filtered[key]


def rebuild(row: dict, local: bool = False):
    """Rebuild scenario bank directly from raw GeoJSON geometries and PLUTO fields."""
    group = row["group"]
    variant = row.get("variant", "reference")
    if variant in ("K6", "n15"):
        path = (
            ROOT
            / "results"
            / "targeted_sensitivity_v1"
            / "catalogues"
            / variant
            / group
            / "catalogue.json"
        )
    else:
        path = ROOT / "results" / "robust_capacity_v2" / group / "catalogue.json"

    d = read(path)
    stock = []
    areas = []
    units = []
    for a in d["inputs"]:
        source = {
            str(f["properties"]["bbl"]): f for f in read(ROOT / a["case"]["path"])["features"]
        }
        project = Transformer.from_crs(4326, a["case"]["epsg"], always_xy=True).transform
        attrs = []
        for b, w, e in zip(a["ids"], a["geometries_wkt"], a["observed_units"]):
            g = transform(shape(source[b]["geometry"]), project, interleaved=False)
            assert g.equals_exact(from_wkt(w), 1e-8)
            props = source[b]["properties"]["pluto"]
            assert Decimal(str(props["unitsres"])) == e
            attrs.append((Decimal(str(g.area)), Decimal(str(props["residfar"]))))
            stock.append(e)
        areas.append(attrs)
        units.append(a["observed_units"])

    scenarios = []
    q = row.get("q", 10)
    costs = tuple(row.get("costs", [0, 1, 1, 2]))
    k = row.get("k", 4)
    for stressed in range(-1, 5):
        cs = []
        exposed = {}
        for g in d["geometry_columns"]:
            a = g["area"]
            indices = [i for i in range(len(areas[a])) if (1 << i) & g["mask"]]
            if len(indices) > k:
                continue
            e = sum(units[a][i] for i in indices)
            assert e == g["exposed_units"]
            assert g["parcels"] == (g["mask"] << d["inputs"][a]["offset"])
            size = row.get("stressed_dwelling_area", 100) if a == stressed else 80
            for r in (2 * g["clearance"], 2 * g["clearance"] + 1):
                allowed = sum(areas[a][i][0] * (areas[a][i][1] + r % 2) for i in indices)
                gross = min((6 + 3 * (r % 2)) * g["footprint"], int(allowed))
                gain = max(0, (gross * 800) // (size * 1000) - e)
                if gain:
                    cid = f"{a}:{g['mask']}:{r}"
                    cs.append(Candidate(cid, g["parcels"], a, r, gain, len(indices) - 1))
                    exposed[cid] = e
        scenarios.append(
            Scenario(
                str(stressed),
                Instance(len(stock), (costs,) * 5, tuple(cs), 5 * max(costs), q),
                exposed,
                0,
            )
        )

    blocked = row.get("blocked_budget", 1)
    masks = [0]
    if blocked:
        masks.extend(1 << i for i in range(len(stock)))
    if blocked == 2:
        masks.extend((1 << i) | (1 << j) for i, j in combinations(range(len(stock)), 2))

    cls = LocalCaps if local else PrefixRecourseBank
    return cls(scenarios, [len(a["ids"]) for a in d["inputs"]], stock, q, blocked_masks=masks)


def verify(bank, capacity: int, policy, budget: int, cert: dict) -> dict:
    assert bank.policy_cost(policy) <= budget
    lower = bank.worst(tuple(policy), 20)["capacity"]
    assert lower == capacity
    expected = {p for p in product(range(4), repeat=5) if bank.policy_cost(p) <= budget}
    records = {tuple(r["policy"]): r for r in cert["policy_audit"]}
    assert set(records) == expected
    for p, r in records.items():
        event = tuple(r["worst_event"]) if r["worst_event"] is not None else bank.events[0]
        value = bank.recourse(p, event, 20)
        assert value == r["upper"] and value <= capacity, (p, value, capacity)
    return {
        "capacity": capacity,
        "policies_checked": len(records),
        "events_on_incumbent": len(bank.events),
        "status": "PASS",
    }


def main() -> None:
    start = time.perf_counter()
    out = ROOT / "results" / "targeted_sensitivity_v1"
    reports = []
    for row in read(out / "results.json")["rows"]:
        bank = rebuild(row)
        for res in row["results"]:
            cert = read(out / "certificates" / res["enumeration_certificate"])
            item = verify(bank, res["capacity"], res["policy"], res["budget"], cert)
            item.update(group=row["group"], variant=row["variant"], budget=res["budget"])
            reports.append(item)
        print(row["group"], row["variant"], "sensitivity PASS", flush=True)

    aout = ROOT / "results" / "equal_allocation_v1"
    for row in read(aout / "results.json")["rows"]:
        bank = rebuild(row, local=True)
        cert = read(aout / f"{row['group']}_certificate.json")
        p = cert["frontier"]["10"]["policy"]
        item = verify(bank, row["capacity"], p, 10, cert)
        item.update(group=row["group"], variant="equal_local_caps", budget=10)
        reports.append(item)

    report = {
        "status": "PASS",
        "cells": len(reports),
        "seconds": time.perf_counter() - start,
        "reports": reports,
        "source_sha256": sha(Path(__file__)),
        "results_sha256": sha(out / "results.json"),
        "allocation_sha256": sha(aout / "results.json"),
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "Verified",
        len(reports),
        "sensitivity cells in",
        round(report["seconds"], 2),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    main()
