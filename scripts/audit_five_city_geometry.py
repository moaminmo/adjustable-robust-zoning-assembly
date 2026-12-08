"""Cross-city geometry-kernel consistency audit across 30 footprints per city."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geopolicy.corner_geometry import CornerRectangleOracle
from geopolicy.data import write_json
from geopolicy.geometry import PlacementRules, RectangleOracle
from geopolicy.optimization import Candidate
from pyproj import Transformer
from shapely import transform
from shapely.geometry import shape


def main() -> None:
    atlas = json.loads((ROOT / "configs" / "multicity_narmak_v2.json").read_text(encoding="utf-8"))
    registration = json.loads(
        (ROOT / "configs" / "five_city_kernel_audit_v1.json").read_text(encoding="utf-8")
    )
    rules = registration["templates"]
    results = []

    for site in atlas["sites"]:
        if not site["main_figure"]:
            continue
        path = ROOT / f"data/processed/multicity_narmak_v2/{site['city']}_{site['site']}.geojson"
        features = json.loads(path.read_text(encoding="utf-8"))["features"]
        valid = [
            f
            for f in features
            if shape(f["geometry"]).is_valid and not shape(f["geometry"]).is_empty
        ]
        selected = sorted(
            valid,
            key=lambda f: hashlib.sha256(
                json.dumps(f["geometry"], sort_keys=True).encode()
            ).hexdigest(),
        )[:30]
        project = Transformer.from_crs(4326, site["epsg"], always_xy=True).transform
        geoms = [transform(shape(f["geometry"]), project, interleaved=False) for f in selected]
        old = RectangleOracle(geoms, (2, 1), PlacementRules(**rules))
        new = CornerRectangleOracle(geoms, (2, 1), PlacementRules(**rules))

        scores = []
        for i in range(len(geoms)):
            for r in range(2):
                cand = Candidate(f"{i}:{r}", 1 << i, 0, r, 100_000, 0)
                score = old.evaluate(cand)
                assert (
                    new.evaluate(cand) == score and new.witnesses[cand.id] == old.witnesses[cand.id]
                )
                scores.append(score)

        results.append(
            {
                "city": site["city"],
                "site": site["site"],
                "geometries": len(geoms),
                "exact_scores_checked": len(scores),
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "selected_geometry_sha256": [
                    hashlib.sha256(json.dumps(f["geometry"], sort_keys=True).encode()).hexdigest()
                    for f in selected
                ],
                "result": "PASS",
                "scope": registration["scope"],
            }
        )
        print(site["city"], len(scores), "MATCH", flush=True)

    write_json(
        ROOT / "results" / "five_city_kernel_audit_v1.json",
        {
            "protocol": registration,
            "cases": results,
            "exact_scores_checked": sum(r["exact_scores_checked"] for r in results),
            "result": "PASS",
        },
    )


if __name__ == "__main__":
    main()
