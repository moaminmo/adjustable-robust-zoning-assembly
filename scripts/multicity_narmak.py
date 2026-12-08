"""Five-city 1 km x 1 km urban building morphology diagnostic (Table 1)."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geopolicy.data import write_json

OUT = ROOT / "results" / "multicity_narmak_v2"
RAW = ROOT / "data" / "raw" / "multicity_narmak_v2"
PROCESSED = ROOT / "data" / "processed" / "multicity_narmak_v2"
RELEASE = "2026-10-21.0"


def prepare_protocol() -> dict:
    """Load or construct the registered five-city 13-window morphology protocol."""
    path = ROOT / "configs" / "multicity_narmak_v2.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    original = json.loads(
        (ROOT / "configs" / "multicity_protocol.json").read_text(encoding="utf-8")
    )
    sites = []
    for city, info in original["cities"].items():
        centres = [[51.490, 35.735]] if city == "tehran" else info["centres_lon_lat"]
        for i, centre in enumerate(centres):
            sites.append(
                {
                    "city": city,
                    "site": "narmak" if city == "tehran" else str(i + 1),
                    "centre": centre,
                    "epsg": info["epsg"],
                    "main_figure": i == 0,
                }
            )
    protocol = {
        "version": "multicity_narmak_v2",
        "release": RELEASE,
        "window_side_m": 1000,
        "source": "Overture Maps buildings, ODbL",
        "repetitions": 3,
        "sites": sites,
    }
    write_json(path, protocol)
    return protocol


def process(site: dict, download_only: bool = False) -> dict:
    """Validate Overture Parquet snapshot and compute footprint morphology diagnostics."""
    import pyarrow.parquet as pq
    from pyproj import Transformer
    from shapely import from_wkb, transform
    from shapely.geometry import box, mapping

    key = f"{site['city']}_{site['site']}"
    forward = Transformer.from_crs(4326, site["epsg"], always_xy=True).transform
    inverse = Transformer.from_crs(site["epsg"], 4326, always_xy=True).transform
    cx, cy = forward(*site["centre"])
    square = box(cx - 500, cy - 500, cx + 500, cy + 500)
    bounds = transform(square, inverse, interleaved=False).bounds

    if site["city"] == "tehran":
        path = ROOT / "data" / "raw" / "tehran_v2" / "narmak.parquet"
        meta = path.with_suffix(".provenance.json")
    else:
        path = RAW / f"{key}.parquet"
        meta = RAW / f"{key}.provenance.json"

    if not (path.exists() and meta.exists()):
        RAW.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-m",
            "overturemaps",
            "download",
            "--bbox=" + ",".join(map(str, bounds)),
            "-f",
            "geoparquet",
            "--type",
            "building",
            "--release",
            RELEASE,
            "--connect_timeout",
            "10",
            "--request_timeout",
            "30",
            "-o",
            str(path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=300)
        if result.returncode:
            raise RuntimeError(f"{key}: {result.stderr[-1500:]}")
        pq.read_schema(path)
        write_json(
            meta,
            {
                "file": path.name,
                "release": RELEASE,
                "command": command,
                "bbox_wgs84": bounds,
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "client_version": version("overturemaps"),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
                "license": "ODbL",
            },
        )

    provenance = json.loads(meta.read_text(encoding="utf-8"))
    if (
        provenance["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        or provenance["release"] != RELEASE
    ):
        raise RuntimeError("source hash/release mismatch")
    if download_only:
        return {"city": site["city"], "site": site["site"], "raw_path": str(path)}

    rows = pq.read_table(path).to_pylist()
    features = []
    geoms = []
    sources = Counter()
    rejected = []
    seen = set()
    duplicate_ids = []

    for item in rows:
        if item["id"] in seen:
            duplicate_ids.append(item["id"])
            continue
        seen.add(item["id"])
        geom = from_wkb(item["geometry"])
        if geom.is_empty or not geom.is_valid or geom.geom_type not in ("Polygon", "MultiPolygon"):
            rejected.append(
                {"id": item["id"], "reason": "invalid/empty/nonpolygon source geometry"}
            )
            continue
        projected = transform(geom, forward, interleaved=False)
        if not square.covers(projected.centroid):
            continue
        if not projected.is_valid or projected.area <= 0:
            rejected.append({"id": item["id"], "reason": "invalid projection"})
            continue
        geoms.append(projected)
        feature_sources = item.get("sources") or []
        sources.update({s.get("dataset", "unknown") for s in feature_sources} or {"unknown"})
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(geom),
                "properties": {
                    "id": item["id"],
                    "sources": feature_sources,
                    "area_sqm": projected.area,
                    "city": site["city"],
                    "site": site["site"],
                    "source_release": RELEASE,
                },
            }
        )

    timings = []
    metrics = []
    for _ in range(3):
        start = perf_counter()
        metrics = []
        for geom in geoms:
            offsets = [geom, geom.buffer(-1), geom.buffer(-2)]
            areas = [g.area for g in offsets]
            if any(not g.is_valid for g in offsets) or not (
                areas[0] + 1e-7 >= areas[1] >= areas[2] - 1e-7
            ):
                raise RuntimeError(f"numerical geometry check failed in {key}")
            rect = geom.minimum_rotated_rectangle
            metrics.append((areas[0], geom.area / rect.area, areas[2] == 0))
        timings.append(perf_counter() - start)

    write_json(PROCESSED / f"{key}.geojson", {"type": "FeatureCollection", "features": features})
    report = {
        **site,
        "accepted": len(features),
        "raw_bbox_rows": len(rows),
        "rejected": rejected,
        "duplicate_ids": duplicate_ids,
        "source_feature_memberships": dict(sources),
        "median_area_sqm": statistics.median(m[0] for m in metrics) if metrics else None,
        "median_rectangularity": statistics.median(m[1] for m in metrics) if metrics else None,
        "empty_after_2m_numerical_offset": sum(m[2] for m in metrics),
        "kernel_seconds": timings,
        "median_kernel_seconds": statistics.median(timings),
        "raw_path": str(path.relative_to(ROOT)),
        "provenance": provenance,
    }
    write_json(OUT / "sites" / f"{key}.json", report)
    print("Ready", key, len(features), "footprints", flush=True)
    return report


def main() -> None:
    protocol = prepare_protocol()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda site: process(site, download_only=True), protocol["sites"]))
    reports = [process(site) for site in protocol["sites"]]
    summary = {
        city: {
            "sites": sum(r["city"] == city for r in reports),
            "accepted": sum(r["accepted"] for r in reports if r["city"] == city),
        }
        for city in dict.fromkeys(r["city"] for r in reports)
    }
    write_json(
        OUT / "audit.json",
        {
            "protocol": protocol,
            "city_summary": summary,
            "sites": reports,
            "total_accepted": sum(r["accepted"] for r in reports),
        },
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
