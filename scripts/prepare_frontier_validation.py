"""Freeze outcome-blind out-of-sample NYC and Paris cases prior to benchmark runs."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geopolicy.data import SnapshotClient, normalize_bbl, write_json


def _collect_prior_keys() -> set[str]:
    used: set[str] = set()

    def visit(node) -> None:
        if isinstance(node, dict):
            if node.get("city") in ("new_york", "paris") and "key" in node:
                used.add(node["key"])
            for val in node.values():
                visit(val)
        elif isinstance(node, list):
            for val in node:
                visit(val)

    for path in (ROOT / "configs").glob("*.json"):
        if path.name in ("frontier_validation_v6.json", "implicit_pricing_v6.json"):
            continue
        visit(json.loads(path.read_text(encoding="utf-8")))

    old = json.loads(
        (ROOT / "results" / "multiarea_v1" / "selection.json").read_text(encoding="utf-8")
    )
    used.update(f"{b['borough']}_{b['block']}" for b in old["blocks"])
    return used


def main() -> None:
    used = _collect_prior_keys()
    old = json.loads(
        (ROOT / "results" / "multiarea_v1" / "selection.json").read_text(encoding="utf-8")
    )
    frame = json.loads((ROOT / "configs" / "multiarea_protocol.json").read_text(encoding="utf-8"))

    cases = []
    downloads = []
    for boro, code in frame["boroughs"].items():
        source = next(s for s in old["screen_sources"] if s["file"].startswith(f"screen_{boro}_"))
        path = ROOT / "data" / "raw" / "multiarea_v1" / source["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]

        rows = json.loads(path.read_text(encoding="utf-8"))
        excluded = frame["screening"]["excluded_previously_inspected_blocks"].get(boro, [])
        rows = [r for r in rows if int(r["block"]) not in excluded]
        rows.sort(key=lambda r: (float(r["mean_lotarea"]), float(r["mean_front"]), int(r["block"])))

        for stratum, name in enumerate(("relative_small", "relative_middle", "relative_large")):
            eligible = [
                r
                for rank, r in enumerate(rows)
                if 3 * rank // len(rows) == stratum and f"{boro}_{r['block']}" not in used
            ]
            row = min(
                eligible,
                key=lambda r: hashlib.sha256(
                    f"frontier_v6:{boro}:{r['block']}".encode()
                ).hexdigest(),
            )
            key = f"{boro}_{row['block']}"
            case = {
                "city": "new_york",
                "key": key,
                "epsg": 32618,
                "path": f"data/processed/frontier_validation_v6/{key}.geojson",
                "section": None,
                "stratum": name,
            }
            cases.append(case)
            downloads.append(
                {
                    "case": case,
                    "borough": boro,
                    "code": code,
                    "block": row["block"],
                    "frame_source": source,
                }
            )

    for commune in ("75103", "75114", "75118"):
        path = f"data/processed/multicity_v1/paris_{commune}.parcelles.geojson"
        features = json.loads((ROOT / path).read_text(encoding="utf-8"))["features"]
        counts = Counter(f["properties"]["section"] for f in features)
        sections = [s for s, n in counts.items() if n >= 12 and f"paris_{commune}_{s}" not in used]
        chosen = sorted(
            sections,
            key=lambda s: hashlib.sha256(f"frontier_v6:{commune}:{s}".encode()).hexdigest(),
        )[:3]
        for section in chosen:
            cases.append(
                {
                    "city": "paris",
                    "key": f"paris_{commune}_{section}",
                    "epsg": 2154,
                    "path": path,
                    "section": section,
                    "stratum": None,
                }
            )

    selection = {
        "cases": cases,
        "downloads": downloads,
        "prior_seen_keys": sorted(used),
        "selection": (
            "SHA256 outcome-blind ranking within frozen borough/relative-size strata; "
            "all NYC blocks new downloads and Paris sections untouched. "
            "No outcome- or quality-based replacement."
        ),
        "dates": (
            "Frozen earlier screening frame; new official NYC geometry/attributes "
            "with separate immutable provenance. Not an atomic city snapshot."
        ),
    }
    config = ROOT / "configs" / "frontier_validation_v6.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != selection:
        raise RuntimeError("Frozen frontier_validation_v6 selection differs")
    write_json(config, selection)

    client = SnapshotClient(ROOT / "data" / "raw" / "frontier_validation_v6")
    jobs = []
    for row in downloads:
        boro, block, code = row["borough"], row["block"], row["code"]
        jobs.extend(
            [
                (
                    "64uk-42ks",
                    {
                        "$where": f"borough='{boro}' AND block={int(block)}",
                        "$order": "bbl",
                        "$limit": "2000",
                    },
                    f"pluto_{boro}_{block}",
                ),
                (
                    "i38t-6if2",
                    {
                        "$where": f"boro='{code}' AND block={int(block)}",
                        "$order": "bbl",
                        "$limit": "2000",
                    },
                    f"tax_{boro}_{block}",
                ),
            ]
        )

    results = client.parallel(jobs)
    sources = []
    audits = []
    for idx, item in enumerate(downloads):
        (pluto, pm), (tax, tm) = results[2 * idx : 2 * idx + 2]
        sources.extend((pm, tm))
        pc = Counter(normalize_bbl(r["bbl"]) for r in pluto)
        tc = Counter(normalize_bbl(r["bbl"]) for r in tax)
        props = {normalize_bbl(r["bbl"]): r for r in pluto if pc[normalize_bbl(r["bbl"])] == 1}
        features = []
        for row in tax:
            bbl = normalize_bbl(row["bbl"])
            if tc[bbl] != 1:
                continue
            features.append(
                {
                    "type": "Feature",
                    "geometry": row["the_geom"],
                    "properties": {
                        "bbl": bbl,
                        "pluto": props.get(bbl),
                        "stratum": item["case"]["stratum"],
                        "role": "untouched_geographic_validation_v6",
                        "zoning_lot_status": "UNVERIFIED",
                        "capacity_eligible": False,
                    },
                }
            )
        write_json(ROOT / item["case"]["path"], {"type": "FeatureCollection", "features": features})
        audits.append(
            {
                "key": item["case"]["key"],
                "pluto_rows": len(pluto),
                "tax_rows": len(tax),
                "unique_geometry_ids": len(features),
                "duplicate_tax_ids": [i for i, n in tc.items() if n > 1],
                "tax_without_pluto": sorted(set(tc) - set(props)),
            }
        )
        print(item["case"]["key"], len(pluto), len(features), flush=True)

    write_json(
        ROOT / "data" / "manifests" / "frontier_validation_v6.json",
        {"selection": selection, "sources": sources, "download_audit": audits},
    )


if __name__ == "__main__":
    main()
