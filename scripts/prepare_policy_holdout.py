"""Freeze out-of-sample policy holdout cohorts and archive NYC PLUTO/tax snapshots."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geopolicy.data import SnapshotClient, normalize_bbl, write_json

CONFIG = ROOT / "configs" / "policy_holdout_v1.json"


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _collect_prior_keys() -> set[str]:
    used: set[str] = set()

    def visit(node) -> None:
        if isinstance(node, dict):
            if node.get("city") == "new_york" and "key" in node:
                used.add(node["key"])
            for val in node.values():
                visit(val)
        elif isinstance(node, list):
            for val in node:
                visit(val)

    for path in (ROOT / "configs").glob("*.json"):
        visit(_read_json(path))
    for path in (ROOT / "data" / "processed").rglob("*.geojson"):
        if re.fullmatch(r"(MN|BX|BK|QN|SI)_\d+", path.stem):
            used.add(path.stem)
    for path in (ROOT / "data" / "raw").rglob("pluto_*.json"):
        match = re.match(r"pluto_(MN|BX|BK|QN|SI)_(\d+)(?:_|\.)", path.name)
        if match:
            used.add(f"{match[1]}_{int(match[2])}")

    old = _read_json(ROOT / "results" / "multiarea_v1" / "selection.json")
    used.update(f"{b['borough']}_{b['block']}" for b in old["blocks"])
    return used


def main() -> None:
    if CONFIG.exists():
        selection = _read_json(CONFIG)
    else:
        used = _collect_prior_keys()
        old = _read_json(ROOT / "results" / "multiarea_v1" / "selection.json")
        frame = _read_json(ROOT / "configs" / "multiarea_protocol.json")
        cases = []
        downloads = []

        for boro, code in frame["boroughs"].items():
            source = next(
                s for s in old["screen_sources"] if s["file"].startswith(f"screen_{boro}_")
            )
            path = ROOT / "data" / "raw" / "multiarea_v1" / source["file"]
            assert _sha256(path) == source["sha256"]

            excluded = frame["screening"]["excluded_previously_inspected_blocks"].get(boro, [])
            rows = [r for r in _read_json(path) if int(r["block"]) not in excluded]
            rows.sort(
                key=lambda r: (float(r["mean_lotarea"]), float(r["mean_front"]), int(r["block"]))
            )

            for stratum, label in enumerate(
                ("relative_small", "relative_middle", "relative_large")
            ):
                eligible = [
                    r
                    for rank, r in enumerate(rows)
                    if 3 * rank // len(rows) == stratum and f"{boro}_{int(r['block'])}" not in used
                ]
                if not eligible:
                    raise ValueError(
                        "No eligible unseen block; do not substitute based on outcomes"
                    )

                def keyhash(row):
                    token = f"policy_holdout_v1:2026-10-26:{boro}:{int(row['block'])}"
                    return hashlib.sha256(token.encode()).hexdigest()

                chosen = min(eligible, key=keyhash)
                key = f"{boro}_{int(chosen['block'])}"
                case = {
                    "city": "new_york",
                    "key": key,
                    "epsg": 32618,
                    "path": f"data/processed/policy_holdout_v1/{key}.geojson",
                    "section": None,
                    "stratum": label,
                }
                cases.append(case)
                downloads.append(
                    {
                        "case": case,
                        "borough": boro,
                        "code": code,
                        "block": int(chosen["block"]),
                        "selection_hash": keyhash(chosen),
                        "frame_source": source,
                    }
                )

        selection = {
            "version": "policy_holdout_v1",
            "registered_utc": datetime.now(timezone.utc).isoformat(),
            "selection": (
                "Outcome-blind SHA256 ranking within the retained borough/relative-size screening frame; "
                "all selected blocks excluded from all discovered prior case/download keys"
            ),
            "cases": cases,
            "downloads": downloads,
            "prior_seen_keys": sorted(used),
            "analysis": {
                "max_parcels_per_area": 10,
                "max_assembly": 4,
                "coordination": 10,
                "budgets": list(range(11)),
                "exposure_definitions": ["absolute20", "ten_percent_floor"],
                "scenario_set": "same joint uncertainty as resilient_frontier_v1",
                "modes": ["conditional_baseline", "public_service_screen"],
                "fixed_target": "ceil(1.25 * nominal zero-reform baseline on the same unscreened cohort), minimum one-unit uplift",
                "numeric_rules": "Existing conditional geometry/attribute model; new regulatory subset audit is separate and cannot establish legal feasibility",
                "failures": "Keep unavailable data, exclusions, empty cohorts and unresolved optimization; no outcome-based replacement",
            },
            "design_scope": (
                "Three new five-borough policy cohorts; purposive stratified sampling, not random population inference. "
                "Source screening frame previously available, block outcomes newly held out."
            ),
        }
        write_json(CONFIG, selection)

    client = SnapshotClient(ROOT / "data" / "raw" / "policy_holdout_v1")
    jobs = []
    for item in selection["downloads"]:
        boro, code, block = item["borough"], item["code"], item["block"]
        jobs.extend(
            [
                (
                    "64uk-42ks",
                    {
                        "$where": f"borough='{boro}' AND block={block}",
                        "$order": "bbl",
                        "$limit": "2000",
                    },
                    f"pluto_{boro}_{block}",
                ),
                (
                    "i38t-6if2",
                    {
                        "$where": f"boro='{code}' AND block={block}",
                        "$order": "bbl",
                        "$limit": "2000",
                    },
                    f"tax_{boro}_{block}",
                ),
            ]
        )

    downloaded = client.parallel(jobs)
    sources = []
    audits = []
    for idx, item in enumerate(selection["downloads"]):
        (pluto, pm), (tax, tm) = downloaded[2 * idx : 2 * idx + 2]
        sources.extend((pm, tm))
        pc = Counter(normalize_bbl(r["bbl"]) for r in pluto)
        tc = Counter(normalize_bbl(r["bbl"]) for r in tax)
        props = {normalize_bbl(r["bbl"]): r for r in pluto if pc[normalize_bbl(r["bbl"])] == 1}
        features = [
            {
                "type": "Feature",
                "geometry": row["the_geom"],
                "properties": {
                    "bbl": normalize_bbl(row["bbl"]),
                    "pluto": props.get(normalize_bbl(row["bbl"])),
                    "stratum": item["case"]["stratum"],
                    "role": "policy_holdout_v1",
                    "zoning_lot_status": "UNVERIFIED",
                    "capacity_eligible": False,
                },
            }
            for row in tax
            if tc[normalize_bbl(row["bbl"])] == 1
        ]
        write_json(ROOT / item["case"]["path"], {"type": "FeatureCollection", "features": features})
        audits.append(
            {
                "key": item["case"]["key"],
                "pluto_rows": len(pluto),
                "tax_rows": len(tax),
                "geometry_ids": len(features),
                "duplicate_pluto": [b for b, n in pc.items() if n > 1],
                "duplicate_tax": [b for b, n in tc.items() if n > 1],
                "tax_without_pluto": sorted(set(tc) - set(props)),
                "versions": sorted({r.get("version", "UNKNOWN") for r in pluto}),
            }
        )
        print(item["case"]["key"], len(pluto), len(features), flush=True)

    write_json(
        ROOT / "data" / "manifests" / "policy_holdout_v1.json",
        {
            "selection_sha256": _sha256(CONFIG),
            "sources": sources,
            "audits": audits,
            "snapshot_scope": "Immutable response snapshots; separate requests are not an atomic citywide snapshot",
        },
    )


if __name__ == "__main__":
    main()
