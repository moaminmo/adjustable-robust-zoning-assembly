"""Verify raw snapshot SHA-256 digests and report NYC cross-source linkage."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geopolicy.data import normalize_bbl, write_json


def main() -> None:
    verified = 0
    byte_count = 0
    for folder in ("multiarea_v1", "multicity_v1", "tehran_v2", "multicity_narmak_v2"):
        for path in (ROOT / "data" / "raw" / folder).glob("*.provenance.json"):
            entry = json.loads(path.read_text(encoding="utf-8"))
            payload = (path.parent / entry["file"]).read_bytes()
            if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"hash mismatch: {path}")
            verified += 1
            byte_count += len(payload)

    context = json.loads(
        (ROOT / "results" / "multiarea_v1" / "context_audit.json").read_text(encoding="utf-8")
    )
    primary = json.loads(
        (ROOT / "results" / "multiarea_v1" / "audit.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (ROOT / "data" / "manifests" / "multiarea_v1.json").read_text(encoding="utf-8")
    )
    raw = ROOT / "data" / "raw" / "multiarea_v1"

    summaries = []
    for borough in context["boroughs"]:
        code = borough["borough"]
        source = next(s for s in manifest["sources"] if s["file"].startswith(f"pluto_{code}_"))
        pluto = json.loads((raw / source["file"]).read_text(encoding="utf-8"))
        ps = {normalize_bbl(p["bbl"]) for p in pluto}
        mapdata = json.loads((raw / borough["sources"][1]["file"]).read_text(encoding="utf-8"))
        ms = {normalize_bbl(f["properties"]["BBL"]) for f in mapdata["features"]}
        summaries.append(
            {
                "borough": code,
                "pluto_ids": len(ps),
                "mappluto_ids": len(ms),
                "matched": len(ps & ms),
                "pluto_only": sorted(ps - ms),
                "mappluto_only": sorted(ms - ps),
            }
        )

    report = {
        "verified_raw_responses": verified,
        "verified_raw_bytes": byte_count,
        "nyc_mappluto_pluto_join": summaries,
        "nyc_totals": primary["totals"],
    }
    write_json(ROOT / "results" / "data_integrity.json", report)
    print(
        json.dumps(
            {
                "responses_verified": verified,
                "bytes": byte_count,
                "mappluto_matched_pluto": sum(s["matched"] for s in summaries),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
