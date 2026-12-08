"""NYC Zoning Resolution audit and cumulative parcel-eligibility screens (Table 9)."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from geopolicy.data import write_json
from geopolicy.regulatory_rules import standard_far
from geopolicy.resilient_frontier import RecourseBank, solve_capacity
from resilient_frontier_study import load_bank
from verify_resilience import IndependentFrame

OUT = ROOT / "results" / "regulatory_applicability_v1"
RAW = ROOT / "data" / "raw" / "regulatory_applicability_v1"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flags(p: dict) -> list[str]:
    """Identify institutional, designation, and physical parcel flags from PLUTO attributes."""
    reasons = []
    owner = p.get("ownertype", "")
    land = p.get("landuse", "")
    if owner in ("C", "M", "O"):
        reasons.append("public_ownership_code")
    if str(land).lstrip("0") in ("7", "8", "9"):
        reasons.append("public_service_land_use")
    if not land:
        reasons.append("missing_landuse")
    if p.get("histdist") or p.get("landmark"):
        reasons.append("historic_or_landmark")
    if any(p.get(f"spdist{i}") for i in (1, 2, 3)):
        reasons.append("special_district")
    if p.get("zonedist2") or p.get("splitzone") in (True, "Y", "y", "true"):
        reasons.append("split_zone")
    if float(p.get("easements") or 0) > 0:
        reasons.append("recorded_easement")
    return reasons


def main() -> None:
    protocol = read(ROOT / "configs" / "regulatory_applicability_v1.json")
    sources = []
    RAW.mkdir(parents=True, exist_ok=True)

    for section in protocol["source_sections"]:
        path = RAW / f"{section}.html"
        meta = path.with_suffix(".provenance.json")
        url = f"https://zr.planning.nyc.gov/article-ii/chapter-3/{section}"
        if path.exists():
            entry = read(meta)
            assert entry["sha256"] == sha(path)
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "geopolicy-research/0.1"})
            with urllib.request.urlopen(req, timeout=45) as response:
                payload = response.read()
            assert b"<html" in payload.lower() and section.encode() in payload
            path.write_bytes(payload)
            entry = {
                "url": url,
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "sha256": sha(path),
                "file": path.relative_to(ROOT).as_posix(),
                "bytes": len(payload),
            }
            write_json(meta, entry)
        sources.append(entry)

    audits = []
    rows = []
    baseline = read(ROOT / "results" / "resilient_frontier_v1" / "results.json")["rows"]

    for name in protocol["groups"]:
        bank, data, far = load_bank(name)
        parcels = []
        for area in data["inputs"]:
            props = {
                f["properties"]["bbl"]: f["properties"]
                for f in read(ROOT / area["case"]["path"])["features"]
            }
            for bbl in area["ids"]:
                feat = props[bbl]
                p = feat["pluto"]
                rule = standard_far(p.get("zonedist1"))
                parcels.append(
                    {
                        "bbl": bbl,
                        "zone": p.get("zonedist1"),
                        "landuse": p.get("landuse"),
                        "owner_type": p.get("ownertype", ""),
                        "ownership_status": "UNVERIFIED",
                        "zoning_lot_status": feat.get("zoning_lot_status", "UNVERIFIED"),
                        "recorded_residfar": p.get("residfar"),
                        "rule_subset": rule,
                        "flags": flags(p),
                        "tax_exempt_owner_review": p.get("ownertype") == "X",
                        "full_rule_compliance": "NOT_ESTABLISHED",
                    }
                )

        frame = IndependentFrame(name)
        base = next(
            r
            for r in baseline
            if r["group"] == name and r["exposure_definition"] == "absolute20" and r["budget"] == 10
        )
        audit = {
            "group": name,
            "parcels": len(parcels),
            "flags": dict(Counter(f for p in parcels for f in p["flags"])),
            "zoning_status": dict(Counter(p["zoning_lot_status"] for p in parcels)),
            "far_table_supported": sum(p["rule_subset"]["far_lower"] is not None for p in parcels),
            "far_wide_street_unresolved": sum(
                "portion within 100 feet of wide street" in p["rule_subset"]["unresolved"]
                for p in parcels
            ),
            "public_or_service_ids": [
                p["bbl"]
                for p in parcels
                if set(p["flags"]) & {"public_ownership_code", "public_service_land_use"}
            ],
            "input_files": {
                a["case"]["path"]: sha(ROOT / a["case"]["path"]) for a in data["inputs"]
            },
            "records": parcels,
        }
        audits.append(audit)

        for tier, reasons in protocol["screening_tiers"].items():
            blocked = sum(1 << i for i, p in enumerate(parcels) if set(p["flags"]) & set(reasons))
            masks = tuple(
                dict.fromkeys([blocked] + [blocked | (1 << i) for i in range(bank.first.n_parcels)])
            )
            filtered = RecourseBank(bank.scenarios, bank.sizes, bank.stock, 10, blocked_masks=masks)
            result = solve_capacity(filtered, 10, 20, time_limit=60)
            assert result["status"] == "OPTIMAL"
            checks = [
                frame.evaluate(tuple(result["policy"]), s, m, 20)
                for s in (-1, 0, 1, 2, 3, 4)
                for m in masks
            ]
            assert min(checks) == result["capacity_lower"] <= base["result"]["capacity_lower"]
            upper = min(frame.unrestricted(s, m, 20) for s in (-1, 0, 1, 2, 3, 4) for m in masks)
            assert upper == result["capacity_upper"]
            rows.append(
                {
                    "group": name,
                    "tier": tier,
                    "excluded_count": blocked.bit_count(),
                    "excluded_ids": [p["bbl"] for i, p in enumerate(parcels) if blocked & (1 << i)],
                    "baseline_capacity": base["result"]["capacity_lower"],
                    "result": result,
                    "independent_scenario_specific_upper": upper,
                    "independent_full_policy_lower": min(checks),
                    "verification": "MATCHING_INDEPENDENT_BOUNDS",
                    "prior_target": far["target"],
                }
            )
            print(
                name,
                tier,
                blocked.bit_count(),
                base["result"]["capacity_lower"],
                "->",
                result["capacity_lower"],
                flush=True,
            )

    write_json(
        OUT / "audit.json",
        {"protocol": protocol, "sources": sources, "parcel_audits": audits, "screened_cases": rows},
    )
    write_json(
        OUT / "verification.json",
        {
            "status": "PASS",
            "cases": len(rows),
            "all_matching_independent_bounds": True,
            "legal_capacity_certified": False,
            "evidence_sha256": sha(OUT / "audit.json"),
        },
    )


if __name__ == "__main__":
    main()
