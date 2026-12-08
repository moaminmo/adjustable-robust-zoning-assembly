"""Parser for numeric standard-residential clauses of NYC Zoning Resolution."""

from decimal import Decimal


_LOW_DENSITY_FAR = {
    **dict.fromkeys(("R1-2A", "R1-1", "R1-2", "R2A", "R2", "R3A", "R3X", "R3-1", "R3-2"), "0.75"),
    "R2X": "1.00",
    **dict.fromkeys(("R4A", "R4B", "R4", "R4-1"), "1.00"),
    **dict.fromkeys(("R5A", "R5B", "R5"), "1.50"),
    "R5D": "2.00",
}

_HIGH_DENSITY_FAR = {
    **dict.fromkeys(("R6A", "R6-1", "R7B"), "3.00"),
    "R6B": "2.00",
    "R6D": "2.50",
    "R6-2": "2.50",
    "R7A": "4.00",
    "R7D": "4.66",
    "R7X": "5.00",
    "R7-3": "5.00",
    "R8A": "6.02",
    "R8X": "6.02",
    "R8B": "4.00",
    "R9A": "7.52",
    "R9": "7.52",
    "R9D": "9.00",
    "R9X": "9.00",
    "R9-1": "9.00",
    "R10A": "10.00",
    "R10X": "10.00",
    "R10": "10.00",
    "R11": "12.00",
    "R12": "15.00",
}

_CONDITIONAL_FAR = {
    "R6": ("2.20", "3.00"),
    "R7-1": ("3.44", "4.00"),
    "R7-2": ("3.44", "4.00"),
    "R8": ("6.02", "7.20"),
}


def standard_far(district: str, *, wide_street_portion=None, lot_area_sqft=None) -> dict:
    """Evaluate standard-residential FAR intervals under ZR §§23-21 and 23-22.

    ``wide_street_portion`` indicates whether the evaluated portion lies wholly
    within 100 ft of a wide street (``None`` keeps both endpoints open).
    """
    if wide_street_portion is not None and type(wide_street_portion) is not bool:
        raise ValueError("wide-street predicate must be boolean or unknown")

    d = str(district).strip().upper()
    out = {
        "district": d,
        "scope": "numeric standard-residential branch only",
        "legal_capacity_certified": False,
        "unresolved": [],
        "single_dwelling_far_ceiling": None,
    }
    if d in _LOW_DENSITY_FAR:
        out.update(
            section="23-21",
            far_lower=_LOW_DENSITY_FAR[d],
            far_upper=_LOW_DENSITY_FAR[d],
        )
        if _LOW_DENSITY_FAR[d] == "0.75":
            if lot_area_sqft is None:
                out["unresolved"].append("23-21 single-dwelling 4000-sqft condition")
            else:
                area = Decimal(str(lot_area_sqft))
                if not area.is_finite() or area <= 0:
                    raise ValueError("positive finite zoning-lot area required")
                if area >= 4000:
                    out["single_dwelling_far_ceiling"] = "0.60"
    elif d in _HIGH_DENSITY_FAR:
        out.update(
            section="23-22",
            far_lower=_HIGH_DENSITY_FAR[d],
            far_upper=_HIGH_DENSITY_FAR[d],
        )
    elif d in _CONDITIONAL_FAR:
        lo, hi = _CONDITIONAL_FAR[d]
        out.update(
            section="23-22",
            far_lower=lo if wide_street_portion is not True else hi,
            far_upper=hi if wide_street_portion is not False else lo,
        )
        if wide_street_portion is None:
            out["unresolved"].append("portion within 100 feet of wide street")
    else:
        out.update(section=None, far_lower=None, far_upper=None)
        out["unresolved"].append("district outside implemented residential subset")

    out["source_url"] = (
        None
        if out["section"] is None
        else f"https://zr.planning.nyc.gov/article-ii/chapter-3/{out['section']}"
    )
    return out


def low_density_lot_coverage(
    district: str,
    *,
    lot_type=None,
    dwelling_form=None,
    large_site_height_modification=None,
) -> dict:
    """Evaluate residential lot coverage bounds under NYC ZR §23-361."""
    d = str(district).strip().upper()
    result = {
        "section": "23-361",
        "source_url": "https://zr.planning.nyc.gov/article-ii/chapter-3/23-361",
        "coverage_lower": None,
        "coverage_upper": None,
        "unresolved": [],
        "legal_capacity_certified": False,
    }
    if d in ("R2X", "R3A", "R3X") and dwelling_form == "one_or_two_family":
        result["unresolved"] = ["coverage determined by required yards"]
        return result

    family = next(
        (
            r
            for r in ("R1", "R2", "R3", "R4", "R5")
            if d.startswith(r) and not d.startswith(("R10", "R11", "R12"))
        ),
        None,
    )
    if family is None or standard_far(d)["section"] != "23-21":
        result["unresolved"] = ["district outside implemented low-density subset"]
        return result
    if dwelling_form not in ("one_or_two_family", "multiple_dwelling"):
        result["unresolved"] = ["residential building form not established"]
        return result
    if lot_type not in ("corner", "interior", "through", None):
        raise ValueError("unknown lot-type vocabulary")

    if dwelling_form == "multiple_dwelling":
        if large_site_height_modification is None:
            result["unresolved"] = ["large-site height-modification applicability"]
            return result
        if type(large_site_height_modification) is not bool:
            raise ValueError("large-site flag must be boolean")
        if large_site_height_modification:
            result.update(
                coverage_lower="0.50",
                coverage_upper="0.50",
                interpretation="whole-site ceiling; portion-level constraints must also be applied",
            )
            return result
        lo, hi = "0.80", "1.00"
    else:
        base = {"R1": "0.40", "R2": "0.40", "R3": "0.50", "R4": "0.60", "R5": "0.60"}[family]
        lo, hi = base, "0.80"

    result.update(
        coverage_lower=hi if lot_type == "corner" else lo,
        coverage_upper=lo if lot_type in ("interior", "through") else hi,
    )
    if lot_type is None:
        result["unresolved"].append("zoning-lot type not established")
    return result
