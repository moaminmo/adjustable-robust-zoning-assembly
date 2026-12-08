import pytest
from geopolicy.regulatory_rules import standard_far, low_density_lot_coverage


@pytest.mark.parametrize(
    "district,lo,hi",
    [
        ("R6", "2.20", "3.00"),
        ("R7-1", "3.44", "4.00"),
        ("R7-2", "3.44", "4.00"),
        ("R8", "6.02", "7.20"),
    ],
)
def test_unresolved_street_condition_is_interval_not_guessed(district, lo, hi):
    unknown = standard_far(district)
    assert (unknown["far_lower"], unknown["far_upper"]) == (lo, hi)
    assert unknown["unresolved"] and not unknown["legal_capacity_certified"]
    for flag, expected in ((False, lo), (True, hi)):
        known = standard_far(district, wide_street_portion=flag)
        assert known["far_lower"] == known["far_upper"] == expected


def test_four_thousand_square_foot_footnote_applies_per_dwelling_not_whole_site():
    small = standard_far("R3-1", lot_area_sqft="3999.99")
    large = standard_far("R3-1", lot_area_sqft="4000")
    assert small["single_dwelling_far_ceiling"] is None
    assert large["single_dwelling_far_ceiling"] == "0.60"
    assert large["far_lower"] == large["far_upper"] == "0.75"
    assert standard_far("R3-1")["unresolved"]


def test_commercial_district_not_silently_mapped_to_residential_equivalent():
    r = standard_far("C4-4A")
    assert r["far_lower"] is None and r["unresolved"]


def test_yard_exception_and_unknown_building_form_remain_unresolved():
    assert (
        low_density_lot_coverage("R3X", lot_type="corner", dwelling_form="one_or_two_family")[
            "coverage_upper"
        ]
        is None
    )
    assert low_density_lot_coverage("R4-1")["coverage_upper"] is None


def test_coverage_corner_and_multiple_dwelling_large_site_branches():
    a = low_density_lot_coverage("R4-1", lot_type="interior", dwelling_form="one_or_two_family")
    b = low_density_lot_coverage("R4-1", lot_type="corner", dwelling_form="one_or_two_family")
    assert a["coverage_upper"] == "0.60" and b["coverage_upper"] == "0.80"
    assert (
        low_density_lot_coverage("R4-1", lot_type="corner", dwelling_form="multiple_dwelling")[
            "coverage_upper"
        ]
        is None
    )
    c = low_density_lot_coverage(
        "R4-1",
        lot_type="corner",
        dwelling_form="multiple_dwelling",
        large_site_height_modification=True,
    )
    assert c["coverage_upper"] == "0.50" and "portion" in c["interpretation"]


def test_wide_street_predicate_and_zoning_area_input_validation():
    with pytest.raises(ValueError):
        standard_far("R6", wide_street_portion="unknown")
    with pytest.raises(ValueError):
        standard_far("R3-1", lot_area_sqft=-1)
