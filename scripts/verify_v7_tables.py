"""Verify every numerical cell across manuscript Tables 1–10 and Appendix Tables A.1–B.1."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(rel_path: str):
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def verify_table_1() -> None:
    audit = read_json("results/multicity_narmak_v2/audit.json")
    assert audit["total_accepted"] == 18_458
    expected = {
        ("tehran", "narmak"): (32639, 533, 330.40, 0.9368, 20),
        ("paris", "1"): (2154, 1886, 206.27, 0.8167, 103),
        ("paris", "2"): (2154, 1673, 173.50, 0.8322, 217),
        ("paris", "3"): (2154, 1570, 168.48, 0.8266, 306),
        ("london", "1"): (27700, 2015, 66.54, 0.9538, 85),
        ("london", "2"): (27700, 1406, 73.98, 0.9151, 64),
        ("london", "3"): (27700, 829, 88.06, 0.9834, 35),
        ("beijing", "1"): (32650, 1996, 53.77, 0.9987, 457),
        ("beijing", "2"): (32650, 300, 368.33, 0.9926, 27),
        ("beijing", "3"): (32650, 503, 258.23, 0.9991, 49),
        ("new_york", "1"): (32618, 1919, 140.18, 0.9839, 22),
        ("new_york", "2"): (32618, 2075, 119.50, 0.9979, 22),
        ("new_york", "3"): (32618, 1753, 86.39, 0.9991, 199),
    }
    for s in audit["sites"]:
        epsg, cnt, med_a, med_r, empty2 = expected[(s["city"], str(s["site"]))]
        assert s["epsg"] == epsg
        assert s["accepted"] == cnt
        assert round(s["median_area_sqm"], 2) == med_a
        assert round(s["median_rectangularity"], 4) == med_r
        assert s["empty_after_2m_numerical_offset"] == empty2


def verify_table_2_and_a1() -> None:
    expected_orig = {
        "development": (
            49,
            220,
            44,
            55,
            817,
            [(9, 21, 1), (10, 161, 0), (10, 14, 0), (10, 17, 0), (10, 7, 0)],
        ),
        "relative_small": (
            48,
            310,
            128,
            160,
            937,
            [(10, 125, 0), (10, 116, 0), (10, 14, 0), (8, 40, 2), (10, 15, 0)],
        ),
        "relative_middle": (
            49,
            223,
            85,
            107,
            854,
            [(9, 134, 1), (10, 13, 0), (10, 36, 0), (10, 24, 0), (10, 16, 0)],
        ),
        "relative_large": (
            49,
            413,
            236,
            295,
            948,
            [(9, 213, 1), (10, 8, 0), (10, 19, 0), (10, 166, 0), (10, 7, 0)],
        ),
    }
    total_parcels = 0
    for g, (n, stock, base, target, designs, blocks) in expected_orig.items():
        cat = read_json(f"results/robust_capacity_v2/{g}/catalogue.json")
        far = read_json(f"results/robust_capacity_v2/{g}/attribute_far_sensitivity.json")
        assert cat["n_parcels"] == n
        assert sum(sum(a["observed_units"]) for a in cat["inputs"]) == stock
        assert far["baseline"]["objective"] == base
        assert far["target"] == target
        assert len(cat["geometry_columns"]) == designs
        for idx, (ret, units, excl) in enumerate(blocks):
            area = cat["inputs"][idx]
            assert len(area["ids"]) == ret
            assert sum(area["observed_units"]) == units
            assert len(area["excluded_missing_stock"]) == excl
        total_parcels += n

    expected_holdout = {
        "relative_small": (50, 308, 171, 214, 732),
        "relative_middle": (49, 174, 76, 95, 770),
        "relative_large": (47, 493, 88, 110, 760),
    }
    for g, (n, stock, base, target, designs) in expected_holdout.items():
        cat = read_json(f"results/policy_holdout_v1/{g}/catalogue.json")
        attr = read_json(f"results/policy_holdout_v1/{g}/attributes.json")
        assert cat["n_parcels"] == n
        assert sum(attr["stock"]) == stock
        assert attr["nominal_baseline"]["objective"] == base
        assert attr["target"] == target
        assert len(cat["geometry_columns"]) == designs
        total_parcels += n
    assert total_parcels == 341


def verify_table_5() -> None:
    audit = read_json("results/implicit_pricing_v6/validation/audit.json")
    assert len(audit["instances"]) == 4
    expected_cold = {
        ("new_york", 4): (222, 37746, 37746, 37746, 37746),
        ("paris", 4): (135, 32400, 32400, 32400, 32400),
        ("new_york", 6): (344, 43668, 49032, 1188864, 76730),
        ("paris", 6): (211, 42426, 46332, 729216, 82450),
    }
    for inst in audit["instances"]:
        key = (inst["city"], inst["scenario"]["k"])
        n, full_obj, imp_obj, full_ub, imp_ub = expected_cold[key]
        assert inst["n_parcels"] == n
        assert inst["runs"]["full"][0]["objective"] == full_obj
        assert inst["runs"]["implicit"][0]["objective"] == imp_obj
        assert min(r["upper_bound"] for r in inst["runs"]["full"]) == full_ub
        assert min(r["upper_bound"] for r in inst["runs"]["implicit"]) == imp_ub

    ny_closed = read_json("results/final_certification/closed/new_york.json")
    pa_closed = read_json("results/final_certification/closed/paris.json")
    cert_ver = read_json("results/final_certification/closed/verification.json")
    assert ny_closed["status"] == "OPTIMAL" and ny_closed["objective"] == 49464
    assert pa_closed["status"] == "OPTIMAL" and pa_closed["objective"] == 47340
    assert sum(r["new_scores_recomputed"] for r in cert_ver["rows"]) == 102_698
    assert sum(r["flat_universe_options_checked"] for r in cert_ver["rows"]) == 161_748


def verify_tables_6_and_7() -> None:
    avail = read_json("results/availability_v1/results.json")["rows"]
    joint = read_json("results/joint_resilience_v1/verification.json")["rows"]
    ablation = read_json("results/availability_cut_ablation_v1/results.json")["rows"]

    expected_t6 = {
        ("development", 20): (1, "OPTIMAL", 1, 3),
        ("development", None): (1, "OPTIMAL", 1, 4),
        ("relative_small", 20): (6, "INFEASIBLE", None, 1),
        ("relative_small", None): (4, "OPTIMAL", 5, 1),
        ("relative_middle", 20): (5, "INFEASIBLE", None, 1),
        ("relative_middle", None): (2, "OPTIMAL", 2, 1),
        ("relative_large", 20): (2, "OPTIMAL", 2, 1),
        ("relative_large", None): (1, "OPTIMAL", 2, 1),
    }
    for row in avail:
        key = (row["group"], row["exposure_cap"])
        av_cost, j_stat, j_cost, min_blk = expected_t6[key]
        assert row["availability_robust"]["cost_upper"] == av_cost
        assert bin(row["nominal_minimum_blocking_set"]["blocked"]).count("1") == min_blk
        j_row = next(
            r
            for r in joint
            if r["group"] == row["group"] and r["exposure_cap"] == row["exposure_cap"]
        )
        assert j_row["status"] == j_stat
        assert j_row["minimum_cost"] == j_cost

    expected_t7 = {
        ("development", 20): (51, 356, "OPTIMAL"),
        ("development", None): (14, 801, "UNRESOLVED"),
        ("relative_small", 20): (3, 4, "OPTIMAL"),
        ("relative_small", None): (2, 4, "OPTIMAL"),
        ("relative_middle", 20): (6, 10, "OPTIMAL"),
        ("relative_middle", None): (3, 9, "OPTIMAL"),
        ("relative_large", 20): (3, 21, "OPTIMAL"),
        ("relative_large", None): (2, 15, "OPTIMAL"),
    }
    for row in ablation:
        s_eval, h_eval, h_stat = expected_t7[(row["group"], row["exposure_cap"])]
        assert len(row["runs"]["slack"]["iterations"]) == s_eval
        assert row["runs"]["slack"]["status"] == "OPTIMAL"
        assert len(row["runs"]["hitting"]["iterations"]) == h_eval
        assert row["runs"]["hitting"]["status"] == h_stat


def verify_tables_8_9_10() -> None:
    rf = read_json("results/resilient_frontier_v1/results.json")["rows"]
    expected_t8 = {
        "development": [
            (0, 32, [0, 0, 0, 0, 0]),
            (1, 57, [0, 0, 0, 0, 1]),
            (2, 69, [0, 0, 0, 1, 1]),
            (3, 76, [0, 0, 1, 1, 1]),
            (4, 82, [0, 0, 1, 3, 1]),
        ],
        "relative_small": [
            (0, 69, [0, 0, 0, 0, 0]),
            (1, 95, [0, 0, 0, 0, 1]),
            (2, 112, [0, 1, 0, 0, 1]),
            (3, 121, [0, 1, 1, 0, 1]),
            (4, 131, [0, 1, 3, 0, 1]),
            (5, 139, [3, 1, 1, 0, 1]),
            (6, 149, [3, 1, 3, 0, 1]),
        ],
        "relative_middle": [
            (0, 41, [0, 0, 0, 0, 0]),
            (1, 65, [0, 1, 0, 0, 0]),
            (2, 79, [0, 1, 0, 0, 1]),
            (3, 89, [0, 1, 1, 0, 1]),
            (4, 94, [1, 1, 1, 0, 1]),
            (5, 101, [1, 1, 3, 0, 1]),
        ],
        "relative_large": [
            (0, 157, [0, 0, 0, 0, 0]),
            (1, 245, [0, 0, 0, 0, 1]),
            (2, 315, [0, 1, 0, 0, 1]),
            (3, 335, [1, 1, 0, 0, 1]),
            (4, 348, [1, 1, 0, 1, 1]),
            (5, 354, [3, 1, 0, 1, 1]),
            (6, 360, [3, 1, 1, 1, 1]),
        ],
    }
    for g, steps in expected_t8.items():
        sub = [r for r in rf if r["group"] == g and r["exposure_definition"] == "absolute20"]
        for b, cap, pol in steps:
            row = next(r for r in sub if r["budget"] == b)
            assert row["result"]["capacity_lower"] == cap
            assert row["result"]["policy"] == pol

    reg = read_json("results/regulatory_applicability_v1/audit.json")
    assert sum(a["far_wide_street_unresolved"] for a in reg["parcel_audits"]) == 46
    expected_screens = {
        ("development", "public_service"): 63,
        ("development", "plus_designations"): 63,
        ("development", "plus_split_and_easements"): 59,
        ("relative_small", "public_service"): 84,
        ("relative_small", "plus_designations"): 84,
        ("relative_small", "plus_split_and_easements"): 77,
        ("relative_middle", "public_service"): 64,
        ("relative_middle", "plus_designations"): 52,
        ("relative_middle", "plus_split_and_easements"): 50,
        ("relative_large", "public_service"): 330,
        ("relative_large", "plus_designations"): 111,
        ("relative_large", "plus_split_and_easements"): 111,
    }
    for row in reg["screened_cases"]:
        assert row["result"]["capacity_lower"] == expected_screens[(row["group"], row["tier"])]

    holdout = read_json("results/policy_holdout_v1/results.json")["rows"]
    expected_hold = {
        ("relative_small", "conditional_baseline"): (44, 102),
        ("relative_small", "public_service_screen"): (14, 54),
        ("relative_middle", "conditional_baseline"): (36, 101),
        ("relative_middle", "public_service_screen"): (36, 101),
        ("relative_large", "conditional_baseline"): (44, 125),
        ("relative_large", "public_service_screen"): (44, 125),
    }
    for (g, mode), (b0, b10) in expected_hold.items():
        sub = [
            r
            for r in holdout
            if r["group"] == g and r["mode"] == mode and r["exposure_definition"] == "absolute20"
        ]
        assert next(r for r in sub if r["budget"] == 0)["result"]["capacity_lower"] == b0
        assert next(r for r in sub if r["budget"] == 10)["result"]["capacity_lower"] == b10

    sens = read_json("results/targeted_sensitivity_v1/results.json")["rows"]
    alloc = read_json("results/equal_allocation_v1/results.json")["rows"]
    expected_t10 = {
        "reference": (149, 101),
        "Q5": (148, 101),
        "Q15": (149, 101),
        "K2": (148, 91),
        "K6": (149, 102),
        "n15": (176, 150),
        "dwelling90": (153, 107),
        "dwelling110": (144, 97),
        "no_unavailable": (216, 139),
        "two_unavailable": (114, 64),
        "FAR_weight2": (149, 101),
        "clearance_weight2": (149, 101),
    }
    for variant, (small_val, mid_val) in expected_t10.items():
        s_row = next(r for r in sens if r["group"] == "relative_small" and r["variant"] == variant)
        m_row = next(r for r in sens if r["group"] == "relative_middle" and r["variant"] == variant)
        assert all(res["capacity"] == small_val for res in s_row["results"])
        assert all(res["capacity"] == mid_val for res in m_row["results"])
    assert next(r for r in alloc if r["group"] == "relative_small")["capacity"] == 135
    assert next(r for r in alloc if r["group"] == "relative_middle")["capacity"] == 74


def verify_table_b1() -> None:
    expected = {
        ("lazy_batched_v2", "development"): (0, 0.733, 28.1),
        ("lazy_batched_v2", "validation"): (1, 0.721, 19.3),
        ("lazy_fine_v4", "development"): (6, 1.124, 33.8),
        ("lazy_fine_v4", "validation"): (4, 1.082, 21.3),
    }
    for (ver, split), (faster_cnt, ratio, red_pct) in expected.items():
        cases = read_json(f"results/{ver}/{split}/audit.json")["cases"]
        faster = sum(
            c["summary"]["lazy"]["median_seconds"] < c["summary"]["full"]["median_seconds"]
            for c in cases
        )
        full_t = sum(c["summary"]["full"]["median_seconds"] for c in cases)
        lazy_t = sum(c["summary"]["lazy"]["median_seconds"] for c in cases)
        full_c = sum(c["summary"]["full"]["oracle_calls"] for c in cases)
        lazy_c = sum(c["summary"]["lazy"]["oracle_calls"] for c in cases)
        assert faster == faster_cnt
        assert round(full_t / lazy_t, 3) == ratio
        assert round((1 - lazy_c / full_c) * 100, 1) == red_pct


def main() -> None:
    verify_table_1()
    verify_table_2_and_a1()
    verify_table_5()
    verify_tables_6_and_7()
    verify_tables_8_9_10()
    verify_table_b1()
    print(
        "All manuscript tables (Tables 1, 2, 5, 6, 7, 8, 9, 10, A.1, B.1) verified against data and results."
    )


if __name__ == "__main__":
    main()
