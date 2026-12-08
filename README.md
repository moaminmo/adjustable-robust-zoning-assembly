# Adjustable Robust Zoning and Parcel Assembly

Replication code, frozen spatial inputs, certified optimization outputs, and figure builders for:

> **From Statutory Density to Buildable Supply: Adjustable Robust Appraisal of Zoning Reforms and Parcel Assembly**

The repository implements the two-stage adjustable robust optimization model, exact geometric parcel-assembly pricing oracles, dynamic-programming policy enumeration, out-of-sample holdout verification, and manuscript table/figure generation (`Tables 1–10`, `Tables A.1–B.1`, and `Figures 1–9`).

## Repository Layout

- `src/geopolicy/` — Core Python library covering cadastral topology (`topology.py`), geometric envelope placement and lazy pricing (`geometry.py`, `corner_geometry.py`, `lazy_geometry.py`, `fast_geometry.py`, `completion.py`), CP-SAT assembly and reform optimization (`capacity.py`, `optimization.py`, `decomposition.py`, `support_bounds.py`, `column_generation*.py`, `certification.py`, `certified_master.py`, `area_master.py`), adjustable robust policy and frontier solvers (`robust_policy.py`, `availability.py`, `local_frontiers.py`, `resilient_frontier.py`, `scenario_cache.py`), screening and regulatory applicability helpers (`screening.py`, `regulatory_rules.py`, `research.py`), and snapshot retrieval (`data.py`).
- `scripts/` — Experiment drivers, independent verifiers, table cross-checkers (`verify_v7_tables.py`), figure generator (`build_figures.py`), and top-level runner (`reproduce.py`).
- `tests/` — Unit and regression test suite (800 tests covering topology, geometry oracles, dual repairs, column generation, robust policies, regulatory filters, and data utilities).
- `configs/` — Protocol and instance specifications, including outcome-blind selection locks (`frontier_validation_v6.json`, `policy_holdout_v1.json`, `prior_geometric_parcels.json`).
- `data/` — Frozen raw HTTP/Parquet responses (`data/raw/`), processed GeoJSON inputs (`data/processed/`), and SHA-256 download manifests (`data/manifests/`).
- `results/` — Certified outputs for design cohorts (`robust_capacity_v2`, `intervention_frontier_v1`, `availability_v1`, `availability_cut_ablation_v1`, `joint_resilience_v1`, `resilient_frontier_v1`, `targeted_sensitivity_v1`, `equal_allocation_v1`), holdout cohorts (`policy_holdout_v1`, `implicit_pricing_v6`), closed Tier 2 instances (`final_certification/closed`), geometric/five-city audits (`five_city_kernel_audit_v1.json`, `lazy_batched_v2`, `lazy_fine_v4`, `lazy_geometry_report`, `multicity_v1`, `multicity_narmak_v2`, `tehran_v2`), and regulatory applicability checks (`regulatory_applicability_v1`).
- `docs/` — Concise mathematical correspondence between manuscript formulations and code modules (`docs/mathematical_notes.md`).

## Installation

Python 3.11+ is required (tested under Python 3.14.2 with OR-Tools `9.15.6755` and Shapely `2.2.0`).

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
```

## Verification and Reproduction

Run the standard verification pipeline (800 unit tests, SHA-256 data-integrity checks, certified original and holdout resilient frontiers, structural sensitivity and equal-allocation checks, NYC regulatory screen audit, manuscript Tables 1–10 and A.1–B.1 checks, and Figures 1–9 generation into `figures/`):

```bash
python -X utf8 scripts/reproduce.py
```

Run the full verification suite including Table 6 availability/joint-stress certifications, Tier 2 flat-universe validation audits, closed Tier 2 warm certifications, and Appendix B layout witnesses:

```bash
python -X utf8 scripts/reproduce.py --full
```

Targeted entry points:

- `pytest tests` — Execute the 800-test unit suite.
- `python -X utf8 scripts/verify_v7_tables.py` — Cross-check all reported tables (`1, 2, 5, 6, 7, 8, 9, 10, A.1, B.1`) against frozen JSON outputs.
- `python -X utf8 scripts/build_figures.py` — Render `Figure_1` through `Figure_9` in both PNG (300 dpi) and SVG under `figures/`.

Verification logs and step digests are written under `results/replay/`.

## Data Sources and Attribution

- **New York City:** NYC Department of City Planning PLUTO (`26v2`), NYC Department of Finance Digital Tax Map via NYC Open Data, and NYC Zoning Resolution text (`12-10`, `23-21`, `23-22`, `23-361`).
- **Paris:** IGN / Etalab cadastral parcel geometries (`geo.api.gouv.fr`) and PLU regulatory reference pages.
- **Tehran, London, Beijing (contextual and morphological windows):** Overture Maps Foundation release `2026-10-21.0` and OpenStreetMap contributors (`ODbL`).

All spatial analyses operate exclusively on frozen local snapshots; running the verification suite does not require network access.

## License

Released under the [MIT License](LICENSE).
