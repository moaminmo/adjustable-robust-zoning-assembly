# Mathematical Notes and Module Correspondence

This note maps the mathematical components in *From Statutory Density to Buildable Supply: Adjustable Robust Appraisal of Zoning Reforms and Parcel Assembly* to their implementations in `src/geopolicy/` and verification entry points in `scripts/`.

## 1. Parcel-Assembly Graph and Geometric Placement (Algorithm 1)

- Connected lot subsets of cardinality at most $K$ on the parcel adjacency graph are enumerated via bitmask DP in [`geopolicy.topology`](../src/geopolicy/topology.py).
- Rectilinear building-envelope placement inside union polygons after clearance setbacks (`0 m`, `1 m`, or `2 m`) is implemented in [`geopolicy.geometry`](../src/geopolicy/geometry.py), [`geopolicy.corner_geometry`](../src/geopolicy/corner_geometry.py), and [`geopolicy.fast_geometry`](../src/geopolicy/fast_geometry.py).
- Lazy geometric pricing and dual-repair certificate caching (deferring exact Shapely offset/containment solves until optimistic upper bounds permit improvement) are handled in [`geopolicy.lazy_geometry`](../src/geopolicy/lazy_geometry.py), [`geopolicy.completion`](../src/geopolicy/completion.py), and [`geopolicy.support_bounds`](../src/geopolicy/support_bounds.py).

## 2. Tier 1 and Tier 2 Column Generation & Certification

- Column-generation pricing and branch-and-bound / certified master routines are implemented in [`geopolicy.column_generation`](../src/geopolicy/column_generation.py), [`geopolicy.column_generation_frontier`](../src/geopolicy/column_generation_frontier.py), [`geopolicy.column_generation_anytime`](../src/geopolicy/column_generation_anytime.py), [`geopolicy.column_generation_area`](../src/geopolicy/column_generation_area.py), [`geopolicy.area_master`](../src/geopolicy/area_master.py), [`geopolicy.certified_master`](../src/geopolicy/certified_master.py), and [`geopolicy.certification`](../src/geopolicy/certification.py).
- Audited by `scripts/benchmark_implicit.py`, `scripts/benchmark_frontier_holdout.py`, `scripts/verify_frontier_holdout.py`, `scripts/verify_final_certification.py`, and `scripts/verify_layout_witnesses.py`.

## 3. Two-Stage Adjustable Robust Zoning & Adversary Separation (Algorithms 2–4)

- **Nominal & Attribute Uncertainty (`robust_policy.py`):** Evaluates ex-ante area-level reform packages $x_{ar}$ against worst-case dwelling-size/attribute realizations under coordination ceiling $Q$ and existing-stock exposure cap $D$.
- **Availability Uncertainty (`availability.py`):** Models parcel-loss ambiguity sets ($\Gamma \le 1$) and generates target-slack cuts vs. union-hitting cuts (Table 6, Table 7, Figure 7).
- **Joint Uncertainty & Capacity Frontier (`local_frontiers.py`, `resilient_frontier.py`, `scenario_cache.py`):** Exact decomposition over independent area-package recourses and compound events $\omega \in \Omega$, certifying the robust capacity frontier $C(B, D)$ via both master–subproblem cut generation and full-policy dynamic-programming convolution across all $4^5 = 1,024$ policies (Figure 3, Tables 8–10, Figures 8–9).
