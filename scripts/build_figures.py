"""Generate all nine v7 manuscript figures directly from archived spatial data and results."""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import (
    FancyArrowPatch,
    FancyBboxPatch,
    Patch,
    PathPatch,
    Polygon as PolygonPatch,
)
from matplotlib.path import Path as MplPath
import numpy as np
from pyproj import Transformer
from shapely import from_wkt, transform
from shapely.geometry import shape
from shapely.geometry.polygon import orient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

COHORT_ORDER = ("development", "relative_small", "relative_middle", "relative_large")
COHORT_NAMES = {
    "development": "Pilot",
    "relative_small": "Small-lot",
    "relative_middle": "Mid-lot",
    "relative_large": "Large-lot",
}


def read_json(rel_path: str):
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def save_figure(fig, name: str, *, include_1000dpi: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    if include_1000dpi:
        fig.savefig(OUT / f"{name}_1000dpi.png", dpi=1000, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _load_roads(site: dict, old_sources: dict, narmak_ways: list):
    if site["city"] == "tehran":
        return narmak_ways
    source = old_sources[(site["city"], str(site["site"]))]
    data = read_json(f"data/raw/multicity_v1/{source['file']}")
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in data["elements"] if e["type"] == "node"}
    return [
        {"coordinates": [nodes[n] for n in e["nodes"]]}
        for e in data["elements"]
        if e["type"] == "way"
        and e.get("tags", {}).get("highway")
        and all(n in nodes for n in e["nodes"])
    ]


def _draw_morphology_panel(
    ax, site: dict, letter: str, old_sources: dict, narmak_ways: list, *, small: bool = False
) -> None:
    project = Transformer.from_crs(4326, site["epsg"], always_xy=True).transform
    cx, cy = project(*site["centre"])
    features = read_json(
        f"data/processed/multicity_narmak_v2/{site['city']}_{site['site']}.geojson"
    )["features"]
    lines = [
        [(x - cx, y - cy) for x, y in (project(*p) for p in way["coordinates"])]
        for way in _load_roads(site, old_sources, narmak_ways)
    ]
    ax.add_collection(LineCollection(lines, colors="#c4c8c9", linewidths=0.3, zorder=1))

    patches = []
    for feat in features:
        geom = transform(shape(feat["geometry"]), project, interleaved=False)
        for poly in geom.geoms if geom.geom_type == "MultiPolygon" else [geom]:
            poly = orient(poly, sign=1)
            points = []
            codes = []
            for ring in (poly.exterior, *poly.interiors):
                coords = [(x - cx, y - cy) for x, y in ring.coords]
                points.extend(coords)
                codes.extend(
                    [MplPath.MOVETO] + [MplPath.LINETO] * (len(coords) - 2) + [MplPath.CLOSEPOLY]
                )
            patches.append(PathPatch(MplPath(points, codes)))

    ax.add_collection(
        PatchCollection(patches, facecolor="#20566c", edgecolor="white", linewidth=0.055, zorder=2)
    )
    ax.set(xlim=(-500, 500), ylim=(-500, 500), aspect="equal", xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)
        sp.set_color("#aab3b6")

    city = site["city"].replace("_", " ").title()
    if small:
        city += f" · {site['site']}"
    ax.set_title(
        f"{letter}  {city}\nn = {len(features):,}",
        loc="left",
        fontsize=7 if small else 8,
        pad=4,
    )

    # White backing boxes keep scale bars and north arrows legible over dense footprints.
    ax.add_patch(
        FancyBboxPatch(
            (-460, -470),
            230,
            95,
            boxstyle="round,pad=0,rounding_size=14",
            facecolor="white",
            edgecolor="none",
            zorder=3,
        )
    )
    ax.plot([-445, -245], [-445, -445], color="#172e39", lw=1.3, zorder=4)
    ax.text(
        -345,
        -418,
        "200 m",
        ha="center",
        va="bottom",
        fontsize=5.5 if small else 6,
        weight="bold",
        color="#172e39",
        zorder=4,
    )

    ax.add_patch(
        FancyBboxPatch(
            (395, 290),
            70,
            180,
            boxstyle="round,pad=0,rounding_size=14",
            facecolor="white",
            edgecolor="none",
            zorder=3,
        )
    )
    ax.annotate(
        "N",
        xy=(430, 455),
        xytext=(430, 310),
        ha="center",
        va="center",
        fontsize=6,
        weight="bold",
        color="#172e39",
        arrowprops=dict(arrowstyle="-|>", color="#172e39", lw=0.75),
        zorder=4,
    )


def build_figures_1_and_2() -> None:
    audit = read_json("results/multicity_narmak_v2/audit.json")
    old = read_json("results/multicity_v1/audit.json")
    old_sources = {(s["city"], str(s["site"])): s["source"] for s in old["sites"]}
    narmak_ways = read_json("results/tehran_v2/road_context.json")["narmak"]["ways"]

    fig, axs = plt.subplots(2, 3, figsize=(7.1, 5.25))
    for ax, site, letter in zip(axs.flat, [s for s in audit["sites"] if s["main_figure"]], "abcde"):
        _draw_morphology_panel(ax, site, letter, old_sources, narmak_ways)
    axs[1, 2].axis("off")
    axs[1, 2].text(0.04, 0.77, "Equal 1 km × 1 km windows", weight="bold", fontsize=8.5)
    axs[1, 2].text(0.04, 0.62, "Building footprints", fontsize=8, color="#20566c")
    axs[1, 2].text(0.04, 0.50, "Street context", fontsize=8, color="#64757c")
    axs[1, 2].text(
        0.04,
        0.29,
        "Overture Maps 2026-10-21.0\n© OpenStreetMap contributors\nODbL",
        fontsize=7,
        linespacing=1.5,
    )
    fig.subplots_adjust(hspace=0.32, wspace=0.10, left=0.02, right=0.99, bottom=0.02, top=0.93)
    save_figure(fig, "Figure_1")

    fig, axs = plt.subplots(3, 4, figsize=(7.1, 6.7))
    for index, site in enumerate([s for s in audit["sites"] if s["city"] != "tehran"]):
        _draw_morphology_panel(
            axs[index % 3, index // 3],
            site,
            chr(97 + index),
            old_sources,
            narmak_ways,
            small=True,
        )
    fig.subplots_adjust(hspace=0.28, wspace=0.12, left=0.02, right=0.99, bottom=0.02, top=0.95)
    save_figure(fig, "Figure_2")


def build_figure_3() -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.set(xlim=(0, 12.4), ylim=(0, 6.0))
    ax.axis("off")

    def draw_box(x, y, w, h, kicker, heading, body, facecolor):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor=facecolor,
                edgecolor="#4e6a77",
                lw=0.9,
            )
        )
        ax.text(
            x + w / 2,
            y + h - 0.24,
            kicker,
            ha="center",
            va="top",
            fontsize=6.8,
            weight="bold",
            color="#4a6370",
        )
        ax.text(
            x + w / 2,
            y + h - 0.56,
            heading,
            ha="center",
            va="top",
            fontsize=8.3,
            weight="bold",
            color="#152630",
        )
        ax.text(
            x + w / 2,
            y + h * 0.34,
            body,
            ha="center",
            va="center",
            fontsize=7.3,
            linespacing=1.42,
            color="#1f3440",
        )

    def draw_arrow(start, end, color="#3f5966"):
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=11,
                lw=1.15,
                color=color,
            )
        )

    slate = "#eef3f5"
    sage = "#e3efe9"
    sand = "#f5eadc"

    draw_box(
        0.2,
        3.55,
        2.6,
        2.1,
        "DATA LAYER",
        "Cadastral inputs",
        "Tax-lot geometry\nExisting dwellings $e_i$\nRecorded FAR $f_i$",
        slate,
    )
    draw_box(
        3.3,
        3.55,
        2.6,
        2.1,
        "CATALOG / ALG. 1",
        "Finite assembly designs",
        "Connected sets $|S_p| \\leq K$\nClearance envelopes\nDual-repair certificates",
        slate,
    )
    draw_box(
        6.4,
        3.55,
        2.6,
        2.1,
        "STAGE 1 (EX ANTE)",
        "Common area reform $x_{ar}$",
        "Fixed area packages\nBudget $\\sum c_{ar} x_{ar} \\leq B$\nScenario-gen. master",
        sage,
    )
    draw_box(
        9.5,
        3.55,
        2.6,
        2.1,
        "UNCERTAINTY SET $\\Omega$",
        "Compound stress $\\omega$",
        "Lot loss $\\Gamma \\leq 1$\nUnit size $a_\\omega \\in \\{80, 100\\}\\,\\mathrm{m}^2$\nJoint realizations",
        sand,
    )

    draw_box(
        0.2,
        0.75,
        5.7,
        2.1,
        "INDEPENDENT CERTIFICATION",
        "Exhaustive-policy dynamic programming",
        "Enumerate all $4^5 = 1\\mathrm{,}024$ policies via resource convolution\n"
        "Certify minimum cost, frontier $C(B, D)$, or infeasibility",
        slate,
    )
    draw_box(
        6.4,
        0.75,
        2.6,
        2.1,
        "ALGORITHMS 2–4",
        "Adversarial separation",
        "Target-slack cut (Alg. 2)\nWorst-event gap $[L, U]$\nFrontier $C(B, D)$ check",
        sage,
    )
    draw_box(
        9.5,
        0.75,
        2.6,
        2.1,
        "STAGE 2 (EX POST)",
        "Adaptive projects $y_{p\\omega}$",
        "Re-select disjoint lots\nCoordination $\\sum q_p y_{p\\omega} \\leq Q$\nExposure $\\sum e_p y_{p\\omega} \\leq D$",
        slate,
    )

    draw_arrow((2.82, 4.6), (3.28, 4.6))
    draw_arrow((5.92, 4.6), (6.38, 4.6))
    draw_arrow((9.02, 4.6), (9.48, 4.6))
    draw_arrow((10.8, 3.53), (10.8, 2.87))
    draw_arrow((9.48, 1.8), (9.02, 1.8))
    draw_arrow((6.38, 1.8), (5.92, 1.8))
    draw_arrow((7.7, 2.87), (7.7, 3.53), color="#a9522d")

    ax.text(
        7.82,
        3.20,
        "Violating event $\\omega^*$\n(Alg. 2 / Alg. 4 cut)",
        ha="left",
        va="center",
        fontsize=7.1,
        weight="bold",
        color="#924423",
    )
    ax.text(
        0.2,
        0.22,
        "$B$: reform credit budget   |   $Q$: coordination limit   |   "
        "$D$: existing-stock exposure cap   |   $K$: max assembly size   |   FAR: floor-area ratio",
        fontsize=7.3,
        color="#384c56",
    )
    fig.tight_layout(pad=0.35)
    save_figure(fig, "Figure_3", include_1000dpi=True)


def build_figures_4_and_5() -> None:
    availability = read_json("results/availability_v1/results.json")
    row = next(
        r
        for r in availability["rows"]
        if r["group"] == "relative_small" and r["exposure_cap"] == 20
    )
    data = read_json("results/robust_capacity_v2/relative_small/catalogue.json")
    attack = row["nominal_minimum_blocking_set"]
    blocked = attack["blocked"]
    index = blocked.bit_length() - 1
    recourses = [attack["recourse"], row["all_single_parcel_recourse"][index + 1]]
    policies = [row["nominal"]["policy"], row["availability_robust"]["policy"]]
    colors = ["#e3e7e9", "#8bb7cc", "#e9c46a", "#86b69b"]

    fig, axs = plt.subplots(2, 5, figsize=(7.1, 4.5))
    for a, area in enumerate(data["inputs"]):
        geoms = [from_wkt(w) for w in area["geometries_wkt"]]
        bounds = np.array([g.bounds for g in geoms])
        xmin, ymin = bounds[:, :2].min(axis=0)
        xmax, ymax = bounds[:, 2:].max(axis=0)
        margin = max(xmax - xmin, ymax - ymin) * 0.14
        for col in range(2):
            ax = axs[col, a]
            selected = recourses[col]["witnesses"][0]["selected"]
            for i, g in enumerate(geoms):
                unavailable = bool(blocked & (1 << (area["offset"] + i)))
                for poly in g.geoms if g.geom_type == "MultiPolygon" else [g]:
                    ax.add_patch(
                        PolygonPatch(
                            np.array(poly.exterior.coords),
                            facecolor="#efb7b7" if unavailable else colors[policies[col][a]],
                            edgecolor="#a32c38" if unavailable else "#63717a",
                            lw=0.75 if unavailable else 0.4,
                            hatch="xxx" if unavailable else None,
                        )
                    )
            for cid in selected:
                ca, mask, p = map(int, cid.split(":"))
                if ca != a:
                    continue
                geom = next(
                    g
                    for g in data["geometry_columns"]
                    if g["area"] == a and g["mask"] == mask and g["clearance"] == p // 2
                )
                rect = from_wkt(geom["witness"]["rectangle_wkt"])
                ax.add_patch(
                    PolygonPatch(
                        np.array(rect.exterior.coords),
                        facecolor="none",
                        edgecolor="#142e3a",
                        lw=0.85,
                        hatch="///",
                    )
                )
            ax.set(
                xlim=(xmin - margin, xmax + margin),
                ylim=(ymin - margin, ymax + margin),
                aspect="equal",
            )
            ax.axis("off")
            length = 20 if xmax - xmin < 120 else 50
            y = ymin - margin * 0.6
            ax.plot([xmin, xmin + length], [y, y], c="#253b45", lw=1.4)
            ax.text(xmin, y + margin * 0.15, f"{length} m", fontsize=6)
            ax.set_title(f"{area['case']['key']} · Pkg {policies[col][a]}", fontsize=7.5, pad=2)
            ax.annotate(
                "N",
                xy=(0.96, 0.85),
                xytext=(0.96, 0.59),
                xycoords="axes fraction",
                ha="center",
                fontsize=6,
                arrowprops=dict(arrowstyle="-|>", lw=0.6),
            )

    for col, (name, rec) in enumerate(
        zip(["Nominal policy", "Availability-robust policy"], recourses)
    ):
        credits = sum((0, 1, 1, 2)[p] for p in policies[col])
        unit = "credit" if credits == 1 else "credits"
        fig.text(
            0.02,
            0.965 if col == 0 else 0.505,
            f"{name}   |   {credits} {unit}   |   {rec['objective']} net units",
            ha="left",
            fontsize=9,
            weight="bold",
        )

    legends = [
        Patch(facecolor=color, label=label)
        for color, label in zip(
            colors, ["0: baseline", "1: FAR + height", "2: 1 m clearance", "3: combined"]
        )
    ]
    legends += [
        Patch(
            facecolor="#efb7b7",
            edgecolor="#a32c38",
            hatch="xxx",
            label="Unavailable lot (3067980005)",
        ),
        Patch(
            facecolor="none", edgecolor="#142e3a", hatch="///", label="Selected building footprint"
        ),
    ]
    fig.legend(handles=legends, loc="lower center", ncol=3, fontsize=6.8, frameon=False)
    fig.subplots_adjust(top=0.88, bottom=0.12, hspace=0.78, wspace=0.22, left=0.03, right=0.98)
    save_figure(fig, "Figure_4")

    # Figure 5: BK_6798 parcels and adjacency graph
    area = data["inputs"][2]
    geoms = [from_wkt(w) for w in area["geometries_wkt"]]
    edges = [
        (i, j)
        for i, mask in enumerate(area["adjacency"])
        for j in range(len(geoms))
        if j > i and (mask & (1 << j))
    ]
    blocked_local = [i for i in range(len(geoms)) if blocked & (1 << (area["offset"] + i))]
    fig, (ax, gr) = plt.subplots(
        1, 2, figsize=(7.0, 4.0), gridspec_kw={"width_ratios": [0.85, 1.15]}
    )

    for i, g in enumerate(geoms):
        is_blocked = i in blocked_local
        for poly in g.geoms if g.geom_type == "MultiPolygon" else [g]:
            ax.add_patch(
                PolygonPatch(
                    np.array(poly.exterior.coords),
                    facecolor="#efb7b7" if is_blocked else "#d8e5eb",
                    edgecolor="#a32c38" if is_blocked else "#536a76",
                    hatch="xxx" if is_blocked else None,
                    lw=0.75 if is_blocked else 0.55,
                )
            )
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("a  Tax lots (BK_6798)", loc="left", weight="bold")
    bounds = np.array([g.bounds for g in geoms])
    xmin, ymin = bounds[:, :2].min(axis=0)
    xmax, ymax = bounds[:, 2:].max(axis=0)
    ax.plot([xmin, xmin + 20], [ymin - 14, ymin - 14], color="#253b45", lw=1.5)
    ax.text(xmin, ymin - 10, "20 m", fontsize=7)
    ax.set_ylim(ymin - 22, ymax + 10)
    ax.annotate(
        "N",
        xy=(0.90, 0.88),
        xytext=(0.90, 0.62),
        xycoords="axes fraction",
        ha="center",
        fontsize=7,
        arrowprops=dict(arrowstyle="-|>", lw=0.7),
    )

    theta = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, len(geoms), endpoint=False)
    pos = np.array([np.cos(theta), np.sin(theta)]).T
    for i, j in edges:
        critical = i in blocked_local or j in blocked_local
        gr.plot(
            pos[[i, j], 0],
            pos[[i, j], 1],
            color="#b24d58" if critical else "#9aaab2",
            lw=1.35 if critical else 0.9,
            ls="--" if critical else "-",
            zorder=1,
        )
    for i, (x, y) in enumerate(pos):
        is_blocked = i in blocked_local
        gr.scatter(
            [x],
            [y],
            s=650,
            c="#e9acb3" if is_blocked else "#bfd7e2",
            edgecolors="#a32c38" if is_blocked else "#48616c",
            linewidths=1.1 if is_blocked else 0.8,
            zorder=2,
        )
        gr.text(
            x,
            y,
            area["ids"][i][-4:],
            ha="center",
            va="center",
            fontsize=7.2,
            weight="bold" if is_blocked else "normal",
            zorder=3,
        )
    gr.set(xlim=(-1.35, 1.35), ylim=(-1.45, 1.25), aspect="equal")
    gr.axis("off")
    gr.set_title("b  Physical adjacency graph", loc="left", weight="bold")
    gr.text(
        0,
        -1.36,
        "Red node (0005): zero-unit linchpin lot (8,217 m², degree 9)\n"
        "Dashed red edges: assembly links lost when 0005 is unavailable",
        ha="center",
        fontsize=7.2,
    )
    fig.tight_layout()
    save_figure(fig, "Figure_5")


def build_figures_6_and_7() -> None:
    failures = [
        r
        for r in read_json("results/joint_resilience_v1/verification.json")["rows"]
        if r["obstruction"]
    ]
    fig, ax = plt.subplots(figsize=(6.9, 3.6))
    x = np.arange(len(failures))
    width = 0.28
    maximum = [r["obstruction"]["maximum_even_with_scenario_specific_policy"] for r in failures]
    targets = [r["obstruction"]["target"] for r in failures]
    bars1 = ax.bar(
        x - width / 2,
        maximum,
        width,
        color="#205d73",
        label="Maximum with scenario-specific reform",
    )
    bars2 = ax.bar(
        x + width / 2,
        targets,
        width,
        facecolor="white",
        edgecolor="#a04f44",
        hatch="///",
        lw=1.1,
        label="Fixed study target",
    )
    for bars in (bars1, bars2):
        ax.bar_label(bars, padding=4, fontsize=9)
    for i, (v, t) in enumerate(zip(maximum, targets)):
        ax.text(
            i,
            t + 22,
            f"Necessary shortfall: {t - v} units",
            ha="center",
            fontsize=8.8,
            weight="bold",
            color="#8e433b",
        )
    ax.set(
        xticks=x,
        xticklabels=[
            "Small-lot cohort\n(BK_6798 lot ...0005 blocked + MN 100 m²)",
            "Mid-lot cohort\n(BK_816 lot ...0001 blocked + BX 100 m²)",
        ],
        ylabel="Net dwelling units",
        ylim=(0, 210),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e5e7", lw=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, fontsize=8.2)
    fig.tight_layout()
    save_figure(fig, "Figure_6", include_1000dpi=True)

    ablation = read_json("results/availability_cut_ablation_v1/results.json")
    fig, ax = plt.subplots(figsize=(6.9, 3.8))
    x = np.arange(8)
    for shift, kind, color, label in (
        (-0.17, "slack", "#206a7d", "Target-slack cuts (Alg. 2)"),
        (0.17, "hitting", "#c98843", "Union-hitting cuts"),
    ):
        vals = [len(r["runs"][kind]["iterations"]) for r in ablation["rows"]]
        ax.bar(x + shift, vals, width=0.31, color=color, label=label, zorder=3)
        for i, (r, v) in enumerate(zip(ablation["rows"], vals)):
            ax.text(
                i + shift,
                v * 1.14,
                str(v) + ("+" if r["runs"][kind]["status"] != "OPTIMAL" else ""),
                ha="center",
                va="bottom",
                fontsize=7.3,
                weight="bold" if kind == "slack" else "normal",
            )
    ax.set(yscale="log", ylim=(1, 2200), ylabel="Recourse evaluations (log scale)")
    labels = [
        f"{COHORT_NAMES[r['group']]}\nD = {r['exposure_cap'] if r['exposure_cap'] is not None else '∞'}"
        for r in ablation["rows"]
    ]
    ax.set_xticks(x, labels, fontsize=7.3)
    ax.grid(axis="y", which="major", color="#dde2e5", lw=0.6, zorder=0)
    ax.legend(frameon=False, loc="upper right", fontsize=8.2)
    fig.tight_layout()
    save_figure(fig, "Figure_7", include_1000dpi=True)


def build_figures_8_and_9() -> None:
    old = read_json("results/resilient_frontier_v1/results.json")["rows"]
    new = read_json("results/policy_holdout_v1/results.json")["rows"]

    def select(rows, g, cap, mode=None):
        return sorted(
            [
                r
                for r in rows
                if r["group"] == g
                and r["exposure_definition"] == cap
                and (mode is None or r["mode"] == mode)
            ],
            key=lambda r: r["budget"],
        )

    fig, axs = plt.subplots(2, 2, figsize=(7.5, 5.4), layout="constrained")
    styles = [
        ("absolute20", "#0072B2", "-", "20 units (D = 20)"),
        ("five_percent_floor", "#009E73", "--", "5% of existing stock"),
        ("ten_percent_floor", "#D55E00", "-.", "10% of existing stock"),
        ("uncapped", "#6F4E7C", ":", "Uncapped (D = ∞)"),
    ]
    for ax, g, letter in zip(axs.flat, COHORT_ORDER, "abcd"):
        rows = []
        for cap, color, ls, label in styles:
            rows = select(old, g, cap)
            ax.plot(
                range(11),
                [r["result"]["capacity_lower"] for r in rows],
                color=color,
                ls=ls,
                lw=1.9,
                label=label,
            )
        target = rows[0]["prior_target"]
        ax.axhline(target, color="#444444", lw=0.9, ls=(0, (5, 4)))
        x_pos, va, ha = (
            (0.4, "top", "left")
            if g in ("relative_small", "relative_middle")
            else (10.1, "bottom", "right")
        )
        y_off = -2.2 if va == "top" else 2.2
        ax.text(
            x_pos,
            target + y_off,
            f"Target T = {target}",
            fontsize=7.3,
            va=va,
            ha=ha,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0),
        )
        ax.set(
            title=f"{letter}  {COHORT_NAMES[g]} cohort",
            xlabel="Reform budget B (credits)",
            ylabel="Guaranteed net units",
            xlim=(-0.15, 10.3),
        )
        ax.set_xticks(range(0, 11, 2))
        ax.grid(axis="y", alpha=0.17)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8.0)
    save_figure(fig, "Figure_8", include_1000dpi=True)

    fig, axs = plt.subplots(1, 3, figsize=(7.5, 3.25), layout="constrained")
    for ax, g, letter in zip(axs, COHORT_ORDER[1:], "abc"):
        rows = []
        for mode, color in [
            ("conditional_baseline", "#0072B2"),
            ("public_service_screen", "#D55E00"),
        ]:
            for cap, ls in [("absolute20", "-"), ("ten_percent_floor", "--")]:
                rows = select(new, g, cap, mode)
                label = (
                    "Unscreened" if mode == "conditional_baseline" else "Public/service screen"
                ) + (" · D = 20" if cap == "absolute20" else " · 10% stock")
                ax.plot(
                    range(11),
                    [r["result"]["capacity_lower"] for r in rows],
                    color=color,
                    ls=ls,
                    lw=1.9,
                    label=label,
                )
        target = rows[0]["target"]
        ax.axhline(target, color="#444444", lw=0.9, ls=(0, (5, 4)))
        va = "top" if g == "relative_small" else "bottom"
        y_off = -4.0 if va == "top" else 1.5
        ax.text(
            9.9,
            target + y_off,
            f"T = {target}",
            fontsize=7.3,
            ha="right",
            va=va,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0),
        )
        ax.set(
            title=f"{letter}  Holdout {COHORT_NAMES[g]}",
            xlabel="Reform budget B (credits)",
            xlim=(-0.15, 10.3),
        )
        ax.set_xticks([0, 5, 10])
        ax.grid(axis="y", alpha=0.17)
    axs[0].set_ylabel("Guaranteed net units")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=8.0)
    save_figure(fig, "Figure_9", include_1000dpi=True)


def main() -> None:
    build_figures_1_and_2()
    build_figure_3()
    build_figures_4_and_5()
    build_figures_6_and_7()
    build_figures_8_and_9()
    expected = [f"Figure_{i}.{ext}" for i in range(1, 10) for ext in ("png", "pdf", "svg")]
    expected += [f"Figure_{i}_1000dpi.png" for i in (3, 6, 7, 8, 9)]
    missing = [name for name in expected if not (OUT / name).is_file()]
    if missing:
        raise RuntimeError(f"Missing generated figure assets: {missing}")
    print(f"Generated all {len(expected)} figure files in {OUT.relative_to(ROOT).as_posix()}/")


if __name__ == "__main__":
    main()
