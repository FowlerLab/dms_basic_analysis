"""Publication-grade DMS figures (lazy Matplotlib imports; Fowler Lab Blue=LoF / Red=GoF palette; PNG + SVG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dms_basic_analysis.clustering import AA_ORDER, ClusteringResult
from dms_basic_analysis.palette import (
    CLINVAR_COLORS,
    DOMAIN_PALETTE,
    NEUTRAL_GRAY,
    SILVER_GRAY,
    get_cluster_colors,
    get_fowler_diverging_cmap,
)
from dms_basic_analysis.qc_filter import FilterAudit
from dms_basic_analysis.ribbon3d import render_ribbon_structure


def _save_fig(fig: Any, out_base: Path) -> dict[str, str]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_base.with_suffix(".png")
    svg_path = out_base.with_suffix(".svg")
    fig.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    return {"png": str(png_path), "svg": str(svg_path)}


def _setup_style() -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    return matplotlib, plt


def _domain_palette(domains: list[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {"Unannotated / Linker": NEUTRAL_GRAY}
    for idx, d in enumerate(domains):
        name = str(d.get("name", f"Domain {idx+1}"))
        if name not in out:
            out[name] = DOMAIN_PALETTE[idx % len(DOMAIN_PALETTE)]
    return out


def _clinvar_exact_color(row: Any, fallback_class: str = "VUS") -> str:
    """Color individual ClinVar variant by exact P/LP/B/LB subcategory; mixed P/LP -> P, B/LB -> B."""
    exact = str(getattr(row, "clinvar_sig_exact", "") or "")
    if exact in CLINVAR_COLORS:
        return CLINVAR_COLORS[exact]
    return CLINVAR_COLORS.get(fallback_class, SILVER_GRAY)


# ---------------------------------------------------------------------------
# 0. Domain Architecture Cartoon (Section 2)
# ---------------------------------------------------------------------------


def _detect_assayed_span(pos_df: pd.DataFrame) -> tuple[int, int, bool]:
    """Return (start, end, is_tiled) for assayed missense positions relative to full protein length."""
    prot_len = int(pos_df["position"].max()) if len(pos_df) else 1
    scored = pos_df.loc[pos_df["n_missense"] > 0, "position"]
    if len(scored) == 0:
        return 1, prot_len, False
    lo, hi = int(scored.min()), int(scored.max())
    is_tiled = (hi - lo + 1) < int(0.75 * prot_len)
    return (lo, hi, True) if is_tiled else (1, prot_len, False)


def plot_domain_architecture(
    gene: str,
    prot_len: int,
    domains: list[dict[str, Any]],
    *,
    construct_tag: str = "",
    functional_sites: list[dict[str, Any]] | None = None,
    canonical_pdbs: list[dict[str, Any]] | None = None,
    assayed_range: tuple[int, int] | None = None,
    out_dir: Path,
) -> dict[str, str]:
    """Draw a publication-style linear domain architecture schematic with construct tag & PDB spans."""
    _, plt = _setup_style()
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(13.2, 3.2))
    dpal = _domain_palette(domains)

    # Backbone bar
    ax.plot([1, prot_len], [0.0, 0.0], color="#475569", lw=6.0, solid_capstyle="round", zorder=1)

    # Optional N-term or C-term construct tag badge
    tag_l = (construct_tag or "").lower()
    if construct_tag:
        tag_w = max(32, int(prot_len * 0.12))
        if "c-term" in tag_l or "cterm" in tag_l:
            tx = prot_len + 8
            ax.plot([prot_len, tx], [0.0, 0.0], color="#64748b", lw=2.5, ls="--", zorder=1)
        else:
            tx = -tag_w - 8
            ax.plot([tx + tag_w, 1], [0.0, 0.0], color="#64748b", lw=2.5, ls="--", zorder=1)
        rect = Rectangle(
            (tx, -0.22),
            tag_w,
            0.44,
            facecolor="#f1f5f9",
            edgecolor="#475569",
            lw=1.3,
            zorder=3,
        )
        ax.add_patch(rect)
        ax.text(
            tx + tag_w / 2.0,
            0.0,
            construct_tag.replace("N-term ", "").replace("C-term ", ""),
            ha="center",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color="#1e293b",
            zorder=4,
        )

    # Domain boxes
    for d in domains:
        ds, de = int(d["start"]), int(d["end"])
        name = str(d["name"])
        col = dpal.get(name, "#2563eb")
        is_linker = "linker" in name.lower()
        h = 0.24 if is_linker else 0.48
        alpha = 0.45 if is_linker else 0.92
        rect = Rectangle(
            (ds, -h / 2.0),
            max(1, de - ds),
            h,
            facecolor=col,
            edgecolor="#0f172a" if not is_linker else col,
            lw=1.1,
            alpha=alpha,
            zorder=3,
        )
        ax.add_patch(rect)
        txt_col = "#0f172a" if is_linker else "white"
        frac_w = (de - ds) / max(prot_len, 1)
        if frac_w >= 0.085 or (prot_len <= 600 and (de - ds) >= 55):
            lbl_txt = f"{name}\n({ds}–{de})"
            lbl_fs = 7.8
        elif frac_w >= 0.045 or (prot_len <= 600 and (de - ds) >= 25):
            lbl_txt = f"{name.split()[0]}\n{ds}–{de}"
            lbl_fs = 6.8
        else:
            lbl_txt = name.split()[0]
            lbl_fs = 6.2
        ax.text(
            0.5 * (ds + de),
            0.0,
            lbl_txt,
            ha="center",
            va="center",
            fontsize=lbl_fs,
            fontweight="bold",
            color=txt_col,
            zorder=4,
        )

    # Optional assayed tile highlight band (for sub-region / tiled MAVE libraries)
    if assayed_range is not None:
        as_s, as_e = int(assayed_range[0]), int(assayed_range[1])
        tile_rect = Rectangle(
            (as_s, -0.34),
            max(1, as_e - as_s),
            0.68,
            facecolor="none",
            edgecolor="#CA7682",
            lw=2.2,
            ls="--",
            zorder=5,
        )
        ax.add_patch(tile_rect)
        ax.text(
            0.5 * (as_s + as_e),
            -0.38,
            f"Assayed tile (aa {as_s}–{as_e})",
            ha="center",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color="#943744",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CA7682", alpha=0.92),
            zorder=6,
        )

    # Key landmark annotations above the bar
    for idx, site in enumerate(functional_sites or []):
        s_pos = int(site["start"])
        e_pos = int(site.get("end", s_pos))
        mid = 0.5 * (s_pos + e_pos)
        label = str(site.get("label") or site.get("name") or "")
        col = str(site.get("color") or "#dc2626")
        y_top = 0.52 + (idx % 2) * 0.28
        if e_pos > s_pos:
            ax.plot([s_pos, e_pos], [0.34, 0.34], color=col, lw=3.0, zorder=5)
            ax.plot([mid, mid], [0.34, y_top - 0.05], color=col, lw=0.9, ls=":", zorder=4)
        else:
            ax.plot([mid, mid], [0.24, y_top - 0.05], color=col, lw=1.0, zorder=4)
            ax.scatter([mid], [0.24], s=24, color=col, zorder=5)
        ax.text(mid, y_top, label, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    # Canonical PDB structural coverage brackets below the bar
    for idx, pdb in enumerate(canonical_pdbs or []):
        if pdb.get("start") and pdb.get("end"):
            ps, pe = int(pdb["start"]), int(pdb["end"])
            y_b = -0.48 - idx * 0.24
            ax.plot([ps, pe], [y_b, y_b], color="#334155", lw=2.2)
            ax.plot([ps, ps], [y_b, y_b + 0.08], color="#334155", lw=1.4)
            ax.plot([pe, pe], [y_b, y_b + 0.08], color="#334155", lw=1.4)
            ax.text(
                0.5 * (ps + pe),
                y_b - 0.06,
                f"PDB {pdb['pdb_id']}: {pdb.get('short_desc', '')} (aa {ps}–{pe})",
                ha="center",
                va="top",
                fontsize=7.6,
                color="#334155",
            )

    x_left = -max(34, int(prot_len * 0.14)) if (construct_tag and "c-term" not in tag_l) else -max(10, int(prot_len * 0.015))
    x_right = prot_len + (max(34, int(prot_len * 0.14)) if (construct_tag and "c-term" in tag_l) else max(15, int(prot_len * 0.015)))
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(-1.12, 1.18)
    ax.set_yticks([])
    tick_step = 200 if prot_len > 1200 else (100 if prot_len > 500 else 50)
    ticks = [1] + [t for t in range(tick_step, prot_len, tick_step) if (prot_len - t) >= int(tick_step * 0.35)] + [prot_len]
    ax.set_xticks(ticks)
    ax.set_xlabel(f"{gene} amino acid position (length = {prot_len} aa)")
    ax.set_title(f"{gene} — Domain Architecture, Construct Tag & Structural Coverage", fontsize=11.5, fontweight="bold", pad=8)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)

    res = _save_fig(fig, out_dir / "00_domain_architecture")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 1. Replicate QC, Individual Replicate Histograms & Smooth Barcode Support
# ---------------------------------------------------------------------------


def plot_qc_replicates(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    audit: FilterAudit,
    domains: list[dict[str, Any]],
    gene: str,
    out_dir: Path,
) -> dict[str, str]:
    _, plt = _setup_style()
    reps = audit.available_replicates
    pairs = [(reps[i], reps[j]) for i in range(len(reps)) for j in range(i + 1, len(reps))]
    n_cols = max(3, len(reps))
    prefix = audit.score_prefix
    excl_set = set(audit.excluded_replicates)

    fig = plt.figure(figsize=(14.0, 10.8))
    gs = fig.add_gridspec(3, n_cols, height_ratios=[1.05, 0.95, 0.95], hspace=0.40, wspace=0.28)

    # Row 1: Pairwise replicate correlation scatters
    for idx in range(n_cols):
        ax = fig.add_subplot(gs[0, idx])
        if idx < len(pairs):
            r1, r2 = pairs[idx]
            x = pd.to_numeric(raw_df[f"{prefix}_{r1}"], errors="coerce")
            y = pd.to_numeric(raw_df[f"{prefix}_{r2}"], errors="coerce")
            mask = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
            is_excl = (r1 in excl_set) or (r2 in excl_set)
            color = "#CA7682" if is_excl else "#1D7AAB"
            ax.scatter(x[mask], y[mask], s=5, alpha=0.25, color=color, edgecolors="none", rasterized=True)
            lo = min(float(np.nanpercentile(x[mask], 1)), float(np.nanpercentile(y[mask], 1)), 0.2)
            hi = max(float(np.nanpercentile(x[mask], 99)), float(np.nanpercentile(y[mask], 99)), 1.6)
            ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color="#475569", alpha=0.7)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            key = f"rep{r1}_vs_rep{r2}"
            r_val = audit.pairwise_pearson.get(key, float("nan"))
            rho_val = audit.pairwise_spearman.get(key, float("nan"))
            tag = " [EXCLUDED]" if is_excl else " [KEPT]"
            ax.set_title(f"Rep {r1} vs Rep {r2}{tag}", color="#943744" if is_excl else "#0f172a")
            ax.set_xlabel(f"Rep {r1} score")
            ax.set_ylabel(f"Rep {r2} score")
            ax.text(
                0.04,
                0.95,
                f"n = {int(mask.sum()):,}\nr = {r_val:.3f}\nρ = {rho_val:.3f}",
                transform=ax.transAxes,
                va="top",
                fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.9),
            )
        else:
            ax.axis("off")

    # Row 2: Individual replicate histograms (Synonymous / Missense / Nonsense or 3-nt del)
    has_nons = (raw_df["variant_category"] == "nonsense").sum() >= 5
    rep_class_specs = [
        ("synonymous", "Synonymous", "#4B91A6"),
        ("missense", "Missense", "#1D7AAB"),
        ("nonsense", "Nonsense", "#CA7682") if has_nons else ("3nt deletion", "3-nt deletion", "#A84957"),
    ]
    for idx in range(n_cols):
        ax = fig.add_subplot(gs[1, idx])
        if idx < len(reps):
            r = reps[idx]
            col = f"{prefix}_{r}"
            vals_all = pd.to_numeric(raw_df[col], errors="coerce").dropna()
            is_excl = r in excl_set
            x_hi = min(4.5 if is_excl else 2.8, float(np.percentile(vals_all, 99)) + 0.1) if len(vals_all) else 2.5
            x_lo = max(0.0, float(np.percentile(vals_all, 0.5)) - 0.05) if len(vals_all) else 0.0
            bins = np.linspace(x_lo, x_hi, 40)
            for cat, lbl, c_hex in rep_class_specs:
                sub = pd.to_numeric(raw_df.loc[raw_df["variant_category"] == cat, col], errors="coerce").dropna()
                if len(sub) >= 3:
                    ax.hist(
                        np.clip(sub, x_lo, x_hi),
                        bins=bins,
                        density=True,
                        histtype="step",
                        lw=1.7,
                        color=c_hex,
                        label=f"{lbl} (med={sub.median():.2f})",
                    )
                    ax.hist(
                        np.clip(sub, x_lo, x_hi),
                        bins=bins,
                        density=True,
                        alpha=0.14,
                        color=c_hex,
                    )
            ax.axvline(1.0, color="#0f172a", ls=":", lw=1.1)
            tag = " [EXCLUDED]" if is_excl else " [KEPT]"
            ax.set_title(f"Replicate {r} Distribution{tag}", color="#943744" if is_excl else "#0f172a")
            ax.set_xlabel(f"Rep {r} score")
            ax.set_ylabel("Density")
            ax.legend(loc="upper right", fontsize=7.4, frameon=True)
        else:
            ax.axis("off")

    # Row 3 left: Positional missense coverage
    ax_cov = fig.add_subplot(gs[2, : n_cols - 1])
    dpal = _domain_palette(domains)
    span_lo, span_hi, is_tiled = _detect_assayed_span(pos_df)
    pos_view = pos_df[(pos_df["position"] >= span_lo) & (pos_df["position"] <= span_hi)] if is_tiled else pos_df
    for d in domains:
        ax_cov.axvspan(int(d["start"]), int(d["end"]), color=dpal.get(d["name"], "#94a3b8"), alpha=0.14)
    pct_cov = 100.0 * pos_view["n_missense"].to_numpy(dtype=float) / 19.0
    ax_cov.fill_between(pos_view["position"], 0, pct_cov, color="#63A1C4", alpha=0.38)
    ax_cov.plot(pos_view["position"], pct_cov, color="#176082", lw=0.9)
    mean_cov = float(np.mean(pct_cov)) if len(pct_cov) else 0.0
    ax_cov.axhline(mean_cov, color="#334155", ls="--", lw=1.0, label=f"Mean coverage: {mean_cov:.1f}%")
    if is_tiled:
        ax_cov.set_xlim(max(1, span_lo - 3), min(int(pos_df["position"].max()), span_hi + 3))
        ax_cov.set_title(f"{gene} Positional Missense Coverage (aa {span_lo}–{span_hi}, Post-Filter)")
    else:
        ax_cov.set_xlim(1, int(pos_df["position"].max()))
        ax_cov.set_title(f"{gene} Positional Missense Coverage (Post-Filter)")
    ax_cov.set_ylim(0, 105)
    ax_cov.set_xlabel("Residue position")
    ax_cov.set_ylabel("Missense coverage (% of 19)")
    ax_cov.legend(loc="lower right", frameon=True)

    # Row 3 right: Smooth integer-aligned barcode support histogram (fixes half-integer comb binning!)
    ax_bc = fig.add_subplot(gs[2, n_cols - 1])
    if "mean_quant_barcodes_clean" in clean_df.columns:
        bcs = pd.to_numeric(clean_df["mean_quant_barcodes_clean"], errors="coerce").dropna()
        if len(bcs):
            lo_b = int(np.floor(float(bcs.min())))
            cap = int(np.ceil(float(np.percentile(bcs, 98))))
            step = 1 if (cap - lo_b) <= 35 else max(2, int(np.ceil((cap - lo_b) / 25.0)))
            edges = np.arange(lo_b - 0.25, cap + step + 0.25, step)
            ax_bc.hist(
                np.clip(bcs, lo_b, cap),
                bins=edges,
                color="#1D7AAB",
                alpha=0.82,
                edgecolor="white",
                lw=0.6,
            )
            ax_bc.axvline(
                float(bcs.median()),
                color="#0f172a",
                ls="--",
                lw=1.2,
                label=f"Median = {bcs.median():.1f}",
            )
            ax_bc.set_xlabel(f"Mean quantified barcodes / variant (clipped at p98={cap})")
            ax_bc.set_ylabel("Variants")
            ax_bc.set_title("Barcode Support (Post-Filter, Integer-Aligned)")
            ax_bc.legend(frameon=True)
    else:
        vc = clean_df["variant_category"].value_counts()
        ax_bc.barh(vc.index.astype(str), vc.values, color="#3b82f6")
        ax_bc.set_xlabel("Variants")
        ax_bc.set_title("Scored Variants by Class")

    fig.suptitle(f"{gene} — Data Quality, Per-Replicate Distributions & Filtering", fontsize=12.8, fontweight="bold", y=0.992)
    res = _save_fig(fig, out_dir / "01_qc_replicates")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 2. Domain-Annotated DMS Heatmap (Fowler Lab Colors: Blue=LoF, White=WT, Red=GoF)
# ---------------------------------------------------------------------------


def plot_domain_heatmap(
    clean_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    domains: list[dict[str, Any]],
    gene: str,
    out_dir: Path,
    *,
    wt_center: float = 1.0,
    low_cutoff: float | None = None,
) -> dict[str, str]:
    matplotlib, plt = _setup_style()
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Patch

    prot_len = int(pos_df["position"].max())
    has_del = (clean_df["variant_category"] == "3nt deletion").any()
    has_non = (clean_df["variant_category"] == "nonsense").any()

    row_labels = list(AA_ORDER)
    if has_del:
        row_labels.append("del")
    if has_non:
        row_labels.append("*")

    n_rows = len(row_labels)
    row_idx = {lbl: i for i, lbl in enumerate(row_labels)}

    mat = np.full((n_rows, prot_len), np.nan, dtype=float)
    wt_seq = pos_df.set_index("position")["wt_aa"].to_dict()

    for r in clean_df.itertuples(index=False):
        pos = getattr(r, "position", np.nan)
        sc = getattr(r, "score_clean", np.nan)
        cat = str(getattr(r, "variant_category", ""))
        if not np.isfinite(pos) or not np.isfinite(sc):
            continue
        p = int(pos)
        if p < 1 or p > prot_len:
            continue
        if cat == "missense":
            aa = str(getattr(r, "mut_aa", ""))
            if aa in row_idx:
                mat[row_idx[aa], p - 1] = float(sc)
        elif cat == "synonymous":
            wt = wt_seq.get(p, "")
            if wt in row_idx:
                mat[row_idx[wt], p - 1] = float(sc)
        elif cat == "3nt deletion" and "del" in row_idx:
            mat[row_idx["del"], p - 1] = float(sc)
        elif cat == "nonsense" and "*" in row_idx:
            mat[row_idx["*"], p - 1] = float(sc)

    finite_vals = mat[np.isfinite(mat)]
    vmin = max(0.0, min(0.35, float(np.percentile(finite_vals, 2)))) if len(finite_vals) else 0.25
    vmax = max(1.45, min(2.3, float(np.percentile(finite_vals, 98)))) if len(finite_vals) else 1.6
    if vmin >= wt_center:
        vmin = wt_center - 0.5
    if vmax <= wt_center:
        vmax = wt_center + 0.5

    # Official Fowler Lab 25-stop diverging palette: Blue = LoF, White = WT (1.0), Rose/Wine = GoF, missing = #E0E0E0
    cmap = get_fowler_diverging_cmap(bad_color=NEUTRAL_GRAY)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=wt_center, vmax=vmax)

    span_lo, span_hi, is_tiled = _detect_assayed_span(pos_df)
    span_len = span_hi - span_lo + 1
    n_panels = max(1, int(np.ceil(span_len / 170.0)))
    chunk = int(np.ceil(span_len / n_panels))

    fig = plt.figure(figsize=(16.5, 4.35 * n_panels + 1.0))
    outer = fig.add_gridspec(n_panels, 1, hspace=0.40)

    dpal = _domain_palette(domains)
    ss_colors = {"helix": "#CA7682", "sheet": "#1D7AAB", "coil": NEUTRAL_GRAY, "": NEUTRAL_GRAY}
    pos_mean = pos_df.set_index("position")["mean_score"].reindex(range(1, prot_len + 1)).to_numpy(dtype=float)
    pos_ss = pos_df.set_index("position")["secondary_structure"].reindex(range(1, prot_len + 1)).fillna("").to_list()

    im_handle = None
    for pidx in range(n_panels):
        p_start = span_lo + pidx * chunk
        p_end = min(span_hi, span_lo + (pidx + 1) * chunk - 1)
        width = p_end - p_start + 1
        sub_gs = outer[pidx].subgridspec(4, 1, height_ratios=[0.22, 0.14, 0.60, 2.55], hspace=0.06)

        ax_dom = fig.add_subplot(sub_gs[0])
        ax_dom.set_xlim(p_start - 0.5, p_end + 0.5)
        ax_dom.set_ylim(0, 1)
        ax_dom.axvspan(p_start - 0.5, p_end + 0.5, color="#e2e8f0")
        for d in domains:
            ds, de = int(d["start"]), int(d["end"])
            ov_s, ov_e = max(p_start, ds), min(p_end, de)
            if ov_s <= ov_e:
                ax_dom.axvspan(ov_s - 0.5, ov_e + 0.5, color=dpal.get(d["name"], "#64748b"), alpha=0.90)
                if (ov_e - ov_s + 1) >= 12:
                    ax_dom.text(
                        0.5 * (ov_s + ov_e),
                        0.5,
                        str(d["name"]),
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=7.8,
                        fontweight="bold",
                    )
        ax_dom.set_yticks([])
        ax_dom.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
        ax_dom.set_ylabel("Domain", rotation=0, ha="right", va="center", fontsize=8)
        for sp in ax_dom.spines.values():
            sp.set_visible(False)

        ax_ss = fig.add_subplot(sub_gs[1], sharex=ax_dom)
        ax_ss.set_ylim(0, 1)
        for pos in range(p_start, p_end + 1):
            ax_ss.axvspan(pos - 0.5, pos + 0.5, color=ss_colors.get(pos_ss[pos - 1], "#e2e8f0"), lw=0)
        ax_ss.set_yticks([])
        ax_ss.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
        ax_ss.set_ylabel("2° str.", rotation=0, ha="right", va="center", fontsize=8)
        for sp in ax_ss.spines.values():
            sp.set_visible(False)

        ax_tr = fig.add_subplot(sub_gs[2], sharex=ax_dom)
        xs = np.arange(p_start, p_end + 1)
        ys = pos_mean[p_start - 1 : p_end]
        ax_tr.axhline(wt_center, color="#64748b", ls=":", lw=0.9)
        if low_cutoff is not None:
            ax_tr.axhline(low_cutoff, color="#1d4ed8", ls="--", lw=0.8, alpha=0.7)
        ax_tr.plot(xs, ys, color="#0f172a", lw=1.1)
        ax_tr.scatter(xs[np.isfinite(ys)], ys[np.isfinite(ys)], s=7, color="#1e293b", zorder=3)
        ax_tr.set_ylim(max(0.0, vmin - 0.1), min(vmax + 0.18, np.nanmax(pos_mean) + 0.15) if np.any(np.isfinite(pos_mean)) else vmax)
        ax_tr.set_ylabel("Mean\nscore", fontsize=8)
        ax_tr.tick_params(axis="x", labelbottom=False)

        ax_hm = fig.add_subplot(sub_gs[3], sharex=ax_dom)
        sub_mat = mat[:, p_start - 1 : p_end]
        im_handle = ax_hm.imshow(
            sub_mat,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
            extent=[p_start - 0.5, p_end + 0.5, n_rows - 0.5, -0.5],
        )
        wt_x, wt_y = [], []
        for p in range(p_start, p_end + 1):
            w = wt_seq.get(p, "")
            if w in row_idx:
                wt_x.append(p)
                wt_y.append(row_idx[w])
        if wt_x:
            ax_hm.scatter(wt_x, wt_y, s=4.5, color="#0f172a", marker="o", zorder=4, alpha=0.75)
        if has_del or has_non:
            ax_hm.axhline(len(AA_ORDER) - 0.5, color="#0f172a", lw=0.9)

        ax_hm.set_yticks(range(n_rows))
        ax_hm.set_yticklabels(row_labels, fontsize=7.5)
        tick_step = 10 if width <= 180 else 20
        ticks = list(range(((p_start + tick_step - 1) // tick_step) * tick_step, p_end + 1, tick_step))
        if p_start not in ticks:
            ticks = [p_start] + ticks
        ax_hm.set_xticks(ticks)
        ax_hm.set_xlabel(f"Residue position ({p_start}–{p_end})")
        ax_hm.set_ylabel("Substitution")

    if im_handle is not None:
        cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.50])
        cbar = fig.colorbar(im_handle, cax=cbar_ax)
        cbar.set_label("Score (Blue = reduced / LoF · White = WT 1.0 · Red = increased / GoF)", fontsize=9.0)

    legend_handles = [
        Patch(facecolor="#CA7682", label="α-helix"),
        Patch(facecolor="#1D7AAB", label="β-sheet"),
        Patch(facecolor=NEUTRAL_GRAY, label="Coil / linker"),
        Patch(facecolor=NEUTRAL_GRAY, edgecolor="#808080", label="Missing"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.91, 0.965),
        ncol=4,
        frameon=True,
        fontsize=8.2,
    )
    fig.suptitle(
        f"{gene} — Domain-Annotated Variant Effect Map (Blue = LoF, Red = GoF; • = WT)",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )
    res = _save_fig(fig, out_dir / "02_heatmap_domains")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 3. Separate Faceted Class Histograms + ClinVar (>=2*, SpliceAI<=0.2) Dashed Lines
# ---------------------------------------------------------------------------


def plot_class_and_clinvar_histogram(
    clean_df: pd.DataFrame,
    clinvar_stats: dict[str, Any],
    gene: str,
    out_dir: Path,
    *,
    wt_center: float = 1.0,
    syn_thresholds: dict[str, float] | None = None,
    min_stars: int = 1,
) -> dict[str, str]:
    _, plt = _setup_style()

    class_specs = [
        ("synonymous", "Synonymous", "#4B91A6"),
        ("missense", "Missense", "#1D7AAB"),
        ("3nt deletion", "3-nt deletion", "#CA7682"),
        ("nonsense", "Nonsense", "#943744"),
        ("frameshift", "Frameshift", "#671B28"),
    ]
    active_classes = []
    for cat, lbl, col in class_specs:
        vals = pd.to_numeric(
            clean_df.loc[clean_df["variant_category"] == cat, "score_clean"], errors="coerce"
        ).dropna()
        if len(vals) >= 3:
            active_classes.append((cat, lbl, col, vals))

    scores_all = pd.to_numeric(clean_df["score_clean"], errors="coerce").dropna()
    x_lo = max(0.0, float(np.percentile(scores_all, 0.5)) - 0.05) if len(scores_all) else 0.0
    x_hi = min(3.0, float(np.percentile(scores_all, 99.5)) + 0.12) if len(scores_all) else 2.2
    bins = np.linspace(x_lo, x_hi, 52)

    # SpliceAI-filtered ClinVar >=min_stars missense variants
    mis = clean_df[clean_df["variant_category"] == "missense"].copy()
    pass_sa = mis["clinvar_pass_spliceai"].fillna(True) if "clinvar_pass_spliceai" in mis.columns else pd.Series(True, index=mis.index)
    cv_hi = mis[(mis["clinvar_stars"].fillna(-1) >= min_stars) & pass_sa]
    plp_df = cv_hi[cv_hi["clinvar_class"] == "P/LP"].dropna(subset=["score_clean"]).sort_values("score_clean")
    blb_df = cv_hi[cv_hi["clinvar_class"] == "B/LB"].dropna(subset=["score_clean"]).sort_values("score_clean")

    n_cls = len(active_classes)
    fig = plt.figure(figsize=(12.0, 1.38 * n_cls + 6.6))
    outer_gs = fig.add_gridspec(3, 1, height_ratios=[1.02 * n_cls + 0.50, 1.85, 2.55], hspace=0.26)
    top_heights = [1.55 if cat == "missense" else 0.95 for cat, _, _, _ in active_classes]
    top_gs = outer_gs[0].subgridspec(n_cls, 1, height_ratios=top_heights, hspace=0.14)
    bot_gs = outer_gs[2].subgridspec(1, 2, width_ratios=[1.0, 1.18], wspace=0.30)

    axes = []
    for idx in range(n_cls):
        ax = fig.add_subplot(top_gs[idx, 0], sharex=axes[0] if axes else None)
        if idx < n_cls - 1:
            plt.setp(ax.get_xticklabels(), visible=False)
        axes.append(ax)
    ax_bot = fig.add_subplot(outer_gs[1], sharex=axes[0] if axes else None)
    ax_roc = fig.add_subplot(bot_gs[0, 0])
    ax_op = fig.add_subplot(bot_gs[0, 1])

    lo_c = syn_thresholds["lower_cutoff"] if syn_thresholds else None
    hi_c = syn_thresholds["upper_cutoff"] if syn_thresholds else None

    for idx, (cat, lbl, col, vals) in enumerate(active_classes):
        ax = axes[idx]
        if lo_c is not None and hi_c is not None:
            ax.axvspan(lo_c, hi_c, color=NEUTRAL_GRAY, alpha=0.35, zorder=0)
            ax.axvline(lo_c, color="#4B91A6", ls="--", lw=0.85, alpha=0.8)
            ax.axvline(hi_c, color="#4B91A6", ls="--", lw=0.85, alpha=0.8)
        ax.axvline(wt_center, color="#0f172a", ls=":", lw=1.0)

        ax.hist(
            np.clip(vals, x_lo, x_hi),
            bins=bins,
            density=True,
            color=col,
            alpha=0.58,
            edgecolor=col,
            lw=0.6,
        )
        ax.text(
            0.012,
            0.86,
            f"{lbl}  (n = {len(vals):,}, median = {vals.median():.2f})",
            transform=ax.transAxes,
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NEUTRAL_GRAY, alpha=0.92),
        )
        ax.set_ylabel("Density", fontsize=8.2)

        # Overlay ClinVar >=min_stars P/LP and B/LB missense variants as dashed lines on the Missense panel
        if cat == "missense":
            ymax = ax.get_ylim()[1]
            ax.set_ylim(0, ymax * 1.44)
            # Draw all B/LB lines (B=#1D7AAB, LB=#63A1C4)
            for r in blb_df.itertuples(index=False):
                xv = float(np.clip(r.score_clean, x_lo, x_hi))
                lcol = _clinvar_exact_color(r, "B/LB")
                ax.axvline(xv, color=lcol, ls="--", lw=1.05 if len(blb_df) > 10 else 1.35, alpha=0.62 if len(blb_df) > 10 else 0.90, zorder=3)
            # Draw all P/LP lines (P=#CA7682, LP=#E6B1B8) and label P/LP variants cleanly
            plp_lines = [
                (float(np.clip(r.score_clean, x_lo, x_hi)), str(r.variant), _clinvar_exact_color(r, "P/LP"))
                for r in plp_df.itertuples(index=False)
            ]
            plp_lines.sort(key=lambda t: t[0])
            tier_last_x = [-1e9, -1e9, -1e9]
            min_dx = (x_hi - x_lo) * 0.085
            for xv, vname, lcol in plp_lines:
                ax.axvline(xv, color=lcol, ls="--", lw=1.50, alpha=0.95, zorder=5)
                if len(plp_lines) <= 14:
                    chosen_t = 0
                    for t_i in range(3):
                        if xv - tier_last_x[t_i] >= min_dx:
                            chosen_t = t_i
                            break
                    else:
                        chosen_t = int(np.argmin(tier_last_x))
                    tier_last_x[chosen_t] = xv
                    y_lbl = ymax * (1.28 - 0.13 * chosen_t)
                    ha_align = "right" if xv >= x_hi - (x_hi - x_lo) * 0.03 else ("left" if xv <= x_lo + (x_hi - x_lo) * 0.03 else "center")
                    x_txt = (xv - (x_hi - x_lo) * 0.01) if ha_align == "right" else ((xv + (x_hi - x_lo) * 0.01) if ha_align == "left" else xv)
                    ax.text(
                        x_txt,
                        y_lbl,
                        vname,
                        ha=ha_align,
                        va="bottom",
                        fontsize=7.2,
                        fontweight="bold",
                        color="#7F2936" if lcol == "#E6B1B8" else lcol,
                        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82),
                        zorder=6,
                    )
            from matplotlib.lines import Line2D

            handles = []
            if len(plp_df):
                n_p = int((plp_df["clinvar_sig_exact"].isin(["Pathogenic", "Pathogenic/Likely pathogenic"])).sum()) if "clinvar_sig_exact" in plp_df.columns else len(plp_df)
                n_lp = int((plp_df["clinvar_sig_exact"] == "Likely pathogenic").sum()) if "clinvar_sig_exact" in plp_df.columns else 0
                if n_p:
                    handles.append(Line2D([0], [0], color=CLINVAR_COLORS["P"], ls="--", lw=1.6, label=f"ClinVar ≥{min_stars}★ Pathogenic / P/LP (n={n_p})"))
                if n_lp:
                    handles.append(Line2D([0], [0], color=CLINVAR_COLORS["LP"], ls="--", lw=1.6, label=f"ClinVar ≥{min_stars}★ Likely pathogenic (n={n_lp})"))
            if len(blb_df):
                n_b = int((blb_df["clinvar_sig_exact"].isin(["Benign", "Benign/Likely benign"])).sum()) if "clinvar_sig_exact" in blb_df.columns else len(blb_df)
                n_lb = int((blb_df["clinvar_sig_exact"] == "Likely benign").sum()) if "clinvar_sig_exact" in blb_df.columns else 0
                if n_b:
                    handles.append(Line2D([0], [0], color=CLINVAR_COLORS["B"], ls="--", lw=1.6, label=f"ClinVar ≥{min_stars}★ Benign / B/LB (n={n_b})"))
                if n_lb:
                    handles.append(Line2D([0], [0], color=CLINVAR_COLORS["LB"], ls="--", lw=1.6, label=f"ClinVar ≥{min_stars}★ Likely benign (n={n_lb})"))
            if handles:
                ax.legend(handles=handles, loc="center right", frameon=True, fontsize=7.4)

    # Bottom-left panel: ClinVar >=min_stars strip + boxplot (each dot colored by exact P/LP/B/LB/VUS; mixed boxes P=#CA7682, B=#1D7AAB)
    if lo_c is not None and hi_c is not None:
        ax_bot.axvspan(lo_c, hi_c, color=NEUTRAL_GRAY, alpha=0.35, zorder=0)
        ax_bot.axvline(lo_c, color="#4B91A6", ls="--", lw=0.85, alpha=0.8)
        ax_bot.axvline(hi_c, color="#4B91A6", ls="--", lw=0.85, alpha=0.8)
    ax_bot.axvline(wt_center, color="#0f172a", ls=":", lw=1.0)

    rng = np.random.default_rng(42)
    groups = [
        ("P/LP", f"ClinVar ≥{min_stars}★ P/LP", CLINVAR_COLORS["P/LP"]),
        ("VUS", f"ClinVar ≥{min_stars}★ VUS", CLINVAR_COLORS["VUS"]),
        ("B/LB", f"ClinVar ≥{min_stars}★ B/LB", CLINVAR_COLORS["B/LB"]),
    ]
    y_ticks, y_labels = [], []
    for y_pos, (cls_key, lbl, box_col) in enumerate(groups):
        sub_g = cv_hi[cv_hi["clinvar_class"] == cls_key].dropna(subset=["score_clean"])
        vals = pd.to_numeric(sub_g["score_clean"], errors="coerce").dropna()
        y_ticks.append(y_pos)
        y_labels.append(f"{lbl}\n(n={len(vals)})")
        if len(vals) >= 1:
            jitter = rng.uniform(-0.17, 0.17, size=len(vals))
            dot_cols = [_clinvar_exact_color(r, cls_key) for r in sub_g.itertuples(index=False)]
            ax_bot.scatter(
                np.clip(vals, x_lo, x_hi),
                y_pos + jitter,
                c=dot_cols,
                s=30 if cls_key != "VUS" else 11,
                alpha=0.92 if cls_key != "VUS" else 0.48,
                edgecolors="#334155" if cls_key != "VUS" else "white",
                linewidths=0.35,
                zorder=3,
            )
        if len(vals) >= 3:
            bp = ax_bot.boxplot(
                [np.clip(vals, x_lo, x_hi)],
                positions=[y_pos],
                orientation="horizontal",
                widths=0.45,
                showfliers=False,
                patch_artist=True,
                zorder=2,
            )
            for patch in bp["boxes"]:
                patch.set_facecolor(box_col)
                patch.set_alpha(0.22)
                patch.set_edgecolor(box_col)
            for med in bp["medians"]:
                med.set_color("#0f172a")
                med.set_linewidth(1.5)

    ax_bot.set_yticks(y_ticks)
    ax_bot.set_yticklabels(y_labels)
    ax_bot.set_ylim(-0.6, len(groups) - 0.4)
    ax_bot.set_xlim(x_lo, x_hi)
    ax_bot.set_xlabel("Clean abundance score (shaded gray = synonymous 2.5–97.5% interval)")
    ax_bot.set_title(f"ClinVar ≥{min_stars}★ Missense Score Distributions", fontsize=9.8, fontweight="bold")

    sa_cut = clinvar_stats.get("max_spliceai_cutoff", 0.20)
    lines = [f"Filter: missense, ≥{min_stars}★, SpliceAI ≤ {sa_cut:.2f}"]
    if clinvar_stats.get("mwu_p_plp_vs_blb") is not None:
        lines.append(f"MWU p (P/LP vs B/LB): {clinvar_stats['mwu_p_plp_vs_blb']:.2e}")
    if clinvar_stats.get("oddspath_pathogenic") is not None:
        lines.append(f"OddsPath (Path): {clinvar_stats['oddspath_pathogenic']:.2f}")
    if clinvar_stats.get("effect_direction") == "high" and clinvar_stats.get("vus_high_fraction") is not None:
        lines.append(f"VUS scoring high: {100*clinvar_stats['vus_high_fraction']:.1f}%")
    elif clinvar_stats.get("vus_low_fraction") is not None:
        lines.append(f"VUS scoring low: {100*clinvar_stats['vus_low_fraction']:.1f}%")
    ax_bot.text(
        0.985,
        0.95,
        "\n".join(lines),
        transform=ax_bot.transAxes,
        ha="right",
        va="top",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=NEUTRAL_GRAY, alpha=0.92),
    )

    # Bottom-right panel: ROC Curve (ClinVar >=min_stars P/LP vs B/LB)
    from sklearn.metrics import roc_auc_score, roc_curve

    ax_roc.plot([0, 1], [0, 1], color="#A0A0A0", ls="--", lw=1.0, zorder=1)
    if len(plp_df) >= 2 and len(blb_df) >= 2:
        ctrl_df = pd.concat([plp_df, blb_df], ignore_index=True)
        y_true = (ctrl_df["clinvar_class"] == "P/LP").astype(int).to_numpy()
        eff_dir = clinvar_stats.get("effect_direction", "low")
        raw_sc = pd.to_numeric(ctrl_df["score_clean"], errors="coerce").to_numpy(dtype=float)
        assay_pred = raw_sc if eff_dir == "high" else -raw_sc
        fpr, tpr, _ = roc_curve(y_true, assay_pred)
        auc_val = float(roc_auc_score(y_true, assay_pred))
        ax_roc.fill_between(fpr, tpr, alpha=0.12, color="#E6B1B8", zorder=2)
        ax_roc.plot(
            fpr,
            tpr,
            color="#CA7682",
            lw=2.3,
            label=f"{gene} assay (AUC = {auc_val:.3f})",
            zorder=4,
        )
        # Mark empirical synonymous threshold operating point if available
        sens_op = clinvar_stats.get("sensitivity_at_syn_cutoff")
        spec_op = clinvar_stats.get("specificity_at_syn_cutoff")
        if sens_op is not None and spec_op is not None:
            cut_lbl = "Syn 97.5% cutoff" if eff_dir == "high" else "Syn 2.5% cutoff"
            ax_roc.scatter(
                [1.0 - float(spec_op)],
                [float(sens_op)],
                s=46,
                color="#7F2936",
                edgecolors="white",
                linewidths=0.9,
                zorder=5,
                label=f"{cut_lbl} (Sens {100*sens_op:.0f}%, Spec {100*spec_op:.0f}%)",
            )
        # Overlay AlphaMissense and REVEL ROC curves on the exact same ClinVar controls when available
        for vep_col, vep_lbl, vep_col_hex, vep_ls in [
            ("am_pathogenicity", "AlphaMissense", "#1D7AAB", "--"),
            ("revel_score", "REVEL", "#4B91A6", ":"),
        ]:
            if vep_col in ctrl_df.columns:
                sub_v = ctrl_df[["clinvar_class", vep_col]].dropna()
                yv = (sub_v["clinvar_class"] == "P/LP").astype(int).to_numpy()
                if int(yv.sum()) >= 2 and int((1 - yv).sum()) >= 2:
                    pv = pd.to_numeric(sub_v[vep_col], errors="coerce").to_numpy(dtype=float)
                    fpr_v, tpr_v, _ = roc_curve(yv, pv)
                    auc_v = float(roc_auc_score(yv, pv))
                    ax_roc.plot(
                        fpr_v,
                        tpr_v,
                        color=vep_col_hex,
                        ls=vep_ls,
                        lw=1.6,
                        alpha=0.9,
                        label=f"{vep_lbl} (AUC = {auc_v:.3f})",
                        zorder=3,
                    )
        ax_roc.legend(loc="lower right", frameon=True, fontsize=7.4)
    else:
        ax_roc.text(
            0.5,
            0.5,
            f"Insufficient ≥{min_stars}★ controls\nfor ROC (P/LP={len(plp_df)}, B/LB={len(blb_df)})",
            ha="center",
            va="center",
            fontsize=8.5,
            color="#475569",
        )
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.04)
    ax_roc.set_xlabel("False Positive Rate (1 − Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_title(
        f"ROC Curve: P/LP (n={len(plp_df)}) vs B/LB (n={len(blb_df)})",
        fontsize=9.8,
        fontweight="bold",
    )
    ax_roc.grid(True, ls=":", lw=0.5, color=NEUTRAL_GRAY, alpha=0.8)

    # Bottom-right panel: Brnich et al. (2019) ACMG/AMP OddsPath in BOTH directions (BS3 Benign <-> PS3 Pathogenic, Low & High cutoffs)
    op_dir = clinvar_stats.get("oddspath_by_direction") or {}
    op_low = op_dir.get("low_tail") or {}
    op_high = op_dir.get("high_tail") or {}
    primary_tail = op_dir.get("primary_tail") or clinvar_stats.get("effect_direction", "low")

    x_min_op, x_max_op = 0.015, 65.0
    ax_op.set_xscale("log")
    ax_op.set_xlim(x_min_op, x_max_op)

    # Shaded Brnich et al. (2019) evidence-strength bands using Fowler Lab blue (BS3) <-> gray (Indet) <-> rose (PS3)
    bands = [
        (x_min_op, 0.053, "#1D7AAB", 0.24, "BS3\nStrong"),
        (0.053, 0.23, "#63A1C4", 0.20, "BS3\nMod."),
        (0.23, 0.48, "#B8DCE8", 0.28, "BS3\nSupp."),
        (0.48, 2.08, "#E0E0E0", 0.30, "Indet."),
        (2.08, 4.3, "#F0D0D5", 0.36, "PS3\nSupp."),
        (4.3, 18.7, "#CA7682", 0.24, "PS3\nMod."),
        (18.7, x_max_op, "#7F2936", 0.22, "PS3\nStrong"),
    ]
    for b_lo, b_hi, b_col, b_alpha, b_lbl in bands:
        ax_op.axvspan(b_lo, b_hi, color=b_col, alpha=b_alpha, zorder=0)
        b_mid = float(np.sqrt(b_lo * b_hi))
        ax_op.text(
            b_mid,
            4.55,
            b_lbl,
            ha="center",
            va="top",
            fontsize=6.5,
            fontweight="bold",
            color="#334155",
            zorder=2,
        )
    for thr in (0.053, 0.23, 0.48, 2.08, 4.3, 18.7):
        ax_op.axvline(thr, color="#94a3b8", ls=":", lw=0.65, alpha=0.8, zorder=1)
    ax_op.axvline(1.0, color="#0f172a", ls="-", lw=1.05, alpha=0.85, zorder=2)

    low_cut_str = f"<{op_low['cutoff']:.2f}" if op_low.get("cutoff") is not None else "<2.5%"
    hi_cut_str = f">{op_high['cutoff']:.2f}" if op_high.get("cutoff") is not None else ">97.5%"
    hi_star = " ★" if primary_tail == "high" else ""
    lo_star = " ★" if primary_tail == "low" else ""

    op_rows = [
        (3.45, f"High ({hi_cut_str}) Abn{hi_star}", op_high.get("oddspath_ps3"), op_high.get("ps3_strength", "N/A"), False, primary_tail == "high"),
        (2.55, f"High ({hi_cut_str}) Norm{hi_star}", op_high.get("oddspath_bs3"), op_high.get("bs3_strength", "N/A"), True, primary_tail == "high"),
        (1.30, f"Low ({low_cut_str}) Abn{lo_star}", op_low.get("oddspath_ps3"), op_low.get("ps3_strength", "N/A"), False, primary_tail == "low"),
        (0.40, f"Low ({low_cut_str}) Norm{lo_star}", op_low.get("oddspath_bs3"), op_low.get("bs3_strength", "N/A"), True, primary_tail == "low"),
    ]
    ax_op.axhline(1.925, color="#cbd5e1", ls="--", lw=0.8, zorder=1)

    has_any_op = any(
        (r[2] is not None and np.isfinite(r[2]) and r[2] > 0) for r in op_rows
    )
    if not has_any_op:
        ax_op.text(
            1.0,
            1.95,
            f"Insufficient ≥{min_stars}★ ClinVar controls\n(P/LP={len(plp_df)}, B/LB={len(blb_df)}) for OddsPath calibration",
            ha="center",
            va="center",
            fontsize=8.1,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=NEUTRAL_GRAY, alpha=0.94),
            zorder=5,
        )
    else:
        for y_r, r_lbl, op_val, str_lbl, is_ben, is_prim in op_rows:
            if op_val is None or not np.isfinite(op_val) or op_val <= 0:
                ax_op.text(
                    1.0,
                    y_r,
                    "N/A (0 controls)",
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    color="#64748b",
                    style="italic",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
                    zorder=4,
                )
                continue
            x_plot = float(np.clip(op_val, x_min_op * 1.15, x_max_op * 0.85))
            if (not is_ben) and op_val > 2.08:
                col_m = "#943744" if op_val > 18.7 else ("#CA7682" if op_val > 4.3 else "#D68F99")
            elif is_ben and op_val < 0.48:
                col_m = "#176082" if op_val < 0.053 else ("#1D7AAB" if op_val < 0.23 else "#63A1C4")
            else:
                col_m = "#808080"
            lw_seg = 2.6 if is_prim else 1.5
            sz_pt = 64 if is_prim else 40
            ax_op.plot([1.0, x_plot], [y_r, y_r], color=col_m, lw=lw_seg, alpha=0.92 if is_prim else 0.65, zorder=3)
            ax_op.scatter(
                [x_plot],
                [y_r],
                s=sz_pt,
                color=col_m,
                edgecolors="#0f172a" if is_prim else "white",
                linewidths=0.9,
                zorder=4,
            )
            short_str = str_lbl.replace("PS3_", "").replace("BS3_", "").replace("Indeterminate", "Indet.")
            val_txt = f"{op_val:.2f} ({short_str})"
            if x_plot >= 1.0:
                ha_t, x_t = ("right", x_plot * 0.78) if x_plot > 14.0 else ("left", x_plot * 1.18)
            else:
                ha_t, x_t = ("left", x_plot * 1.25) if x_plot < 0.06 else ("right", x_plot * 0.84)
            ax_op.text(
                x_t,
                y_r,
                val_txt,
                ha=ha_t,
                va="center",
                fontsize=7.1,
                fontweight="bold" if is_prim else "normal",
                color="#0f172a" if is_prim else "#475569",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
                zorder=5,
            )

    ax_op.set_yticks([r[0] for r in op_rows])
    ax_op.set_yticklabels([r[1] for r in op_rows], fontsize=7.6)
    ax_op.set_ylim(-0.20, 4.75)
    ax_op.set_xticks([0.053, 0.23, 0.48, 1.0, 2.08, 4.3, 18.7])
    ax_op.set_xticklabels(["0.05", "0.23", "0.48", "1", "2.1", "4.3", "18.7"], fontsize=7.3)
    ax_op.minorticks_off()
    ax_op.set_xlabel("OddsPath (log scale; ← BS3 Benign | PS3 Pathogenic →)")
    ax_op.set_title("ACMG/AMP OddsPath (Both Directions; ★ = Primary)", fontsize=9.6, fontweight="bold")

    fig.suptitle(
        f"{gene} — Assay Distributions, ClinVar ≥{min_stars}★ Controls, ROC Curve & OddsPath (SpliceAI ≤ {sa_cut:.2f})",
        fontsize=12.0,
        fontweight="bold",
        y=0.994,
    )
    res = _save_fig(fig, out_dir / "03_class_clinvar_histogram")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 4. gnomAD Human Population Variants (Strictly >=min_stars & SpliceAI-filtered ClinVar overlay!)
# ---------------------------------------------------------------------------


def plot_gnomad_variants(
    clean_df: pd.DataFrame,
    gnomad_stats: dict[str, Any],
    gene: str,
    out_dir: Path,
    *,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    min_stars: int = 1,
) -> dict[str, str]:
    _, plt = _setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"wspace": 0.28})

    mis = clean_df[clean_df["variant_category"] == "missense"].copy()
    mis["gnomad_af"] = pd.to_numeric(mis.get("gnomad_af"), errors="coerce").fillna(0.0)
    obs = mis[mis["gnomad_af"] > 0].copy()

    if not obs.empty:
        log_af = np.log10(obs["gnomad_af"].to_numpy(dtype=float))
        sc = obs["score_clean"].to_numpy(dtype=float)
        stars = pd.to_numeric(obs.get("clinvar_stars"), errors="coerce").fillna(-1)
        pass_sa = obs["clinvar_pass_spliceai"].fillna(True) if "clinvar_pass_spliceai" in obs.columns else pd.Series(True, index=obs.index)
        cv = obs.get("clinvar_class", pd.Series("", index=obs.index)).fillna("")
        is_hi_plp = (cv == "P/LP") & (stars >= min_stars) & pass_sa
        is_hi_blb = (cv == "B/LB") & (stars >= min_stars) & pass_sa
        bg_mask = ~(is_hi_plp | is_hi_blb)

        ax1.scatter(log_af[bg_mask], sc[bg_mask], s=14, alpha=0.45, color=SILVER_GRAY, label=f"gnomAD missense (n={int(bg_mask.sum())})")
        if is_hi_blb.any():
            blb_cols = [_clinvar_exact_color(r, "B/LB") for r in obs[is_hi_blb].itertuples(index=False)]
            ax1.scatter(
                log_af[is_hi_blb],
                sc[is_hi_blb],
                s=36,
                alpha=0.92,
                c=blb_cols,
                edgecolors="#176082",
                linewidths=0.45,
                label=f"ClinVar ≥{min_stars}★ B/LB (n={int(is_hi_blb.sum())})",
                zorder=4,
            )
        if is_hi_plp.any():
            plp_cols = [_clinvar_exact_color(r, "P/LP") for r in obs[is_hi_plp].itertuples(index=False)]
            ax1.scatter(
                log_af[is_hi_plp],
                sc[is_hi_plp],
                s=46,
                alpha=0.95,
                c=plp_cols,
                edgecolors="#520F1C",
                linewidths=0.55,
                label=f"ClinVar ≥{min_stars}★ P/LP (n={int(is_hi_plp.sum())})",
                zorder=5,
            )
            if int(is_hi_plp.sum()) <= 8:
                for r in obs[is_hi_plp].itertuples(index=False):
                    ax1.text(np.log10(r.gnomad_af) + 0.08, r.score_clean + 0.04, str(r.variant), fontsize=7.3, color="#943744", fontweight="bold")
        ax1.axhline(1.0, color="#0f172a", ls=":", lw=1.0)
        if low_cutoff is not None:
            ax1.axhline(low_cutoff, color="#1D7AAB", ls="--", lw=0.9, alpha=0.75, label=f"Syn 2.5% ({low_cutoff:.2f})")
        if high_cutoff is not None:
            ax1.axhline(high_cutoff, color="#CA7682", ls="--", lw=0.9, alpha=0.75, label=f"Syn 97.5% ({high_cutoff:.2f})")
        rho = gnomad_stats.get("spearman_score_vs_log10_af")
        if rho is not None:
            ax1.text(
                0.03,
                0.96,
                f"n = {len(obs):,} observed\nSpearman ρ = {rho:.3f}",
                transform=ax1.transAxes,
                va="top",
                fontsize=8.4,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=NEUTRAL_GRAY, alpha=0.92),
            )
        ax1.legend(loc="upper right", frameon=True, fontsize=7.5)
    else:
        ax1.text(0.5, 0.5, "No gnomAD missense variants matched", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_xlabel("log10(gnomAD v4 allele frequency)")
    ax1.set_ylabel("Clean abundance score")
    ax1.set_title(f"{gene} — Score vs. gnomAD Allele Frequency")

    tier_order = [
        ("Absent", mis["gnomad_af"] <= 0),
        ("Ultra-rare\n(<1e-5)", (mis["gnomad_af"] > 0) & (mis["gnomad_af"] < 1e-5)),
        ("Rare\n(1e-5–1e-4)", (mis["gnomad_af"] >= 1e-5) & (mis["gnomad_af"] < 1e-4)),
        ("Low-freq\n(1e-4–1e-3)", (mis["gnomad_af"] >= 1e-4) & (mis["gnomad_af"] < 1e-3)),
        ("Common\n(≥1e-3)", mis["gnomad_af"] >= 1e-3),
    ]
    data_list, labels_list = [], []
    for lbl, mask in tier_order:
        vals = mis.loc[mask, "score_clean"].dropna().to_numpy(dtype=float)
        if len(vals) > 0:
            data_list.append(vals)
            labels_list.append(f"{lbl}\n(n={len(vals):,})")

    if data_list:
        bp = ax2.boxplot(data_list, tick_labels=labels_list, showfliers=False, patch_artist=True, widths=0.55)
        palette = [NEUTRAL_GRAY, "#B8DCE8", "#7AB5D1", "#63A1C4", "#1D7AAB"]
        for patch, col in zip(bp["boxes"], palette):
            patch.set_facecolor(col)
            patch.set_alpha(0.65)
        for med in bp["medians"]:
            med.set_color("#0f172a")
            med.set_linewidth(1.5)
        ax2.axhline(1.0, color="#0f172a", ls=":", lw=1.0)
        if low_cutoff is not None:
            ax2.axhline(low_cutoff, color="#1D7AAB", ls="--", lw=0.9, alpha=0.75)
        if high_cutoff is not None:
            ax2.axhline(high_cutoff, color="#CA7682", ls="--", lw=0.9, alpha=0.75)

    c = gnomad_stats.get("constraint") or {}
    c_lines = []
    if c.get("pLI") is not None:
        c_lines.append(f"pLI = {float(c['pLI']):.2f}")
    if c.get("oe_lof_upper") is not None:
        c_lines.append(f"LOEUF = {float(c['oe_lof_upper']):.2f}")
    if c.get("mis_z") is not None:
        c_lines.append(f"mis Z = {float(c['mis_z']):.2f}")
    if c_lines:
        ax2.text(
            0.97,
            0.04,
            "gnomAD constraint:\n" + " · ".join(c_lines),
            transform=ax2.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.92),
        )
    ax2.set_ylabel("Clean abundance score")
    ax2.set_title(f"{gene} — Score by Population Frequency Tier")

    fig.suptitle(f"{gene} — Human Population Variation (gnomAD v4, ClinVar ≥{min_stars}★ Overlay)", fontsize=12.4, fontweight="bold", y=1.01)
    res = _save_fig(fig, out_dir / "04_gnomad_human_variants")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 5. Variant Effect Predictors (AlphaMissense & REVEL)
# ---------------------------------------------------------------------------


def plot_vep_predictors(
    clean_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    vep_stats: dict[str, Any],
    domains: list[dict[str, Any]],
    gene: str,
    out_dir: Path,
    *,
    low_cutoff: float | None = None,
) -> dict[str, str]:
    _, plt = _setup_style()
    fig = plt.figure(figsize=(13.2, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.95], hspace=0.36, wspace=0.26)
    mis = clean_df[clean_df["variant_category"] == "missense"].copy()
    cut = low_cutoff if low_cutoff is not None else vep_stats.get("score_low_cutoff_used", 0.75)

    for idx, (col, title, thresh, key) in enumerate(
        [
            ("am_pathogenicity", "AlphaMissense Pathogenicity (all 19×L)", 0.564, "alphamissense"),
            ("revel_score", "REVEL Score (SNV-accessible missense)", 0.75, "revel"),
        ]
    ):
        ax = fig.add_subplot(gs[0, idx])
        sub = mis[["score_clean", col]].dropna()
        st = vep_stats.get(key) or {}
        if len(sub) >= 10:
            x_max_v = min(3.2, float(np.percentile(sub["score_clean"], 99.5)) + 0.05)
            x = np.clip(sub["score_clean"].to_numpy(dtype=float), 0.0, x_max_v)
            y = sub[col].to_numpy(dtype=float)
            from matplotlib.colors import LinearSegmentedColormap

            fowler_blues = LinearSegmentedColormap.from_list(
                "fowler_blues",
                ["#F9FCFE", "#D0E8F0", "#99C8DC", "#63A1C4", "#1D7AAB", "#176082"],
                N=256,
            )
            hb = ax.hexbin(x, y, gridsize=34, cmap=fowler_blues, mincnt=1, bins="log")
            fig.colorbar(hb, ax=ax, label="log10(count)", pad=0.02, shrink=0.85)
            ax.axvline(cut, color="#1D7AAB", ls="--", lw=1.0, alpha=0.85)
            ax.axhline(thresh, color="#CA7682", ls="--", lw=1.0, alpha=0.85)
            ax.text(
                0.03,
                0.96,
                f"n = {len(sub):,}\nSpearman ρ = {st.get('spearman_rho', float('nan')):.3f}\n"
                f"Pearson r = {st.get('pearson_r', float('nan')):.3f}",
                transform=ax.transAxes,
                va="top",
                fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.92),
            )
        else:
            ax.text(0.5, 0.5, f"Insufficient {key} scores", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Clean abundance score")
        ax.set_ylabel(col.replace("_", " "))
        ax.set_title(title)

    ax_p = fig.add_subplot(gs[1, :])
    dpal = _domain_palette(domains)
    span_lo, span_hi, is_tiled = _detect_assayed_span(pos_df)
    pos_view = pos_df[(pos_df["position"] >= span_lo) & (pos_df["position"] <= span_hi)] if is_tiled else pos_df
    for d in domains:
        ax_p.axvspan(int(d["start"]), int(d["end"]), color=dpal.get(d["name"], "#cbd5e1"), alpha=0.14)

    pos = pos_view["position"].to_numpy()
    m_sc = pos_view["mean_score"].to_numpy(dtype=float)
    m_am = pos_view["mean_am"].to_numpy(dtype=float)

    l1 = ax_p.plot(pos, m_sc, color="#1D7AAB", lw=1.2, label="Positional mean score (left axis)")
    ax_p.axhline(1.0, color="#64748b", ls=":", lw=0.9, alpha=0.7)
    ax_p.set_ylabel("Mean score", color="#176082")
    ax_p.tick_params(axis="y", labelcolor="#176082")
    ax_p.set_xlabel("Residue position")
    if is_tiled:
        ax_p.set_xlim(max(1, span_lo - 3), min(int(pos_df["position"].max()), span_hi + 3))
    else:
        ax_p.set_xlim(1, int(pos_df["position"].max()))

    ax_r = ax_p.twinx()
    l2 = ax_r.plot(pos, m_am, color="#CA7682", lw=1.1, alpha=0.88, label="Positional mean AlphaMissense (right axis)")
    ax_r.axhline(0.564, color="#CA7682", ls="--", lw=0.8, alpha=0.65)
    ax_r.set_ylabel("Mean AlphaMissense", color="#943744")
    ax_r.tick_params(axis="y", labelcolor="#943744")
    ax_r.set_ylim(0, 1.05)
    ax_r.spines["right"].set_visible(True)

    # Highlight high-AM positions that remain WT-like (candidate non-destabilizing / assay-blind functional sites)
    disc = pos_df[(pos_df["mean_am"] >= 0.65) & (pos_df["mean_score"] >= cut + 0.10) & (pos_df["mean_score"] <= 1.35)]
    if not disc.empty:
        ax_r.scatter(
            disc["position"],
            disc["mean_am"],
            color="#671B28",
            s=18,
            zorder=5,
            label=f"High AM + WT-like score (n={len(disc)} pos; candidate orthogonal functional sites)",
        )

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    if not disc.empty:
        h, lb = ax_r.get_legend_handles_labels()
        lines.append(h[-1])
        labels.append(lb[-1])
    ax_p.legend(lines, labels, loc="lower left", frameon=True, fontsize=8)
    ax_p.set_title(f"{gene} — Positional Score vs. AlphaMissense Across Domains")

    fig.suptitle(f"{gene} — Comparison with Variant Effect Predictors (AlphaMissense & REVEL)", fontsize=12.5, fontweight="bold", y=0.99)
    res = _save_fig(fig, out_dir / "05_vep_predictors")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 6. Structure–Function Analysis & Full-Row Shaded 3D Ribbon Projections
# ---------------------------------------------------------------------------


def _make_score_color_fn(pos_df: pd.DataFrame, wt_center: float = 1.0):
    from matplotlib.colors import TwoSlopeNorm

    finite_s = pos_df["mean_score"].dropna()
    vmin = max(0.0, min(0.45, float(np.percentile(finite_s, 3)))) if len(finite_s) else 0.3
    vmax = max(1.45, min(2.35, float(np.percentile(finite_s, 97)))) if len(finite_s) else 1.6
    if vmin >= wt_center:
        vmin = wt_center - 0.5
    if vmax <= wt_center:
        vmax = wt_center + 0.5
    norm = TwoSlopeNorm(vmin=vmin, vcenter=wt_center, vmax=vmax)
    cmap = get_fowler_diverging_cmap(bad_color=NEUTRAL_GRAY)
    score_map = pos_df.set_index("position")["mean_score"].to_dict()

    def _fn(pos: int, _row: Any) -> tuple[float, float, float, float]:
        val = score_map.get(pos, np.nan)
        if val is None or not np.isfinite(val):
            return (0.878, 0.878, 0.878, 1.0)  # #E0E0E0
        return tuple(float(c) for c in cmap(norm(float(val))))

    return _fn, cmap, norm


def plot_structure_function(
    pos_df: pd.DataFrame,
    atom_df: pd.DataFrame | None,
    struct_stats: dict[str, Any],
    gene: str,
    out_dir: Path,
    *,
    wt_center: float = 1.0,
    focus_range: tuple[int, int] | None = None,
) -> dict[str, str]:
    _, plt = _setup_style()
    from matplotlib.cm import ScalarMappable

    fig = plt.figure(figsize=(15.4, 12.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.95, 1.65, 0.85], hspace=0.36)
    row1_gs = gs[0].subgridspec(1, 3, wspace=0.40)
    p = pos_df.dropna(subset=["mean_score"]).copy()

    # Row 1: Burial scatter, structural feature stratification, domain boxplots
    ax1 = fig.add_subplot(row1_gs[0, 0])
    sub_rsa = p.dropna(subset=["rsa", "plddt"])
    if not sub_rsa.empty:
        sc_p = ax1.scatter(
            sub_rsa["rsa"],
            sub_rsa["mean_score"],
            c=sub_rsa["plddt"],
            cmap="viridis",
            vmin=40,
            vmax=100,
            s=16,
            alpha=0.78,
            edgecolors="none",
        )
        fig.colorbar(sc_p, ax=ax1, label="pLDDT", pad=0.02, shrink=0.85)
        ax1.axvline(0.20, color="#1D7AAB", ls="--", lw=1.0, alpha=0.85)
        rho = struct_stats.get("spearman_score_vs_rsa")
        if rho is not None:
            ax1.text(
                0.97,
                0.95,
                f"Spearman ρ = {rho:.3f}",
                transform=ax1.transAxes,
                ha="right",
                va="top",
                fontsize=8.3,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.9),
            )
    ax1.set_xlabel("Relative Solvent Accessibility (RSA)")
    ax1.set_ylabel("Positional mean score")
    ax1.set_title("Burial vs. Score")

    ax2 = fig.add_subplot(row1_gs[0, 1])
    cat_boxes, cat_lbls, cat_cols = [], [], []
    for col_name, val, lbl, c_hex in [
        ("burial_class", "buried", "Buried", "#CA7682"),
        ("burial_class", "exposed", "Exposed", "#63A1C4"),
        ("order_class", "ordered", "Ordered", "#943744"),
        ("order_class", "disordered", "Disord.", SILVER_GRAY),
        ("secondary_structure", "helix", "α-Helix", "#D68F99"),
        ("secondary_structure", "sheet", "β-Sheet", "#1D7AAB"),
        ("secondary_structure", "coil", "Coil", NEUTRAL_GRAY),
    ]:
        if col_name in p.columns:
            vals = p.loc[p[col_name] == val, "mean_score"].dropna().to_numpy(dtype=float)
            if len(vals) >= 3:
                cat_boxes.append(vals)
                cat_lbls.append(f"{lbl}\n(n={len(vals)})")
                cat_cols.append(c_hex)
    if cat_boxes:
        bp = ax2.boxplot(cat_boxes, tick_labels=cat_lbls, showfliers=False, patch_artist=True, widths=0.55)
        for patch, c_hex in zip(bp["boxes"], cat_cols):
            patch.set_facecolor(c_hex)
            patch.set_alpha(0.45)
        for med in bp["medians"]:
            med.set_color("#0f172a")
            med.set_linewidth(1.5)
        ax2.axhline(wt_center, color="#0f172a", ls=":", lw=1.0)
        ax2.tick_params(axis="x", labelsize=7.8, rotation=22)
    ax2.set_ylabel("Positional mean score")
    ax2.set_title("Structural Feature Stratification")

    ax3 = fig.add_subplot(row1_gs[0, 2])
    dom_groups = [(str(d), g["mean_score"].dropna().to_numpy(dtype=float)) for d, g in p.groupby("domain")]
    dom_groups = [(d, v) for d, v in dom_groups if len(v) >= 3]
    if dom_groups:
        dom_groups.sort(key=lambda x: float(np.median(x[1])))
        bp = ax3.boxplot(
            [v for _, v in dom_groups],
            tick_labels=[f"{d[:22]}\n(n={len(v)})" for d, v in dom_groups],
            orientation="horizontal",
            showfliers=False,
            patch_artist=True,
            widths=0.55,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("#63A1C4")
            patch.set_alpha(0.55)
        for med in bp["medians"]:
            med.set_color("#0f172a")
            med.set_linewidth(1.5)
        ax3.axvline(wt_center, color="#0f172a", ls=":", lw=1.0)
    ax3.set_xlabel("Positional mean score")
    ax3.set_title("Tolerance by Protein Domain")

    # Row 2 (FULL DEDICATED ROW): Large shaded 3D RIBBON protein structures (Fowler Lab Blue=LoF / Red=GoF)
    if atom_df is not None and not atom_df.empty:
        color_fn, cmap, norm = _make_score_color_fn(pos_df, wt_center=wt_center)
        sub_row2 = gs[1].subgridspec(1, 2, wspace=0.05)

        ax3d_1 = fig.add_subplot(sub_row2[0, 0], projection="3d")
        ax3d_2 = fig.add_subplot(sub_row2[0, 1], projection="3d")

        if focus_range:
            lbl1 = f"{gene} Ribbon — Focused Domain (aa {focus_range[0]}–{focus_range[1]}, Front)"
            lbl2 = f"{gene} Ribbon — Focused Domain (+90° Rotated)"
            render_ribbon_structure(
                ax3d_1, atom_df, pos_df, color_fn, pos_range=focus_range, min_plddt=None, elev=18, azim=35, title=lbl1
            )
            render_ribbon_structure(
                ax3d_2, atom_df, pos_df, color_fn, pos_range=focus_range, min_plddt=None, elev=18, azim=125, title=lbl2
            )
        else:
            render_ribbon_structure(
                ax3d_1, atom_df, pos_df, color_fn, min_plddt=60.0, elev=20, azim=35, title=f"{gene} 3D Ribbon (Ordered Domains, Front)"
            )
            render_ribbon_structure(
                ax3d_2, atom_df, pos_df, color_fn, min_plddt=60.0, elev=20, azim=125, title=f"{gene} 3D Ribbon (+90° Rotated)"
            )

        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cax = fig.add_axes([0.92, 0.34, 0.014, 0.30])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label("Positional mean score\n(Blue = LoF · Red = GoF)", fontsize=8.8)

    # Row 3: Most-shifted positions (both reduced [Blue] and increased [Red])
    row3_gs = gs[2].subgridspec(1, 2, width_ratios=[1.0, 1.45], wspace=0.34)
    ax_lo = fig.add_subplot(row3_gs[0, 0])
    low_pos = p.sort_values("mean_score").head(10)
    if not low_pos.empty:
        lbls = [f"{r.wt_aa}{int(r.position)} ({'B' if r.burial_class == 'buried' else 'E'})" for r in low_pos.itertuples(index=False)]
        ax_lo.barh(lbls[::-1], low_pos["mean_score"].to_numpy()[::-1], color="#1D7AAB", alpha=0.88)
        ax_lo.axvline(wt_center, color="#0f172a", ls=":", lw=1.0)
        ax_lo.set_xlabel("Mean score")
        ax_lo.set_title("Lowest-Scoring Positions (Blue = LoF)")

    ax_hi = fig.add_subplot(row3_gs[0, 1])
    hi_pos = p.sort_values("mean_score", ascending=False).head(12)
    if not hi_pos.empty:
        lbls = [
            f"{r.wt_aa}{int(r.position)} ({str(r.domain).split()[0]}, {'B' if r.burial_class == 'buried' else 'E'})"
            for r in hi_pos.itertuples(index=False)
        ]
        ax_hi.barh(lbls[::-1], hi_pos["mean_score"].to_numpy()[::-1], color="#CA7682", alpha=0.92)
        ax_hi.axvline(wt_center, color="#0f172a", ls=":", lw=1.0)
        ax_hi.set_xlabel("Mean score")
        ax_hi.set_title("Highest-Scoring Positions (Red = GoF / Elevated Signal)")

    fig.suptitle(f"{gene} — Structure–Function Analysis & 3D Ribbon Projection (Blue = LoF, Red = GoF)", fontsize=13.0, fontweight="bold", y=0.985)
    res = _save_fig(fig, out_dir / "06_structure_function")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 7. Hierarchical Position Clustering (Top Cluster Bar + Dendrogram + n-Many Cluster Ribbons!)
# ---------------------------------------------------------------------------


def plot_position_clustering(
    clustering: ClusteringResult,
    pos_df: pd.DataFrame,
    domains: list[dict[str, Any]],
    gene: str,
    out_dir: Path,
    *,
    atom_df: pd.DataFrame | None = None,
    wt_center: float = 1.0,
    focus_range: tuple[int, int] | None = None,
) -> dict[str, str]:
    matplotlib, plt = _setup_style()
    from matplotlib.colors import ListedColormap, TwoSlopeNorm
    from scipy.cluster.hierarchy import leaves_list

    k = clustering.optimal_k
    cluster_colors = get_cluster_colors(k)
    has_struct = atom_df is not None and not atom_df.empty

    fig_h = 14.5 if has_struct else 10.2
    fig = plt.figure(figsize=(15.5, fig_h))
    if has_struct:
        outer = fig.add_gridspec(3, 1, height_ratios=[1.30, 1.05, 1.25], hspace=0.34)
    else:
        outer = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.10], hspace=0.34)

    # ---------------- ROW 1: Cluster Annotation Bar ON TOP + Hierarchical Clustered Position x 20-AA Heatmap ----------------
    row1 = outer[0].subgridspec(2, 1, height_ratios=[0.20, 1.65], hspace=0.04)

    assign = clustering.position_assignments.set_index("position")
    raw_mat = clustering.profile_matrix

    # Order positions cleanly by cluster_id (C1..Ck), and within each cluster by dendrogram leaf order!
    leaf_order = leaves_list(clustering.linkage_matrix)
    leaf_pos = raw_mat.index.to_numpy(dtype=int)[leaf_order]
    ordered_pos: list[int] = []
    ordered_cid: list[int] = []
    for cid in range(1, k + 1):
        c_pos = [p for p in leaf_pos if int(assign.loc[p, "cluster_id"]) == cid]
        ordered_pos.extend(c_pos)
        ordered_cid.extend([cid] * len(c_pos))

    ordered_mat = raw_mat.loc[ordered_pos].to_numpy(dtype=float).T  # (20, N_pos)
    finite_v = ordered_mat[np.isfinite(ordered_mat)]
    vmin = max(0.0, min(0.40, float(np.percentile(finite_v, 2)))) if len(finite_v) else 0.3
    vmax = max(1.45, min(2.35, float(np.percentile(finite_v, 98)))) if len(finite_v) else 1.6
    if vmin >= wt_center:
        vmin = wt_center - 0.5
    if vmax <= wt_center:
        vmax = wt_center + 0.5
    norm = TwoSlopeNorm(vmin=vmin, vcenter=wt_center, vmax=vmax)
    hm_cmap = get_fowler_diverging_cmap(bad_color=NEUTRAL_GRAY)

    # Top cluster annotation bar (unique color per cluster annotated right on top!)
    ax_bar = fig.add_subplot(row1[0])
    c_arr = np.array(ordered_cid, dtype=int)[None, :] - 1
    bar_cmap = ListedColormap(cluster_colors)
    ax_bar.imshow(c_arr, aspect="auto", cmap=bar_cmap, vmin=0, vmax=k - 1, interpolation="nearest")
    # Draw crisp white dividers and centered cluster ID labels on top bar
    cursor = 0
    for s in clustering.cluster_summaries:
        cnt = s.n_positions
        if cnt > 0:
            mid = cursor + cnt / 2.0 - 0.5
            ax_bar.text(
                mid,
                0.0,
                f"C{s.cluster_id} (n={cnt})" if cnt >= 24 else f"C{s.cluster_id}",
                ha="center",
                va="center",
                color="white",
                fontsize=8.2,
                fontweight="bold",
            )
            if cursor > 0:
                ax_bar.axvline(cursor - 0.5, color="white", lw=1.6)
            cursor += cnt
    ax_bar.set_yticks([])
    ax_bar.set_xticks([])
    ax_bar.set_ylabel("Cluster", rotation=0, ha="right", va="center", fontsize=8.5, fontweight="bold")
    sil_k = clustering.silhouette_by_k.get(k)
    ax_bar.set_title(
        f"Hierarchical Clustering (Ward Linkage, k = {k}, silhouette = {sil_k:.3f}) — Positions Ordered by Cluster",
        fontsize=10.5,
        fontweight="bold",
        pad=6,
    )
    for sp in ax_bar.spines.values():
        sp.set_visible(False)

    # Clustered 20-AA substitution profile heatmap below bar
    ax_hm = fig.add_subplot(row1[1], sharex=ax_bar)
    im_hm = ax_hm.imshow(ordered_mat, aspect="auto", cmap=hm_cmap, norm=norm, interpolation="nearest")
    cursor = 0
    for s in clustering.cluster_summaries[:-1]:
        cursor += s.n_positions
        ax_hm.axvline(cursor - 0.5, color="#0f172a", lw=1.2)
    ax_hm.set_yticks(range(len(AA_ORDER)))
    ax_hm.set_yticklabels(AA_ORDER, fontsize=7.6)
    ax_hm.set_ylabel("Mutant AA")
    ax_hm.set_xlabel(f"Clustered protein positions (N = {len(ordered_pos)} positions with ≥5 missense scored)")
    ax_hm.set_xticks([])

    cax_hm = fig.add_axes([0.92, 0.70, 0.013, 0.22])
    cb_hm = fig.colorbar(im_hm, cax=cax_hm)
    cb_hm.set_label("Score\n(Blue=LoF, Red=GoF)", fontsize=8.2)

    # ---------------- ROW 2: Cluster Mean Profiles + Linear Sequence Distribution ----------------
    row2 = outer[1].subgridspec(1, 2, wspace=0.25)

    ax_prof = fig.add_subplot(row2[0, 0])
    prof_rows = []
    prof_lbls = []
    for s in clustering.cluster_summaries:
        pos_in_c = assign.index[assign["cluster_id"] == s.cluster_id]
        prof_rows.append(raw_mat.loc[pos_in_c].mean(axis=0).to_numpy(dtype=float))
        prof_lbls.append(f"C{s.cluster_id} (n={s.n_positions}): {s.label}")
    prof_arr = np.vstack(prof_rows)
    ax_prof.imshow(prof_arr, aspect="auto", cmap=hm_cmap, norm=norm)
    ax_prof.set_xticks(range(len(AA_ORDER)))
    ax_prof.set_xticklabels(AA_ORDER, fontsize=8.5)
    ax_prof.set_yticks(range(k))
    ax_prof.set_yticklabels(prof_lbls, fontsize=8.2)
    for idx_y, tick_lbl in enumerate(ax_prof.get_yticklabels()):
        tick_lbl.set_color(cluster_colors[idx_y])
        tick_lbl.set_fontweight("bold")
    ax_prof.set_xlabel("Mutant amino acid (biochemical order)")
    ax_prof.set_title("Cluster Mean Substitution Profiles")

    ax_seq = fig.add_subplot(row2[0, 1])
    dpal = _domain_palette(domains)
    for d in domains:
        ax_seq.axvspan(int(d["start"]), int(d["end"]), color=dpal.get(d["name"], "#cbd5e1"), alpha=0.14)
    merged = clustering.position_assignments.merge(pos_df[["position", "mean_score"]], on="position", how="left")
    for s in clustering.cluster_summaries:
        sub = merged[merged["cluster_id"] == s.cluster_id]
        ax_seq.scatter(
            sub["position"],
            sub["mean_score"],
            color=cluster_colors[s.cluster_id - 1],
            s=20,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.25,
            label=f"C{s.cluster_id} (bur={100*(s.frac_buried or 0):.0f}%, AM={s.mean_alphamissense or 0:.2f})",
        )
    ax_seq.axhline(wt_center, color="#0f172a", ls=":", lw=1.0)
    span_lo, span_hi, is_tiled = _detect_assayed_span(pos_df)
    if is_tiled:
        ax_seq.set_xlim(max(1, span_lo - 3), min(int(pos_df["position"].max()), span_hi + 3))
    else:
        ax_seq.set_xlim(1, int(pos_df["position"].max()))
    ax_seq.set_xlabel("Residue position")
    ax_seq.set_ylabel("Positional mean score")
    ax_seq.set_title("Linear Sequence Map of Position Clusters")
    ax_seq.legend(loc="upper left", frameon=True, fontsize=7.5)

    # ---------------- ROW 3: n-Many Individual 3D Ribbon Structures (One per Cluster!) ----------------
    if has_struct:
        row3 = outer[2].subgridspec(1, k, wspace=0.04)
        from matplotlib.colors import to_rgba

        for s in clustering.cluster_summaries:
            cid = s.cluster_id
            ax3d = fig.add_subplot(row3[0, cid - 1], projection="3d")
            c_positions = set(assign.index[assign["cluster_id"] == cid].astype(int))
            hi_rgba = to_rgba(cluster_colors[cid - 1], alpha=1.0)
            bg_rgba = (0.86, 0.88, 0.91, 0.42)

            def _make_c_fn(pos_set: set[int], fg: tuple[float, ...], bg: tuple[float, ...]):
                def _fn(pos: int, _row: Any):
                    return fg if pos in pos_set else bg
                return _fn

            # Choose best zoom range for this cluster (if >=70% of cluster sits inside focus_range, zoom to focus_range!)
            use_range = None
            if focus_range and c_positions:
                in_focus = sum(1 for p in c_positions if focus_range[0] <= p <= focus_range[1])
                if in_focus / len(c_positions) >= 0.65:
                    use_range = focus_range

            import textwrap

            wrapped_lbl = "\n".join(textwrap.wrap(s.label, width=22))
            render_ribbon_structure(
                ax3d,
                atom_df,
                pos_df,
                _make_c_fn(c_positions, hi_rgba, bg_rgba),
                pos_range=use_range,
                min_plddt=None if use_range else 60.0,
                elev=18,
                azim=40,
                title=f"C{cid} (n={s.n_positions})\n{wrapped_lbl}",
            )
            ax3d.title.set_color(cluster_colors[cid - 1])
            ax3d.title.set_fontsize(8.6)

    fig.suptitle(
        f"{gene} — Hierarchical Position Clustering (Ward Linkage) & Per-Cluster 3D Ribbon Maps",
        fontsize=13.0,
        fontweight="bold",
        y=0.992,
    )
    res = _save_fig(fig, out_dir / "07_position_clustering")
    plt.close(fig)
    return res
