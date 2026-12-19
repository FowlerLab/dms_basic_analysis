"""Publication-grade DMS figures (lazy Matplotlib imports; outputs PNG + SVG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dms_basic_analysis.clustering import AA_ORDER, ClusteringResult
from dms_basic_analysis.qc_filter import FilterAudit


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
    colors = [
        "#2b6cb0",
        "#d97706",
        "#0d9488",
        "#7c3aed",
        "#dc2626",
        "#059669",
        "#db2777",
        "#4f46e5",
    ]
    out: dict[str, str] = {"Unannotated / Linker": "#cbd5e1"}
    for idx, d in enumerate(domains):
        name = str(d.get("name", f"Domain {idx+1}"))
        if name not in out:
            out[name] = colors[idx % len(colors)]
    return out


# ---------------------------------------------------------------------------
# 1. Replicate QC & Coverage Figure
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
    n_pairs = max(1, min(len(pairs), 3))

    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], hspace=0.38, wspace=0.30)

    prefix = audit.score_prefix
    excl_set = set(audit.excluded_replicates)

    for idx in range(n_pairs):
        ax = fig.add_subplot(gs[0, idx])
        if idx < len(pairs):
            r1, r2 = pairs[idx]
            x = pd.to_numeric(raw_df[f"{prefix}_{r1}"], errors="coerce")
            y = pd.to_numeric(raw_df[f"{prefix}_{r2}"], errors="coerce")
            mask = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
            is_excl = (r1 in excl_set) or (r2 in excl_set)
            color = "#dc2626" if is_excl else "#2563eb"
            ax.scatter(x[mask], y[mask], s=5, alpha=0.22, color=color, edgecolors="none", rasterized=True)
            lo = min(float(np.nanpercentile(x[mask], 1)), float(np.nanpercentile(y[mask], 1)), 0.2)
            hi = max(float(np.nanpercentile(x[mask], 99)), float(np.nanpercentile(y[mask], 99)), 1.6)
            ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color="#475569", alpha=0.7)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            key = f"rep{r1}_vs_rep{r2}"
            r_val = audit.pairwise_pearson.get(key, float("nan"))
            rho_val = audit.pairwise_spearman.get(key, float("nan"))
            tag = " [EXCLUDED]" if is_excl else " [KEPT]"
            ax.set_title(f"Rep {r1} vs Rep {r2}{tag}", color="#b91c1c" if is_excl else "#0f172a")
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

    # Bottom-left + center: Positional coverage across protein length
    ax_cov = fig.add_subplot(gs[1, :2])
    dpal = _domain_palette(domains)
    for d in domains:
        ax_cov.axvspan(int(d["start"]), int(d["end"]), color=dpal.get(d["name"], "#94a3b8"), alpha=0.14)
    pct_cov = 100.0 * pos_df["n_missense"].to_numpy(dtype=float) / 19.0
    ax_cov.fill_between(pos_df["position"], 0, pct_cov, color="#0d9488", alpha=0.35)
    ax_cov.plot(pos_df["position"], pct_cov, color="#0f766e", lw=0.9)
    mean_cov = float(np.mean(pct_cov))
    ax_cov.axhline(mean_cov, color="#334155", ls="--", lw=1.0, label=f"Mean coverage: {mean_cov:.1f}%")
    ax_cov.set_xlim(1, int(pos_df["position"].max()))
    ax_cov.set_ylim(0, 105)
    ax_cov.set_xlabel("Residue position")
    ax_cov.set_ylabel("Missense coverage (% of 19)")
    ax_cov.set_title(f"{gene} Positional Missense Coverage (Post-Filter)")
    ax_cov.legend(loc="upper right", frameon=True)

    # Bottom-right: Barcode support distribution (clean)
    ax_bc = fig.add_subplot(gs[1, 2])
    if "mean_quant_barcodes_clean" in clean_df.columns:
        bcs = pd.to_numeric(clean_df["mean_quant_barcodes_clean"], errors="coerce").dropna()
        cap = float(np.percentile(bcs, 98)) if len(bcs) else 30.0
        ax_bc.hist(np.clip(bcs, 0, cap), bins=30, color="#3b82f6", alpha=0.8, edgecolor="white", lw=0.4)
        ax_bc.axvline(float(bcs.median()), color="#1e293b", ls="--", lw=1.1, label=f"Median = {bcs.median():.1f}")
        ax_bc.set_xlabel("Mean quantified barcodes / variant (kept reps)")
        ax_bc.set_ylabel("Variants")
        ax_bc.set_title("Barcode Support (Post-Filter)")
        ax_bc.legend(frameon=True)
    else:
        vc = clean_df["variant_category"].value_counts()
        ax_bc.barh(vc.index.astype(str), vc.values, color="#3b82f6")
        ax_bc.set_xlabel("Variants")
        ax_bc.set_title("Scored Variants by Class")

    fig.suptitle(f"{gene} — Data Quality & Replicate Filtering", fontsize=12.5, fontweight="bold", y=0.99)
    res = _save_fig(fig, out_dir / "01_qc_replicates")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 2. Domain-Annotated DMS Heatmap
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
    vmax = max(1.45, min(2.2, float(np.percentile(finite_vals, 98)))) if len(finite_vals) else 1.6
    if vmin >= wt_center:
        vmin = wt_center - 0.5
    if vmax <= wt_center:
        vmax = wt_center + 0.5

    cmap = matplotlib.colormaps["RdBu"].with_extremes(bad="#f1f5f9")
    norm = TwoSlopeNorm(vmin=vmin, vcenter=wt_center, vmax=vmax)

    # Split into balanced horizontal panels (~160-170 aa per panel)
    n_panels = max(1, int(np.ceil(prot_len / 170.0)))
    chunk = int(np.ceil(prot_len / n_panels))

    fig = plt.figure(figsize=(16.5, 4.35 * n_panels + 1.0))
    outer = fig.add_gridspec(n_panels, 1, hspace=0.40)

    dpal = _domain_palette(domains)
    ss_colors = {"helix": "#ef4444", "sheet": "#2563eb", "coil": "#e2e8f0", "": "#f1f5f9"}
    pos_mean = pos_df.set_index("position")["mean_score"].reindex(range(1, prot_len + 1)).to_numpy(dtype=float)
    pos_ss = pos_df.set_index("position")["secondary_structure"].reindex(range(1, prot_len + 1)).fillna("").to_list()

    im_handle = None
    for pidx in range(n_panels):
        p_start = pidx * chunk + 1
        p_end = min(prot_len, (pidx + 1) * chunk)
        width = p_end - p_start + 1
        sub_gs = outer[pidx].subgridspec(4, 1, height_ratios=[0.22, 0.14, 0.60, 2.55], hspace=0.06)

        # 1) Domain annotation bar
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

        # 2) Secondary structure strip
        ax_ss = fig.add_subplot(sub_gs[1], sharex=ax_dom)
        ax_ss.set_ylim(0, 1)
        for pos in range(p_start, p_end + 1):
            ax_ss.axvspan(pos - 0.5, pos + 0.5, color=ss_colors.get(pos_ss[pos - 1], "#e2e8f0"), lw=0)
        ax_ss.set_yticks([])
        ax_ss.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
        ax_ss.set_ylabel("2° str.", rotation=0, ha="right", va="center", fontsize=8)
        for sp in ax_ss.spines.values():
            sp.set_visible(False)

        # 3) Positional mean missense score trace
        ax_tr = fig.add_subplot(sub_gs[2], sharex=ax_dom)
        xs = np.arange(p_start, p_end + 1)
        ys = pos_mean[p_start - 1 : p_end]
        ax_tr.axhline(wt_center, color="#64748b", ls=":", lw=0.9)
        if low_cutoff is not None:
            ax_tr.axhline(low_cutoff, color="#dc2626", ls="--", lw=0.8, alpha=0.7)
        ax_tr.plot(xs, ys, color="#0f172a", lw=1.1)
        ax_tr.scatter(xs[np.isfinite(ys)], ys[np.isfinite(ys)], s=7, color="#1e293b", zorder=3)
        ax_tr.set_ylim(max(0.0, vmin - 0.1), min(vmax + 0.15, np.nanmax(pos_mean) + 0.15) if np.any(np.isfinite(pos_mean)) else vmax)
        ax_tr.set_ylabel("Mean\nscore", fontsize=8)
        ax_tr.tick_params(axis="x", labelbottom=False)

        # 4) Main 20-AA (+del/*) substitution heatmap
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
        # Mark WT residues with small dark dots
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

    # Colorbar & legend
    if im_handle is not None:
        cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.50])
        cbar = fig.colorbar(im_handle, cax=cbar_ax)
        cbar.set_label("Abundance score (WT = 1.0)", fontsize=9.5)

    legend_handles = [
        Patch(facecolor="#ef4444", label="α-helix"),
        Patch(facecolor="#2563eb", label="β-sheet"),
        Patch(facecolor="#e2e8f0", label="Coil / linker"),
        Patch(facecolor="#f1f5f9", edgecolor="#94a3b8", label="Missing"),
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
        f"{gene} — Domain-Annotated Variant Effect Map (• = WT amino acid)",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )
    res = _save_fig(fig, out_dir / "02_heatmap_domains")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 3. Variant Effect Histograms + ClinVar (>=2*) Overlay
# ---------------------------------------------------------------------------


def plot_class_and_clinvar_histogram(
    clean_df: pd.DataFrame,
    clinvar_stats: dict[str, Any],
    gene: str,
    out_dir: Path,
    *,
    wt_center: float = 1.0,
    syn_thresholds: dict[str, float] | None = None,
    min_stars: int = 2,
) -> dict[str, str]:
    _, plt = _setup_style()
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0], "hspace": 0.12}
    )

    scores_all = pd.to_numeric(clean_df["score_clean"], errors="coerce").dropna()
    x_lo = max(0.0, float(np.percentile(scores_all, 0.5)) - 0.05) if len(scores_all) else 0.0
    x_hi = min(3.0, float(np.percentile(scores_all, 99.5)) + 0.08) if len(scores_all) else 2.0
    bins = np.linspace(x_lo, x_hi, 52)

    class_specs = [
        ("synonymous", "Synonymous", "#059669", 0.45),
        ("missense", "Missense", "#2563eb", 0.42),
        ("3nt deletion", "3-nt deletion", "#d97706", 0.42),
        ("nonsense", "Nonsense", "#dc2626", 0.45),
        ("frameshift", "Frameshift", "#7c3aed", 0.35),
    ]
    for cat, lbl, col, alpha in class_specs:
        vals = pd.to_numeric(
            clean_df.loc[clean_df["variant_category"] == cat, "score_clean"], errors="coerce"
        ).dropna()
        if len(vals) >= 3:
            ax_top.hist(
                np.clip(vals, x_lo, x_hi),
                bins=bins,
                density=True,
                alpha=alpha,
                color=col,
                edgecolor=col,
                lw=0.7,
                label=f"{lbl} (n={len(vals):,}, med={vals.median():.2f})",
            )

    ax_top.axvline(wt_center, color="#0f172a", ls=":", lw=1.2, label=f"WT ({wt_center:.1f})")
    if syn_thresholds:
        lo_c = syn_thresholds["lower_cutoff"]
        hi_c = syn_thresholds["upper_cutoff"]
        ax_top.axvline(lo_c, color="#059669", ls="--", lw=1.0, label=f"Syn 2.5–97.5% ({lo_c:.2f}–{hi_c:.2f})")
        ax_top.axvline(hi_c, color="#059669", ls="--", lw=1.0)
        ax_bot.axvline(lo_c, color="#059669", ls="--", lw=1.0, alpha=0.8)
        ax_bot.axvline(hi_c, color="#059669", ls="--", lw=1.0, alpha=0.8)
    ax_bot.axvline(wt_center, color="#0f172a", ls=":", lw=1.2)

    ax_top.set_ylabel("Density")
    ax_top.set_title(f"{gene} — Variant Effect Distributions by Class & ClinVar (≥{min_stars}★ Missense)")
    ax_top.legend(loc="upper right", frameon=True)

    # Bottom panel: ClinVar >=min_stars missense strip + boxplot
    mis = clean_df[clean_df["variant_category"] == "missense"].copy()
    cv_hi = mis[mis["clinvar_stars"].fillna(-1) >= min_stars]
    rng = np.random.default_rng(42)
    groups = [
        ("P/LP", f"ClinVar ≥{min_stars}★ P/LP", "#dc2626"),
        ("VUS", f"ClinVar ≥{min_stars}★ VUS", "#94a3b8"),
        ("B/LB", f"ClinVar ≥{min_stars}★ B/LB", "#0d9488"),
    ]
    y_ticks, y_labels = [], []
    for y_pos, (cls_key, lbl, col) in enumerate(groups):
        vals = pd.to_numeric(cv_hi.loc[cv_hi["clinvar_class"] == cls_key, "score_clean"], errors="coerce").dropna()
        y_ticks.append(y_pos)
        y_labels.append(f"{lbl}\n(n={len(vals)})")
        if len(vals) >= 1:
            jitter = rng.uniform(-0.18, 0.18, size=len(vals))
            ax_bot.scatter(
                np.clip(vals, x_lo, x_hi),
                y_pos + jitter,
                color=col,
                s=22 if cls_key != "VUS" else 12,
                alpha=0.82 if cls_key != "VUS" else 0.45,
                edgecolors="white",
                linewidths=0.3,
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
                patch.set_facecolor(col)
                patch.set_alpha(0.18)
                patch.set_edgecolor(col)
            for med in bp["medians"]:
                med.set_color("#0f172a")
                med.set_linewidth(1.5)

    ax_bot.set_yticks(y_ticks)
    ax_bot.set_yticklabels(y_labels)
    ax_bot.set_ylim(-0.6, len(groups) - 0.4)
    ax_bot.set_xlim(x_lo, x_hi)
    ax_bot.set_xlabel("Clean abundance score")

    # Metrics box
    lines = []
    if clinvar_stats.get("auroc_plp_vs_blb") is not None:
        lines.append(f"AUROC (P/LP vs B/LB): {clinvar_stats['auroc_plp_vs_blb']:.3f}")
    elif clinvar_stats.get("auroc_plp_vs_syn") is not None:
        lines.append(f"AUROC (P/LP vs Syn): {clinvar_stats['auroc_plp_vs_syn']:.3f}")
    if clinvar_stats.get("mwu_p_plp_vs_blb") is not None:
        lines.append(f"MWU p: {clinvar_stats['mwu_p_plp_vs_blb']:.2e}")
    if clinvar_stats.get("oddspath_pathogenic") is not None:
        lines.append(f"OddsPath (Path): {clinvar_stats['oddspath_pathogenic']:.2f}")
    if clinvar_stats.get("effect_direction") == "high" and clinvar_stats.get("vus_high_fraction") is not None:
        lines.append(f"VUS scoring high: {100*clinvar_stats['vus_high_fraction']:.1f}%")
    elif clinvar_stats.get("vus_low_fraction") is not None:
        lines.append(f"VUS scoring low: {100*clinvar_stats['vus_low_fraction']:.1f}%")
    if lines:
        ax_bot.text(
            0.985,
            0.95,
            "\n".join(lines),
            transform=ax_bot.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cbd5e1", alpha=0.92),
        )

    res = _save_fig(fig, out_dir / "03_class_clinvar_histogram")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 4. gnomAD Human Population Variants
# ---------------------------------------------------------------------------


def plot_gnomad_variants(
    clean_df: pd.DataFrame,
    gnomad_stats: dict[str, Any],
    gene: str,
    out_dir: Path,
    *,
    low_cutoff: float | None = None,
) -> dict[str, str]:
    _, plt = _setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"wspace": 0.28})

    mis = clean_df[clean_df["variant_category"] == "missense"].copy()
    mis["gnomad_af"] = pd.to_numeric(mis.get("gnomad_af"), errors="coerce").fillna(0.0)
    obs = mis[mis["gnomad_af"] > 0].copy()

    # Panel A: score vs log10(AF)
    if not obs.empty:
        log_af = np.log10(obs["gnomad_af"].to_numpy(dtype=float))
        sc = obs["score_clean"].to_numpy(dtype=float)
        cv = obs.get("clinvar_class", pd.Series("", index=obs.index)).fillna("")
        bg_mask = ~cv.isin(["P/LP", "B/LB"])
        ax1.scatter(log_af[bg_mask], sc[bg_mask], s=14, alpha=0.45, color="#475569", label="Other gnomAD missense")
        if (cv == "B/LB").any():
            ax1.scatter(log_af[cv == "B/LB"], sc[cv == "B/LB"], s=28, alpha=0.9, color="#0d9488", label="ClinVar B/LB", zorder=4)
        if (cv == "P/LP").any():
            ax1.scatter(log_af[cv == "P/LP"], sc[cv == "P/LP"], s=32, alpha=0.9, color="#dc2626", label="ClinVar P/LP", zorder=5)
        ax1.axhline(1.0, color="#0f172a", ls=":", lw=1.0)
        if low_cutoff is not None:
            ax1.axhline(low_cutoff, color="#dc2626", ls="--", lw=1.0, alpha=0.75, label=f"Low cutoff ({low_cutoff:.2f})")
        rho = gnomad_stats.get("spearman_score_vs_log10_af")
        if rho is not None:
            ax1.text(
                0.03,
                0.96,
                f"n = {len(obs):,} observed\nSpearman ρ = {rho:.3f}",
                transform=ax1.transAxes,
                va="top",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.92),
            )
        ax1.legend(loc="lower right", frameon=True)
    else:
        ax1.text(0.5, 0.5, "No gnomAD missense variants matched", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_xlabel("log10(gnomAD v4 allele frequency)")
    ax1.set_ylabel("Clean abundance score")
    ax1.set_title(f"{gene} — Score vs. gnomAD Allele Frequency")

    # Panel B: Score distribution by AF tier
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
        palette = ["#94a3b8", "#60a5fa", "#3b82f6", "#0d9488", "#059669"]
        for patch, col in zip(bp["boxes"], palette):
            patch.set_facecolor(col)
            patch.set_alpha(0.45)
        for med in bp["medians"]:
            med.set_color("#0f172a")
            med.set_linewidth(1.5)
        ax2.axhline(1.0, color="#0f172a", ls=":", lw=1.0)
        if low_cutoff is not None:
            ax2.axhline(low_cutoff, color="#dc2626", ls="--", lw=1.0, alpha=0.75)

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

    fig.suptitle(f"{gene} — Human Population Variation (gnomAD v4)", fontsize=12.5, fontweight="bold", y=1.01)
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
            hb = ax.hexbin(x, y, gridsize=34, cmap="Blues", mincnt=1, bins="log")
            fig.colorbar(hb, ax=ax, label="log10(count)", pad=0.02, shrink=0.85)
            ax.axvline(cut, color="#dc2626", ls="--", lw=1.0, alpha=0.85)
            ax.axhline(thresh, color="#7c3aed", ls="--", lw=1.0, alpha=0.85)
            q = st.get("quadrants") or {}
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
            ax.text(
                0.97,
                0.96,
                f"Pred. path. + WT abund:\n{q.get('discordant_pred_pathogenic_wt_abundance', 0):,}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.8,
                color="#6d28d9",
                bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec="#c4b5fd", alpha=0.9),
            )
        else:
            ax.text(0.5, 0.5, f"Insufficient {key} scores", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Clean abundance score")
        ax.set_ylabel(col.replace("_", " "))
        ax.set_title(title)

    # Bottom spanning panel: positional mean score vs positional mean AlphaMissense (discordance map)
    ax_p = fig.add_subplot(gs[1, :])
    dpal = _domain_palette(domains)
    for d in domains:
        ax_p.axvspan(int(d["start"]), int(d["end"]), color=dpal.get(d["name"], "#cbd5e1"), alpha=0.14)

    pos = pos_df["position"].to_numpy()
    m_sc = pos_df["mean_score"].to_numpy(dtype=float)
    m_am = pos_df["mean_am"].to_numpy(dtype=float)

    l1 = ax_p.plot(pos, m_sc, color="#2563eb", lw=1.2, label="Positional mean abundance score (left axis)")
    ax_p.axhline(cut, color="#2563eb", ls=":", lw=0.9, alpha=0.7)
    ax_p.set_ylabel("Mean abundance score", color="#1d4ed8")
    ax_p.tick_params(axis="y", labelcolor="#1d4ed8")
    ax_p.set_xlabel("Residue position")
    ax_p.set_xlim(1, int(pos_df["position"].max()))

    ax_r = ax_p.twinx()
    l2 = ax_r.plot(pos, m_am, color="#dc2626", lw=1.1, alpha=0.82, label="Positional mean AlphaMissense (right axis)")
    ax_r.axhline(0.564, color="#dc2626", ls="--", lw=0.8, alpha=0.6)
    ax_r.set_ylabel("Mean AlphaMissense", color="#b91c1c")
    ax_r.tick_params(axis="y", labelcolor="#b91c1c")
    ax_r.set_ylim(0, 1.05)
    ax_r.spines["right"].set_visible(True)

    # Highlight discordant positions (high AM >= 0.65, WT-like mean score >= cut + 0.1)
    disc = pos_df[(pos_df["mean_am"] >= 0.65) & (pos_df["mean_score"] >= cut + 0.10)]
    if not disc.empty:
        ax_r.scatter(
            disc["position"],
            disc["mean_am"],
            color="#7c3aed",
            s=18,
            zorder=5,
            label=f"High AM + WT abundance (n={len(disc)} pos; candidate non-destabilizing functional sites)",
        )

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    if not disc.empty:
        h, lb = ax_r.get_legend_handles_labels()
        lines.append(h[-1])
        labels.append(lb[-1])
    ax_p.legend(lines, labels, loc="lower left", frameon=True, fontsize=8)
    ax_p.set_title(f"{gene} — Positional Abundance vs. AlphaMissense (Highlighting Non-Destabilizing Functional Sites)")

    fig.suptitle(f"{gene} — Comparison with Variant Effect Predictors (AlphaMissense & REVEL)", fontsize=12.5, fontweight="bold", y=0.99)
    res = _save_fig(fig, out_dir / "05_vep_predictors")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 6. Structure–Function Analysis & Static 3D Projection
# ---------------------------------------------------------------------------


def plot_structure_function(
    pos_df: pd.DataFrame,
    atom_df: pd.DataFrame | None,
    struct_stats: dict[str, Any],
    gene: str,
    out_dir: Path,
    *,
    wt_center: float = 1.0,
) -> dict[str, str]:
    matplotlib, plt = _setup_style()
    from matplotlib.colors import TwoSlopeNorm

    fig = plt.figure(figsize=(14.0, 9.0))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.28)

    p = pos_df.dropna(subset=["mean_score"]).copy()

    # Panel A: Score vs RSA colored by pLDDT
    ax1 = fig.add_subplot(gs[0, 0])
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
        ax1.axvline(0.20, color="#dc2626", ls="--", lw=1.0, alpha=0.8)
        rho = struct_stats.get("spearman_score_vs_rsa")
        if rho is not None:
            ax1.text(
                0.97,
                0.05,
                f"Spearman ρ = {rho:.3f}",
                transform=ax1.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.3,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.9),
            )
    ax1.set_xlabel("Relative Solvent Accessibility (RSA)")
    ax1.set_ylabel("Positional mean score")
    ax1.set_title("Burial vs. Abundance Tolerance")

    # Panel B: Buried vs Exposed & Ordered vs Disordered & Secondary Structure
    ax2 = fig.add_subplot(gs[0, 1])
    cat_boxes, cat_lbls, cat_cols = [], [], []
    for col_name, val, lbl, c_hex in [
        ("burial_class", "buried", "Buried", "#dc2626"),
        ("burial_class", "exposed", "Exposed", "#2563eb"),
        ("order_class", "ordered", "Ordered", "#7c3aed"),
        ("order_class", "disordered", "Disord.", "#94a3b8"),
        ("secondary_structure", "helix", "α-Helix", "#ea580c"),
        ("secondary_structure", "sheet", "β-Sheet", "#0284c7"),
        ("secondary_structure", "coil", "Coil", "#64748b"),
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

    # Panel C: Domain-level boxplots
    ax3 = fig.add_subplot(gs[0, 2])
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
            patch.set_facecolor("#0d9488")
            patch.set_alpha(0.45)
        for med in bp["medians"]:
            med.set_color("#0f172a")
            med.set_linewidth(1.5)
        ax3.axvline(wt_center, color="#0f172a", ls=":", lw=1.0)
    ax3.set_xlabel("Positional mean score")
    ax3.set_title("Tolerance by Protein Domain")

    # Panels D & E (bottom row): 2 orthogonal 3D C-alpha backbone projections colored by mean score
    if atom_df is not None and not atom_df.empty:
        ca = atom_df[atom_df["atom_name"] == "CA"].sort_values("position").copy()
        score_map = pos_df.set_index("position")["mean_score"].to_dict()
        plddt_map = pos_df.set_index("position")["plddt"].to_dict()
        ca["score"] = ca["position"].map(score_map)
        ca["plddt"] = ca["position"].map(plddt_map)
        # Focus 3D view on ordered core if mostly disordered tails exist, else full protein
        ordered_ca = ca[ca["plddt"] >= 60.0]
        view_ca = ordered_ca if len(ordered_ca) >= 40 else ca

        finite_s = view_ca["score"].dropna()
        vmin = max(0.0, min(0.4, float(np.percentile(finite_s, 3)))) if len(finite_s) else 0.3
        vmax = max(1.35, min(2.0, float(np.percentile(finite_s, 97)))) if len(finite_s) else 1.5
        if vmin >= wt_center:
            vmin = wt_center - 0.5
        if vmax <= wt_center:
            vmax = wt_center + 0.5
        norm = TwoSlopeNorm(vmin=vmin, vcenter=wt_center, vmax=vmax)
        cmap = matplotlib.colormaps["RdBu"]

        views = [(20, 35, "3D Projection (Front View, pLDDT ≥ 60)"), (20, 125, "3D Projection (+90° Rotated View)")]
        for v_idx, (elev, azim, vtitle) in enumerate(views):
            ax3d = fig.add_subplot(gs[1, v_idx], projection="3d")
            xyz = view_ca[["x", "y", "z"]].to_numpy(dtype=float)
            ax3d.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color="#cbd5e1", lw=1.0, alpha=0.65)
            has_s = view_ca["score"].notna().to_numpy()
            if np.any(~has_s):
                ax3d.scatter(
                    xyz[~has_s, 0], xyz[~has_s, 1], xyz[~has_s, 2], color="#e2e8f0", s=16, alpha=0.5, depthshade=True
                )
            sc3 = ax3d.scatter(
                xyz[has_s, 0],
                xyz[has_s, 1],
                xyz[has_s, 2],
                c=view_ca.loc[has_s, "score"],
                cmap=cmap,
                norm=norm,
                s=28,
                edgecolors="#1e293b",
                linewidths=0.15,
                depthshade=True,
            )
            ax3d.view_init(elev=elev, azim=azim)
            ax3d.set_axis_off()
            ax3d.set_title(vtitle, fontsize=9.5)
            if v_idx == 1:
                fig.colorbar(sc3, ax=ax3d, label="Positional mean score", shrink=0.70, pad=0.02)

        # Panel F: Most intolerant residues bar chart
        ax_top = fig.add_subplot(gs[1, 2])
        intol = p.sort_values("mean_score").head(15)
        if not intol.empty:
            lbls = [
                f"{r.wt_aa}{int(r.position)} ({'B' if r.burial_class == 'buried' else 'E'})"
                for r in intol.itertuples(index=False)
            ]
            ax_top.barh(lbls[::-1], intol["mean_score"].to_numpy()[::-1], color="#dc2626", alpha=0.8)
            ax_top.axvline(wt_center, color="#0f172a", ls=":", lw=1.0)
            ax_top.set_xlabel("Positional mean score")
            ax_top.set_title("Top 15 Most Destabilizing Positions\n(B = buried, E = exposed)")

    fig.suptitle(f"{gene} — Structure–Function Analysis & 3D Score Projection", fontsize=12.5, fontweight="bold", y=0.98)
    res = _save_fig(fig, out_dir / "06_structure_function")
    plt.close(fig)
    return res


# ---------------------------------------------------------------------------
# 7. Position Clustering & Interpretation
# ---------------------------------------------------------------------------


def plot_position_clustering(
    clustering: ClusteringResult,
    pos_df: pd.DataFrame,
    domains: list[dict[str, Any]],
    gene: str,
    out_dir: Path,
    *,
    wt_center: float = 1.0,
) -> dict[str, str]:
    matplotlib, plt = _setup_style()
    from matplotlib.colors import TwoSlopeNorm

    fig = plt.figure(figsize=(14.2, 8.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)

    k = clustering.optimal_k
    cluster_colors = [
        "#b91c1c",
        "#ea580c",
        "#d97706",
        "#0d9488",
        "#2563eb",
        "#7c3aed",
        "#db2777",
        "#475569",
    ][:k]

    # Panel A: Cluster mean 20-AA substitution profile heatmap
    ax1 = fig.add_subplot(gs[0, 0])
    assign = clustering.position_assignments.set_index("position")
    raw_mat = clustering.profile_matrix
    prof_rows = []
    prof_lbls = []
    for s in clustering.cluster_summaries:
        pos_in_c = assign.index[assign["cluster_id"] == s.cluster_id]
        prof_rows.append(raw_mat.loc[pos_in_c].mean(axis=0).to_numpy(dtype=float))
        prof_lbls.append(f"C{s.cluster_id} (n={s.n_positions}): {s.label[:28]}")
    prof_arr = np.vstack(prof_rows)
    finite_v = prof_arr[np.isfinite(prof_arr)]
    vmin = max(0.1, min(0.45, float(np.nanmin(finite_v)))) if len(finite_v) else 0.3
    vmax = max(1.3, min(2.6, float(np.nanmax(finite_v)))) if len(finite_v) else 1.5
    if vmin >= wt_center:
        vmin = wt_center - 0.4
    if vmax <= wt_center:
        vmax = wt_center + 0.4
    norm = TwoSlopeNorm(vmin=vmin, vcenter=wt_center, vmax=vmax)
    im = ax1.imshow(prof_arr, aspect="auto", cmap="RdBu", norm=norm)
    ax1.set_xticks(range(len(AA_ORDER)))
    ax1.set_xticklabels(AA_ORDER, fontsize=8.5)
    ax1.set_yticks(range(k))
    ax1.set_yticklabels(prof_lbls, fontsize=8)
    ax1.set_xlabel("Mutant amino acid (biochemical order)")
    ax1.set_title(f"Cluster Mean Substitution Profiles (Ward, k={k})")
    fig.colorbar(im, ax=ax1, label="Mean score", pad=0.02, shrink=0.85)

    # Panel B: 2D PCA of position profiles colored by cluster
    ax2 = fig.add_subplot(gs[0, 1])
    for s in clustering.cluster_summaries:
        sub = clustering.position_assignments[clustering.position_assignments["cluster_id"] == s.cluster_id]
        ax2.scatter(
            sub["pc1"],
            sub["pc2"],
            s=24,
            alpha=0.8,
            color=cluster_colors[s.cluster_id - 1],
            label=f"C{s.cluster_id}: {s.label[:32]}",
            edgecolors="white",
            linewidths=0.3,
        )
    ax2.set_xlabel("PC1 (substitution profile)")
    ax2.set_ylabel("PC2 (substitution profile)")
    sil_k = clustering.silhouette_by_k.get(k)
    ax2.set_title(f"Position Profile PCA (silhouette = {sil_k:.3f})" if sil_k is not None else "Position Profile PCA")
    ax2.legend(loc="best", fontsize=7.5, frameon=True)

    # Panel C: Structural & VEP enrichment across clusters
    ax3 = fig.add_subplot(gs[1, 0])
    x_pos = np.arange(k)
    w = 0.25
    bur_vals = [100.0 * (s.frac_buried or 0.0) for s in clustering.cluster_summaries]
    am_vals = [100.0 * (s.mean_alphamissense or 0.0) for s in clustering.cluster_summaries]
    plddt_vals = [s.mean_plddt or 0.0 for s in clustering.cluster_summaries]
    ax3.bar(x_pos - w, bur_vals, width=w, color="#dc2626", alpha=0.8, label="% Buried (RSA<0.2)")
    ax3.bar(x_pos, am_vals, width=w, color="#7c3aed", alpha=0.8, label="Mean AlphaMissense (×100)")
    ax3.bar(x_pos + w, plddt_vals, width=w, color="#0d9488", alpha=0.8, label="Mean pLDDT")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"C{s.cluster_id}\n(n={s.n_positions})" for s in clustering.cluster_summaries])
    ax3.set_ylim(0, 112)
    ax3.set_ylabel("Percentage / Score (0–100)")
    ax3.set_title("Structural & Pathogenicity Enrichment per Cluster")
    ax3.legend(loc="upper right", frameon=True, fontsize=8)

    # Panel D: Cluster map along linear protein sequence + domains
    ax4 = fig.add_subplot(gs[1, 1])
    dpal = _domain_palette(domains)
    for d in domains:
        ax4.axvspan(int(d["start"]), int(d["end"]), color=dpal.get(d["name"], "#cbd5e1"), alpha=0.16)
    merged = clustering.position_assignments.merge(pos_df[["position", "mean_score"]], on="position", how="left")
    for s in clustering.cluster_summaries:
        sub = merged[merged["cluster_id"] == s.cluster_id]
        ax4.scatter(
            sub["position"],
            sub["mean_score"],
            color=cluster_colors[s.cluster_id - 1],
            s=18,
            alpha=0.85,
            label=f"C{s.cluster_id}",
        )
    ax4.axhline(wt_center, color="#0f172a", ls=":", lw=1.0)
    ax4.set_xlim(1, int(pos_df["position"].max()))
    ax4.set_xlabel("Residue position")
    ax4.set_ylabel("Positional mean score")
    ax4.set_title("Linear Sequence Distribution of Position Clusters")
    ax4.legend(ncol=min(k, 4), loc="lower right", frameon=True, fontsize=7.8)

    fig.suptitle(f"{gene} — Position Substitution-Profile Clustering & Interpretation", fontsize=12.5, fontweight="bold", y=0.99)
    res = _save_fig(fig, out_dir / "07_position_clustering")
    plt.close(fig)
    return res
