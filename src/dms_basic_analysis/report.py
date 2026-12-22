"""Generate the Variant Effect Map Report (Markdown + self-contained interactive multi-layer 3D HTML)."""

from __future__ import annotations

import base64
import html
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from dms_basic_analysis.config import AnalysisConfig, ProjectLayout
from dms_basic_analysis.palette import (
    CLINVAR_COLORS,
    FOWLER_SCORE_STOPS,
    NEUTRAL_GRAY,
    get_cluster_colors,
)
from dms_basic_analysis.plotting import _domain_palette


def _fmt_num(val: Any, decimals: int = 3, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and (val != val)):
        return "—"
    if isinstance(val, int):
        return f"{val:,}{suffix}"
    if isinstance(val, float):
        return f"{val:.{decimals}f}{suffix}"
    return str(val)


def _fmt_p(val: Any) -> str:
    if val is None or (isinstance(val, float) and (val != val)):
        return "—"
    try:
        v = float(val)
        return f"{v:.2e}" if v < 0.001 else f"{v:.4f}"
    except (ValueError, TypeError):
        return "—"


def _load_narrative(path_str: str) -> dict[str, Any]:
    if not path_str:
        return {}
    p = Path(path_str).expanduser()
    if not p.exists():
        return {}
    if p.suffix.lower() in {".yaml", ".yml"}:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return json.loads(p.read_text(encoding="utf-8"))


def _embed_png_data_uri(png_path: Path) -> str:
    if not png_path.exists():
        return ""
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_report(
    cfg: AnalysisConfig,
    layout: ProjectLayout,
    *,
    filter_audit: dict[str, Any],
    annotation_summary: dict[str, Any],
    cluster_summary: dict[str, Any] | None,
    figure_paths: dict[str, dict[str, str]],
    clean_df: pd.DataFrame,
    pos_df: pd.DataFrame,
) -> tuple[Path, Path]:
    """Build <GENE>_variant_effect_map_report.md and self-contained interactive .html."""
    gene = cfg.protein.gene or "TARGET"
    up = annotation_summary.get("uniprot") or {}
    st = annotation_summary.get("structure") or {}
    cv = annotation_summary.get("clinvar") or {}
    gn = annotation_summary.get("gnomad") or {}
    vep = annotation_summary.get("vep") or {}
    mane_chk = annotation_summary.get("mane_select_check") or {}
    narrative = _load_narrative(cfg.report.narrative_file)

    uniprot_id = str(up.get("uniprot_id") or "")
    ensg = str(up.get("ensembl_gene_id") or "")
    prot_len = int(up.get("length") or pos_df["position"].max())
    n_mis = int((clean_df["variant_category"] == "missense").sum())
    n_syn = int((clean_df["variant_category"] == "synonymous").sum())
    n_del = int((clean_df["variant_category"] == "3nt deletion").sum())
    n_non = int((clean_df["variant_category"] == "nonsense").sum())
    theo_mis = prot_len * 19
    cov_pct = 100.0 * n_mis / max(theo_mis, 1)
    scored_pos_series = pos_df.loc[pos_df["n_missense"] > 0, "position"]
    pos_scored = int(len(scored_pos_series))
    is_tiled = pos_scored > 0 and (int(scored_pos_series.max()) - int(scored_pos_series.min()) + 1) < int(0.75 * prot_len)
    if is_tiled:
        tile_lo, tile_hi = int(scored_pos_series.min()), int(scored_pos_series.max())
        tile_len = tile_hi - tile_lo + 1
        tile_theo = tile_len * 19
        tile_cov_pct = 100.0 * n_mis / max(tile_theo, 1)
        cov_display = (
            f"**{tile_cov_pct:.1f}%** of assayed tile aa {tile_lo}–{tile_hi} "
            f"({n_mis:,} / {tile_theo:,}; {pos_scored}/{tile_len} positions · {cov_pct:.1f}% of full-length {prot_len} aa)"
        )
    else:
        cov_display = f"**{cov_pct:.1f}%** ({n_mis:,} / {theo_mis:,}; {pos_scored}/{prot_len} positions)"

    syn_t = filter_audit.get("synonymous_thresholds") or {}
    low_cut = syn_t.get("lower_cutoff")
    high_cut = syn_t.get("upper_cutoff")
    frac_mis_low = (
        100.0 * float((clean_df.loc[clean_df["variant_category"] == "missense", "score_clean"] < low_cut).mean())
        if low_cut is not None and n_mis > 0
        else None
    )
    frac_mis_high = (
        100.0 * float((clean_df.loc[clean_df["variant_category"] == "missense", "score_clean"] > high_cut).mean())
        if high_cut is not None and n_mis > 0
        else None
    )

    title = cfg.report.title or f"{gene} Variant Effect Map Report ({cfg.assay.assay_type})"
    date_str = datetime.now().strftime("%Y-%m-%d")

    def _md_img(key: str, caption: str) -> str:
        p_str = (figure_paths.get(key) or {}).get("png")
        if not p_str:
            return ""
        rel = Path("../figures") / Path(p_str).name
        return f"![{caption}]({rel.as_posix()})\n\n*{caption}*\n"

    uniprot_link = f"[{uniprot_id}](https://www.uniprot.org/uniprotkb/{uniprot_id})" if uniprot_id else "—"
    ensg_link = f"[{ensg}](https://www.ensembl.org/Homo_sapiens/Gene/Summary?g={ensg})" if ensg else "—"
    gnomad_link = f"[gnomAD v4](https://gnomad.broadinstitute.org/gene/{ensg}?dataset=gnomad_r4)" if ensg else "gnomAD v4"
    clinvar_link = f"[ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/?term={gene}%5Bgene%5D)"

    md: list[str] = [
        f"# {title}",
        "",
        f"**Gene:** `{gene}` (UniProt {uniprot_link}, Ensembl {ensg_link}, {prot_len} aa) · "
        f"**Resources:** {clinvar_link} · {gnomad_link} · "
        f"**Assay:** `{cfg.assay.assay_type}` (`{cfg.assay.condition}`) · "
        f"**Construct:** {cfg.assay.construct_tag or '—'} · "
        f"**Generated:** {date_str}",
        "",
        "---",
        "",
        "## 1. Summary",
        "",
    ]

    # Prominent MANE Select canonical transcript sequence check banner when mismatches exist
    mane_tx_lbl = mane_chk.get("ensembl_transcript_id") or up.get("ensembl_transcript_id") or ""
    mane_rs_lbl = mane_chk.get("refseq_transcript_id") or up.get("refseq_transcript_id") or ""
    mane_tx_str = f"`{mane_tx_lbl}`" + (f" / `{mane_rs_lbl}`" if mane_rs_lbl else "") if mane_tx_lbl else "canonical sequence"
    if mane_chk.get("status") == "MISMATCH":
        diff_list = ", ".join(f"`{lbl}`" for lbl in (mane_chk.get("mismatch_labels") or [])[:10])
        sev = mane_chk.get("severity", "CONSTRUCT_MISMATCH")
        rev_notes = []
        for mm in (mane_chk.get("mismatches") or [])[:5]:
            if mm.get("reversion_score_clean") is not None:
                rev_notes.append(f"reversion `{mm['reversion_variant']}` clean score = {_fmt_num(mm['reversion_score_clean'])}")
        rev_suffix = f" ({'; '.join(rev_notes)})" if rev_notes else ""
        sev_hint = (
            " This pattern indicates a systemic coordinate/isoform offset — check `protein.position_offset` and transcript choice."
            if sev == "SYSTEMIC_SHIFT"
            else " Variants at mismatched position(s) are excluded from canonical genomic/ClinVar/VEP coordinate joins; MaveDB deposition automatically reconciles `targetSequence` to the assayed construct WT."
        )
        md.append(
            f"> **WARNING — Construct vs. MANE Select Sequence Mismatch ({mane_tx_str}):** "
            f"The assayed library WT sequence differs from {mane_chk.get('reference_source', 'MANE Select').replace('_', ' ')} "
            f"at **{mane_chk.get('n_mismatches', 0)} position(s)** ({diff_list or 'out-of-bounds'}; "
            f"**{mane_chk.get('n_variants_affected', 0)}** scored variants affected{rev_suffix}).{sev_hint}"
        )
        md.append("")

    if narrative.get("executive_summary"):
        md.append(str(narrative["executive_summary"]).strip())
        md.append("")

    if mane_chk.get("status") == "MISMATCH":
        diff_short = ", ".join(f"`{x}`" for x in (mane_chk.get("mismatch_labels") or [])[:6])
        mane_row_val = (
            f"**MISMATCH** vs MANE Select {mane_tx_str}: {mane_chk.get('n_mismatches', 0)} pos ({diff_short}; "
            f"{mane_chk.get('n_variants_affected', 0)} variants affected)"
        )
    elif mane_chk.get("status") == "PASS":
        mane_row_val = (
            f"**100% match** to MANE Select {mane_tx_str} "
            f"({mane_chk.get('n_positions_matched', 0)}/{mane_chk.get('n_positions_checked', 0)} assayed positions)"
        )
    else:
        mane_row_val = f"Reference: {mane_tx_str}"

    sa_cut = cv.get("max_spliceai_cutoff", 0.20)
    md.extend(
        [
            f"**Table 1. Summary of {gene} variant effect map metrics and external benchmarks.**",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| MANE Select WT check | {mane_row_val} |",
            f"| Scored variants (post-filter) | **{filter_audit['n_output_variants']:,}** ({n_mis:,} missense, {n_syn:,} synonymous, {n_del:,} 3-nt del, {n_non:,} nonsense) |",
            f"| Missense coverage | {cov_display} |",
            f"| Replicates kept / excluded | Kept: `{filter_audit.get('kept_replicates')}` · Excluded: `{filter_audit.get('excluded_replicates') or 'none'}` |",
            f"| Kept-replicate correlation | Mean Pearson *r* = **{_fmt_num(filter_audit.get('kept_pairwise_pearson_mean'))}** · Spearman *ρ* = **{_fmt_num(filter_audit.get('kept_pairwise_spearman_mean'))}** |",
            f"| Synonymous 2.5–97.5% range | {_fmt_num(low_cut)} – {_fmt_num(high_cut)} (median {_fmt_num(syn_t.get('synonymous_median'))}; {_fmt_num(frac_mis_low, 1, '%')} low / {_fmt_num(frac_mis_high, 1, '%')} high missense) |",
            f"| Structure–function | Score vs RSA *ρ* = **{_fmt_num(st.get('spearman_score_vs_rsa'))}** (*p* = {_fmt_p(st.get('p_score_vs_rsa'))}); Buried med = {_fmt_num(st.get('buried_median_score'))} vs Exposed = {_fmt_num(st.get('exposed_median_score'))} |",
            f"| ClinVar (≥{cv.get('min_stars', 1)}★ missense, SpliceAI ≤ {sa_cut:.2f}) | {cv.get('n_plp', 0)} P/LP (med {_fmt_num(cv.get('plp_median'))}) vs {cv.get('n_blb', 0)} B/LB (med {_fmt_num(cv.get('blb_median'))}); AUROC = **{_fmt_num(cv.get('auroc_plp_vs_blb') or cv.get('auroc_plp_vs_syn'))}** |",
            f"| gnomAD v4 missense | {gn.get('n_observed_in_gnomad', 0):,} observed ({_fmt_num(100*(gn.get('frac_observed_in_gnomad') or 0), 1, '%')}); pLI = {_fmt_num((gn.get('constraint') or {}).get('pLI'), 2)}, LOEUF = {_fmt_num((gn.get('constraint') or {}).get('oe_lof_upper'), 2)} |",
            f"| Variant effect predictors | AlphaMissense *ρ* = **{_fmt_num((vep.get('alphamissense') or {}).get('spearman_rho'))}** (n={(vep.get('alphamissense') or {}).get('n', 0):,}); REVEL *ρ* = **{_fmt_num((vep.get('revel') or {}).get('spearman_rho'))}** (n={(vep.get('revel') or {}).get('n', 0):,}) |",
            "",
        ]
    )

    # ---------------- Section 2: Biological Context, Domain Architecture & Assay Design ----------------
    md.extend(["## 2. Biological Context & Assay Design", ""])
    if narrative.get("protein_background"):
        md.append(str(narrative["protein_background"]).strip())
        md.append("")
    elif up.get("function_summary"):
        md.append(str(up["function_summary"]).strip())
        md.append("")

    if "00_domain_architecture" in figure_paths:
        md.append(_md_img("00_domain_architecture", f"Figure 1. {gene} domain architecture, construct tag orientation, functional landmarks, and canonical experimental PDB structure spans."))

    # Placeholder replaced by the unified multi-layer interactive 3D structure viewer in HTML
    md.append("<!-- INTERACTIVE_3D_VIEWER -->")
    md.append("")

    if narrative.get("assay_interpretation"):
        md.append("### Assay Design & Mechanistic Readout")
        md.append("")
        md.append(str(narrative["assay_interpretation"]).strip())
        md.append("")
    else:
        md.append(
            f"This dataset measures **{cfg.assay.assay_type}** (`{cfg.assay.condition}`) for **{gene}** "
            f"({cfg.assay.construct_tag or 'tagged construct'}) in {cfg.assay.cell_line} cells. "
            f"Scores are normalized to wild type (`WT = {cfg.assay.wt_expected:.1f}`)."
        )
        md.append("")

    # ---------------- Section 3: Data Quantity, Quality & Per-Replicate Summary Table ----------------
    md.extend(["## 3. Data Quantity, Quality & Filtering", ""])
    if mane_chk.get("status") == "MISMATCH":
        md.append(
            f"> **WARNING — Library WT vs. MANE Select ({mane_tx_str}):** "
            f"{mane_chk.get('n_positions_matched', 0)}/{mane_chk.get('n_positions_checked', 0)} assayed positions match canonical MANE Select; "
            f"**{mane_chk.get('n_mismatches', 0)} position(s)** differ ({', '.join(f'`{x}`' for x in (mane_chk.get('mismatch_labels') or [])[:10])}), "
            f"affecting **{mane_chk.get('n_variants_affected', 0)}** variants. Verify whether this reflects a cloning/template mutation in the starting ORF."
        )
        md.append("")
        if mane_chk.get("mismatches"):
            md.extend(
                [
                    f"**Construct vs. MANE Select ({mane_tx_str}) WT sequence discrepancies.**",
                    "",
                    "| Position | MANE Select AA (Codon) | Library WT AA | Diff | Affected Variants | Reversion-to-WT Score | Synonymous Score |",
                    "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for mm in mane_chk["mismatches"][:20]:
                cod = f" (`{mm['mane_codon']}`)" if mm.get("mane_codon") else ""
                rev_s = (
                    f"`{mm['reversion_variant']}` = {_fmt_num(mm.get('reversion_score_clean'))}"
                    if mm.get("reversion_score_clean") is not None
                    else "—"
                )
                md.append(
                    f"| {mm['position']} | `{mm['mane_aa']}`{cod} | `{mm['library_wt_aa']}` | "
                    f"**`{mm['label']}`** | {mm['n_variants_affected']} | {rev_s} | {_fmt_num(mm.get('synonymous_score_clean'))} |"
                )
            md.append("")
    elif mane_chk.get("status") == "PASS":
        md.append(
            f"> **MANE Select Sequence Check (PASS):** Library WT amino acid sequence matches "
            f"{mane_chk.get('reference_source', 'MANE Select').replace('_', ' ')} ({mane_tx_str}) "
            f"across **100%** of assayed positions ({mane_chk.get('n_positions_matched', 0)}/{mane_chk.get('n_positions_checked', 0)})."
        )
        md.append("")

    excl_reps = filter_audit.get("excluded_replicates") or []
    if narrative.get("data_quality_notes"):
        md.append(str(narrative["data_quality_notes"]).strip())
        md.append("")
    else:
        if excl_reps:
            reasons = "; ".join(item["reason"] for item in (filter_audit.get("auto_flagged_replicates") or []))
            reason_clause = f" ({reasons})" if reasons else ""
            md.append(
                f"Prior to final variant aggregation, replicate(s) `{excl_reps}` were excluded based on replicate correlation and barcode-support quality control{reason_clause}. "
                f"Final clean scores were recomputed strictly from the retained replicates `{filter_audit.get('kept_replicates')}`, yielding **{filter_audit['n_output_variants']:,}** scored variants "
                f"({cov_pct:.1f}% theoretical missense coverage) with mean pairwise Pearson *r* = **{_fmt_num(filter_audit.get('kept_pairwise_pearson_mean'))}** "
                f"and Spearman *ρ* = **{_fmt_num(filter_audit.get('kept_pairwise_spearman_mean'))}** (**Table 2**, **Figure 2**)."
            )
        else:
            md.append(
                f"All {len(filter_audit.get('kept_replicates') or [])} biological replicates passed correlation and barcode-support quality control and were retained, "
                f"yielding **{filter_audit['n_output_variants']:,}** scored variants ({cov_pct:.1f}% theoretical missense coverage; **Table 2**, **Figure 2**)."
            )
        md.append("")

    # Multi-tile assembly & overlap QC tables when >1 tile was stitched
    tiles_info = filter_audit.get("tiles") or []
    overlaps_info = filter_audit.get("tile_overlaps") or []
    if len(tiles_info) > 1:
        md.extend(
            [
                f"**Multi-Tile Assembly Summary ({len(tiles_info)} tiles; overlap policy = `{cfg.assembly.overlap_policy}`, scale = `{cfg.assembly.tile_scale_mode}`).**",
                "",
                "| Tile | Upstream Experiment / Cell | Offset (min pos) | Assayed AA | Scored Missense | Kept Reps | Rep *r* | Syn Med | Non Med |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for ti in tiles_info:
            exp_short = Path(str(ti.get("cluster_experiment_dir") or "")).name or "local"
            cell_short = str(ti.get("cell_name") or "")
            src_lbl = f"`{exp_short}`" + (f" / `{cell_short}`" if cell_short else "")
            off_s = f"+{ti['position_offset']} (≥{ti.get('position_offset_min_pos', 1)})" if ti.get("position_offset") else "0"
            rng_s = f"{ti.get('pos_min')}–{ti.get('pos_max')}" if ti.get("pos_min") is not None else "—"
            md.append(
                f"| **`{ti['tile_id']}`** | {src_lbl} | {off_s} | {rng_s} | "
                f"{_fmt_num(ti.get('n_missense'), 0)} | `{ti.get('kept_replicates', [])}` | "
                f"{_fmt_num(ti.get('kept_pairwise_pearson_mean'))} | {_fmt_num(ti.get('synonymous_median'))} | "
                f"{_fmt_num(ti.get('nonsense_median'))} |"
            )
        md.append("")
        if overlaps_info:
            md.extend(
                [
                    "**Tile Junction Overlap Concordance.**",
                    "",
                    "| Tile Pair | Overlap Positions | Shared Variants | Overlap Pearson *r* | Overlap Spearman *ρ* | Median Δ (B − A) |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for ov in overlaps_info:
                pos_list = ov.get("overlap_positions") or []
                pos_rng = (
                    f"{min(pos_list)}–{max(pos_list)} ({len(pos_list)} aa)"
                    if pos_list
                    else "0"
                )
                md.append(
                    f"| `{ov['tile_a']}` ↔ `{ov['tile_b']}` | {pos_rng} | "
                    f"{_fmt_num(ov.get('n_overlap_variants'), 0)} | "
                    f"{_fmt_num(ov.get('overlap_pearson_r'))} | "
                    f"{_fmt_num(ov.get('overlap_spearman_rho'))} | "
                    f"{_fmt_num(ov.get('overlap_median_diff_b_minus_a'))} |"
                )
            md.append("")

    # Per-replicate table (1 row per replicate, with counts, barcodes, and vs-rep r/rho columns!)
    rep_rows = filter_audit.get("replicate_summary") or []
    avail_reps = filter_audit.get("available_replicates") or []
    if rep_rows:
        md.append(f"**Table 2. Per-replicate sequencing depth, barcode support, and pairwise score correlations for {gene}.**")
        md.append("")
        # Determine channels present
        all_chs: list[str] = []
        for rr in rep_rows:
            for ch in (rr.get("median_counts_by_channel") or {}).keys():
                if ch not in all_chs:
                    all_chs.append(ch)
        ch_hdr = f"Median Reads / Variant ({' / '.join(all_chs)})" if all_chs else "Median Reads / Variant"
        vs_hdrs = [f"vs Rep {r} (*r* / *ρ*)" for r in avail_reps]
        hdr = ["Replicate", "Status", "Variants Scored", "Median BCs / Var", ch_hdr] + vs_hdrs
        align = [":---:", ":---:", ":---:", ":---:", ":---:"] + [":---:"] * len(vs_hdrs)
        md.append("| " + " | ".join(hdr) + " |")
        md.append("| " + " | ".join(align) + " |")
        for rr in rep_rows:
            r_id = rr["replicate"]
            st_lbl = f"**{rr['status']}**" if rr["status"] == "Excluded" else rr["status"]
            ch_dict = rr.get("median_counts_by_channel") or {}
            ch_val = " / ".join(f"{ch_dict[c]:,.0f}" if c in ch_dict else "—" for c in all_chs) if all_chs else "—"
            vs_cells = []
            vs_map = rr.get("vs_replicates") or {}
            for o in avail_reps:
                if o == r_id:
                    vs_cells.append("—")
                else:
                    entry = vs_map.get(str(o)) or {}
                    rv, rhov = entry.get("r"), entry.get("rho")
                    vs_cells.append(f"{_fmt_num(rv)} / {_fmt_num(rhov)}")
            row_cells = [
                f"**Rep {r_id}**",
                st_lbl,
                f"{rr['n_scored']:,}",
                _fmt_num(rr.get("median_barcodes"), 1),
                ch_val,
            ] + vs_cells
            md.append("| " + " | ".join(row_cells) + " |")
        md.append("")

    md.append(_md_img("01_qc_replicates", f"Figure 2. {gene} pairwise replicate correlations, individual replicate score distributions (Synonymous / Missense / Nonsense), positional coverage, and integer-aligned barcode support."))

    # ---------------- Section 4: Variant Effect Landscape, Structure–Function & Hierarchical Clustering ----------------
    md.extend(
        [
            "## 4. Variant Effect Landscape, Structure–Function & Position Clustering",
            "",
        ]
    )
    if narrative.get("structure_function_notes"):
        md.append(str(narrative["structure_function_notes"]).strip())
        md.append("")
    md.append(
        _md_img(
            "02_heatmap_domains",
            f"Figure 3. {gene} domain-annotated substitution heatmap with secondary structure and positional mean score (Fowler Lab color scale: blue = reduced / LoF, white = WT 1.0, rose/wine = increased / GoF; dots mark WT residues).",
        )
    )

    if st.get("domain_summary"):
        md.extend(
            [
                f"**Table 3. Domain-level structural features and mutational tolerance across {gene}.**",
                "",
                "| Domain | Scored Positions | Median Pos. Score | Mean RSA | Mean pLDDT |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in st["domain_summary"]:
            md.append(
                f"| {row['domain']} | {row['n_positions_scored']} | {_fmt_num(row['median_pos_score'])} | "
                f"{_fmt_num(row['mean_rsa'])} | {_fmt_num(row['mean_plddt'], 1)} |"
            )
        md.append("")

    md.append(_md_img("06_structure_function", f"Figure 4. {gene} structure–function stratification (RSA, burial, pLDDT, domains) and shaded 3D ribbon projections colored by positional mean score (blue = LoF, rose/wine = GoF)."))

    if cluster_summary and cluster_summary.get("clusters"):
        k_cl = int(cluster_summary["optimal_k"])
        cl_colors = get_cluster_colors(k_cl)
        sil_val = (cluster_summary.get("silhouette_by_k") or {}).get(str(k_cl))
        if sil_val is None:
            sil_val = (cluster_summary.get("silhouette_by_k") or {}).get(k_cl)
        md.extend(["### Hierarchical Position Clustering", ""])
        if narrative.get("clustering_notes"):
            md.append(str(narrative["clustering_notes"]).strip())
            md.append("")
        else:
            md.append(
                f"Agglomerative hierarchical clustering (Ward's minimum-variance linkage on 20-amino-acid substitution profiles across positions with ≥{cfg.clustering.min_missense_per_position} missense variants) identified "
                f"**k = {k_cl}** distinct positional archetypes (silhouette = {_fmt_num(sil_val)}; **Table 4**, **Figure 5**). Each cluster is assigned a distinct categorical color shown on the top annotation bar, mapped onto individual 3D protein ribbons below, and available as a clickable layer in the [interactive 3D viewer](#interactive-3d-viewer)."
            )
            md.append("")
        md.extend(
            [
                f"**Table 4. Positional substitution-profile archetypes identified by Ward hierarchical clustering (k = {k_cl}, silhouette = {_fmt_num(sil_val)}).**",
                "",
                "| Cluster | Color | Archetype Interpretation | Positions | Mean Score | Hydrophobic | Polar/Charged | Proline | % Buried | Mean pLDDT | Mean AM | Representative Sites |",
                "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for c in cluster_summary["clusters"]:
            cid = int(c["cluster_id"])
            chex = cl_colors[cid - 1]
            bur_s = f"{100*c['frac_buried']:.0f}%" if c.get("frac_buried") is not None else "—"
            md.append(
                f"| **C{cid}** | `{chex}` | {c['label']} | {c['n_positions']} | {_fmt_num(c['mean_score'])} | "
                f"{_fmt_num(c['mean_hydrophobic_score'])} | {_fmt_num(c['mean_polar_charged_score'])} | "
                f"{_fmt_num(c.get('mean_proline_score'))} | {bur_s} | {_fmt_num(c.get('mean_plddt'), 1)} | "
                f"{_fmt_num(c.get('mean_alphamissense'))} | `{', '.join(c.get('example_positions') or [])}` |"
            )
        md.append("")
        md.append(_md_img("07_position_clustering", f"Figure 5. {gene} hierarchical position clustering (Ward linkage) with distinct categorical cluster colors on the top annotation bar, cluster mean substitution profiles, linear sequence map, and {k_cl} individual per-cluster 3D ribbon structures."))

    # ---------------- Section 5: Human & Clinical Variants (ClinVar >=1* + Full Inventory + SpliceAI<=0.2 + gnomAD) ----------------
    min_st = int(cv.get("min_stars", 1))
    c2 = cv.get("counts_ge_2star") or {}
    dir_note = (
        "elevated-signal tail (`> syn 97.5%`)"
        if cv.get("effect_direction") == "high"
        else "low-abundance tail (`< syn 2.5%`)"
    )
    vus_abn_val = cv.get("vus_high_fraction") if cv.get("effect_direction") == "high" else cv.get("vus_low_fraction")
    n_excl_sa = int(cv.get("n_excluded_spliceai") or 0)
    excl_sa_list = cv.get("excluded_spliceai_variants") or []
    sa_excl_note = (
        f"{n_excl_sa} scored ≥{min_st}★ missense variant(s) were excluded for predicted splicing (`SpliceAI DS_max > {sa_cut:.2f}`: "
        + ", ".join(f"`{x['variant']}` [{x.get('clinvar_sig_exact', x['clinvar_class'])}, {x['clinvar_stars']}★, DS={x['spliceai_ds_max']}]" for x in excl_sa_list[:10])
        + ")"
        if n_excl_sa > 0
        else f"no scored ≥{min_st}★ missense variants exceeded `SpliceAI DS_max > {sa_cut:.2f}`"
    )

    inv = cv.get("gene_inventory") or {}
    inv_rows = inv.get("rows") or []
    inv_tot = inv.get("totals") or {}

    md.extend(
        [
            "## 5. Human & Clinical Variants",
            "",
            f"### Clinical Variants in {clinvar_link} (≥{min_st}★ Missense, SpliceAI ≤ {sa_cut:.2f})",
            "",
        ]
    )
    if narrative.get("clinical_variants_notes"):
        md.append(str(narrative["clinical_variants_notes"]).strip())
        md.append("")
    else:
        md.append(
            f"To benchmark clinical performance without confounding non-missense or splicing mechanisms, ClinVar records for {gene} were filtered sequentially to retain "
            f"(i) canonical single-amino-acid missense substitutions matching the UniProt reference sequence ({inv_tot.get('total_clinvar_missense', 0):,} records gene-wide), "
            f"(ii) variants with at least {min_st}★ review status ({inv_tot.get('ge_min_stars', 0):,} retained; {inv_tot.get('excluded_below_min_stars', 0):,} 0★ records excluded), "
            f"(iii) variants with predicted splicing score `SpliceAI DS_max ≤ {sa_cut:.2f}` ([Jaganathan et al., 2019](https://pubmed.ncbi.nlm.nih.gov/30661751/)), because transgenic cDNA assays do not measure pre-mRNA splicing ({inv_tot.get('pass_spliceai', 0):,} retained; {inv_tot.get('excluded_spliceai_gt_cutoff', 0):,} excluded gene-wide, among which {sa_excl_note}), "
            f"and (iv) variants overlapping our quality-filtered DMS dataset ({inv_tot.get('scored_in_assay', 0):,} scored; **Table 5**)."
        )
        md.append("")
        md.append(
            f"Among scored, SpliceAI-filtered ≥{min_st}★ missense variants—comprising **{cv.get('n_plp', 0)}** P/LP (median {_fmt_num(cv.get('plp_median'))}), "
            f"**{cv.get('n_blb', 0)}** B/LB (median {_fmt_num(cv.get('blb_median'))}), **{cv.get('n_vus', 0)}** VUS (median {_fmt_num(cv.get('vus_median'))}; "
            f"{_fmt_num(100*(vus_abn_val or 0), 1, '%') if vus_abn_val is not None else '—'} scoring in the {dir_note}), and **{cv.get('n_conflicting', 0)}** Conflicting—"
            f"P/LP and B/LB controls separate with AUROC = **{_fmt_num(cv.get('auroc_plp_vs_blb'))}** (AUROC vs. synonymous = {_fmt_num(cv.get('auroc_plp_vs_syn'))}, "
            f"Mann–Whitney *p* = {_fmt_p(cv.get('mwu_p_plp_vs_blb'))}, sensitivity = {_fmt_num(100*(cv.get('sensitivity_at_syn_cutoff') or 0), 1, '%') if cv.get('sensitivity_at_syn_cutoff') is not None else '—'}, "
            f"specificity = {_fmt_num(100*(cv.get('specificity_at_syn_cutoff') or 0), 1, '%') if cv.get('specificity_at_syn_cutoff') is not None else '—'}, "
            f"OddsPath (PS3) = {_fmt_num(cv.get('oddspath_pathogenic'), 2)} ({cv.get('oddspath_ps3_strength', '—')}), "
            f"OddsPath (BS3) = {_fmt_num(cv.get('oddspath_benign'), 2)} ({cv.get('oddspath_bs3_strength', '—')}); [Brnich et al., 2019](https://pubmed.ncbi.nlm.nih.gov/31892348/); **Figure 6**, **[Table S1](#table-s1)**). "
            f"Within the higher-confidence ≥2★ subset ({c2.get('P/LP', 0)} P/LP, {c2.get('B/LB', 0)} B/LB, {c2.get('VUS', 0)} VUS), separation remains consistent (AUROC = {_fmt_num(cv.get('ge_2star_auroc_plp_vs_blb'))}, Mann–Whitney *p* = {_fmt_p(cv.get('ge_2star_mwu_p'))})."
        )
        md.append("")

    if inv_rows:
        md.extend(
            [
                f"**Table 5. Gene-wide {gene} ClinVar missense variant inventory across sequential filtering steps.**",
                "",
                f"| ClinVar Category | All ClinVar (Missense) | ≥{min_st}★ Review Status | Passing SpliceAI ≤ {sa_cut:.2f} | Scored in Assay |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for ir in inv_rows:
            md.append(
                f"| {ir['category']} | {ir['total_clinvar_missense']:,} | {ir['ge_min_stars']:,} | "
                f"{ir['pass_spliceai']:,} | **{ir['scored_in_assay']:,}** |"
            )
        if inv_tot:
            md.append(
                f"| **Total** | **{inv_tot.get('total_clinvar_missense', 0):,}** | "
                f"**{inv_tot.get('ge_min_stars', 0):,}** | **{inv_tot.get('pass_spliceai', 0):,}** | "
                f"**{inv_tot.get('scored_in_assay', 0):,}** |"
            )
        md.append("")

    md.append(
        _md_img(
            "03_class_clinvar_histogram",
            f"Figure 6. {gene} assay score distributions by variant class with SpliceAI-filtered ClinVar ≥{min_st}★ missense P/LP (muted rose / blush pink dashed lines) and B/LB (steel blue / sky blue dashed lines) overlaid on the missense distribution, ClinVar class distributions, ROC curve (P/LP vs. B/LB) comparing assay scores against AlphaMissense and REVEL, and bidirectional ACMG/AMP OddsPath calibration (BS3 benignity vs. PS3 pathogenicity across both high-score and low-score synonymous cutoffs).",
        )
    )

    # Prepare full scored ClinVar >=min_stars P/LP and B/LB table for Supplementary Table S1 at bottom of report
    mis = clean_df[clean_df["variant_category"] == "missense"].copy()
    pass_sa = mis["clinvar_pass_spliceai"].fillna(True) if "clinvar_pass_spliceai" in mis.columns else pd.Series(True, index=mis.index)
    cv_ctrl = mis[
        (mis["clinvar_stars"].fillna(-1) >= min_st)
        & pass_sa
        & (mis["clinvar_class"].isin(["P/LP", "B/LB"]))
    ].sort_values(["clinvar_class", "clinvar_stars", "score_clean"], ascending=[False, False, False])

    # gnomAD subsection
    c_gn = gn.get("constraint") or {}
    md.extend([f"### Population Variation in {gnomad_link}", ""])
    if narrative.get("gnomad_notes"):
        md.append(str(narrative["gnomad_notes"]).strip())
        md.append("")
    else:
        md.append(
            f"In population sequencing data ({gnomad_link}), {gene} exhibits gene-level constraint metrics of pLI = **{_fmt_num(c_gn.get('pLI'), 3)}**, "
            f"LOEUF = **{_fmt_num(c_gn.get('oe_lof_upper'), 3)}**, and missense Z = **{_fmt_num(c_gn.get('mis_z'), 2)}** (observed/expected missense ratio = {_fmt_num(c_gn.get('oe_mis'), 3)}). "
            f"Of {gn.get('n_missense_scored', 0):,} scored missense variants, **{gn.get('n_observed_in_gnomad', 0):,}** ({_fmt_num(100*(gn.get('frac_observed_in_gnomad') or 0), 1, '%')}) are present in gnomAD v4, "
            f"with observed variants clustering closer to wild type (median {_fmt_num(gn.get('observed_median_score'))}) than absent variants (median {_fmt_num(gn.get('absent_median_score'))}; "
            f"Mann–Whitney *p* = {_fmt_p(gn.get('mwu_p_observed_vs_absent'))}; score vs. log10 allele frequency Spearman *ρ* = {_fmt_num(gn.get('spearman_score_vs_log10_af'))}; **Table 6**, **Figure 7**)."
        )
        md.append("")
    if gn.get("tier_summary"):
        md.extend(
            [
                f"**Table 6. {gene} missense variant scores stratified by gnomAD v4 allele-frequency tier.**",
                "",
                "| gnomAD v4 AF Tier | Scored Missense | Median Score | % Low Score |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for t in gn["tier_summary"]:
            fl = f"{100*t['frac_low']:.1f}%" if t.get("frac_low") is not None else "—"
            md.append(f"| {t['tier']} | {t['n']:,} | {_fmt_num(t['median_score'])} | {fl} |")
        md.append("")
    md.append(_md_img("04_gnomad_human_variants", f"Figure 7. {gene} scores versus gnomAD v4 allele frequencies (strictly overlaid with SpliceAI-filtered ClinVar ≥{min_st}★ missense controls) and frequency tiers."))

    # ---------------- Section 6: Variant Effect Predictors (AlphaMissense & REVEL) ----------------
    am_s = vep.get("alphamissense") or {}
    rev_s = vep.get("revel") or {}
    am_q = am_s.get("quadrants") or {}
    rev_q = rev_s.get("quadrants") or {}
    md.extend(
        [
            "## 6. Comparison with Variant Effect Predictors",
            "",
        ]
    )
    if narrative.get("vep_notes"):
        md.append(str(narrative["vep_notes"]).strip())
        md.append("")
    else:
        md.append(
            f"To assess concordance with computational pathogenicity models and identify functional sites outside the dynamic range of this assay, we compared clean {gene} scores against "
            f"[AlphaMissense](https://pubmed.ncbi.nlm.nih.gov/37733863/) (n = {am_s.get('n', 0):,}; Spearman *ρ* = **{_fmt_num(am_s.get('spearman_rho'))}**, Pearson *r* = {_fmt_num(am_s.get('pearson_r'))}) "
            f"and [REVEL](https://pubmed.ncbi.nlm.nih.gov/27666373/) (n = {rev_s.get('n', 0):,} SNV-accessible variants; Spearman *ρ* = **{_fmt_num(rev_s.get('spearman_rho'))}**, Pearson *r* = {_fmt_num(rev_s.get('pearson_r'))}; "
            f"direct AlphaMissense vs. REVEL Spearman *ρ* = **{_fmt_num(vep.get('alphamissense_vs_revel_spearman'))}**; **Table 7**, **Figure 8**)."
        )
        md.append("")
    md.extend(
        [
            f"**Table 7. Correlation and quadrant concordance between {gene} assay scores and computational variant effect predictors (AlphaMissense vs. REVEL Spearman *ρ* = {_fmt_num(vep.get('alphamissense_vs_revel_spearman'))}, n = {vep.get('n_both_am_and_revel', 0):,}).**",
            "",
            "| Predictor | Scored Missense Matched | Spearman *ρ* | Pearson *r* | Concordant LoF (Low Score + High VEP) | High VEP + Non-Low Score | Concordant Benign | Low Score + Low VEP |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **AlphaMissense** (all 19×L; ≥0.564) | {am_s.get('n', 0):,} | **{_fmt_num(am_s.get('spearman_rho'))}** | {_fmt_num(am_s.get('pearson_r'))} | "
            f"{am_q.get('concordant_lof_destabilizing', 0):,} | {am_q.get('discordant_pred_pathogenic_wt_abundance', 0):,} | "
            f"{am_q.get('concordant_benign', 0):,} | {am_q.get('discordant_low_abundance_pred_benign', 0):,} |",
            f"| **REVEL** (SNV-accessible; ≥0.75) | {rev_s.get('n', 0):,} | **{_fmt_num(rev_s.get('spearman_rho'))}** | {_fmt_num(rev_s.get('pearson_r'))} | "
            f"{rev_q.get('concordant_lof_destabilizing', 0):,} | {rev_q.get('discordant_pred_pathogenic_wt_abundance', 0):,} | "
            f"{rev_q.get('concordant_benign', 0):,} | {rev_q.get('discordant_low_abundance_pred_benign', 0):,} |",
            "",
        ]
    )
    md.append(_md_img("05_vep_predictors", f"Figure 8. {gene} scores versus AlphaMissense and REVEL, and linear positional comparison across domains."))

    # ---------------- Section 7 & 8: Discussion (Limitations & Next Steps) & References ----------------
    md.extend(["## 7. Discussion: Limitations & Next Steps", ""])
    if narrative.get("caveats_and_next_steps"):
        md.append(str(narrative["caveats_and_next_steps"]).strip())
        md.append("")

    refs = narrative.get("references") or []
    if refs:
        md.extend(["## 8. References", ""])
        for idx, ref in enumerate(refs, start=1):
            md.append(f"{idx}. {ref}")
        md.append("")

    # ---------------- Supplementary Table S1 (Long ClinVar control variant table at bottom) ----------------
    if not cv_ctrl.empty:
        plp_show = cv_ctrl[cv_ctrl["clinvar_class"] == "P/LP"]
        blb_show = cv_ctrl[cv_ctrl["clinvar_class"] == "B/LB"]
        md.extend(
            [
                "## Supplementary Table",
                "",
                "### Table S1",
                "",
                f"**Table S1. All scored ClinVar ≥{min_st}★ missense controls for {gene} passing SpliceAI ≤ {sa_cut:.2f} (n = {len(plp_show)} P/LP and n = {len(blb_show)} B/LB).**",
                "",
                "| Variant | ClinVar Classification | Stars | ClinVar Record | Domain | Score | Assay Call | SpliceAI DS_max | AlphaMissense | REVEL | gnomAD AF |",
                "| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in pd.concat([plp_show, blb_show]).itertuples(index=False):
            cid_s = str(getattr(r, "clinvar_id", "") or "").replace(".0", "")
            cv_url = f"[{cid_s}](https://www.ncbi.nlm.nih.gov/clinvar/variation/{cid_s}/)" if cid_s and cid_s != "nan" else "—"
            af_v = getattr(r, "gnomad_af", 0.0)
            af_s = f"{af_v:.2e}" if (af_v and af_v > 0) else "0"
            sa_v = getattr(r, "clinvar_spliceai_ds_max", None)
            exact_sig = str(getattr(r, "clinvar_sig_exact", r.clinvar_class))
            md.append(
                f"| `{r.variant}` | **{exact_sig}** | {int(r.clinvar_stars)}★ | {cv_url} | {getattr(r, 'domain', '—')} | "
                f"**{_fmt_num(r.score_clean)}** | {getattr(r, 'classification_clean', '—')} | {_fmt_num(sa_v, 2)} | "
                f"{_fmt_num(getattr(r, 'am_pathogenicity', None))} | {_fmt_num(getattr(r, 'revel_score', None))} | {af_s} |"
            )
        md.append("")

    md_path = layout.report / f"{gene}_variant_effect_map_report.md"
    md_text = "\n".join(md)
    md_path.write_text(md_text, encoding="utf-8")

    html_path = layout.report / f"{gene}_variant_effect_map_report.html"
    if cfg.report.include_html:
        viewer_html = _build_multilayer_3d_viewer_html(
            gene=gene,
            cfg=cfg,
            annotation_summary=annotation_summary,
            cluster_summary=cluster_summary,
            clean_df=clean_df,
            pos_df=pos_df,
        )
        html_doc = _render_html_report(
            title=title,
            md_text=md_text,
            figure_paths=figure_paths,
            viewer_html=viewer_html,
        )
        html_path.write_text(html_doc, encoding="utf-8")

    return md_path, html_path


def _build_multilayer_3d_viewer_html(
    *,
    gene: str,
    cfg: AnalysisConfig,
    annotation_summary: dict[str, Any],
    cluster_summary: dict[str, Any] | None,
    clean_df: pd.DataFrame,
    pos_df: pd.DataFrame,
) -> str:
    """Build ONE unified interactive 3Dmol.js ribbon viewer with clickable layers & PDB switcher."""
    st = annotation_summary.get("structure") or {}
    up = annotation_summary.get("uniprot") or {}
    cv = annotation_summary.get("clinvar") or {}
    domains = up.get("domains") or []
    dpal = _domain_palette(domains)

    pdb_path = Path(st.get("projected_pdb", "")) if st.get("projected_pdb") else None
    af_pdb_text = pdb_path.read_text(encoding="utf-8") if (pdb_path and pdb_path.exists()) else ""
    if not af_pdb_text:
        return ""

    # Prepare structures dictionary (AlphaFold + any downloaded canonical experimental PDBs!)
    structures: list[dict[str, Any]] = [
        {
            "id": "alphafold",
            "label": f"Full {gene} (AlphaFold {up.get('uniprot_id', '')})",
            "pdb": af_pdb_text,
            "has_dna": False,
        }
    ]
    for cpdb in st.get("canonical_pdbs") or []:
        p = Path(cpdb.get("pdb_path", ""))
        if p.exists():
            structures.append(
                {
                    "id": cpdb["pdb_id"],
                    "label": cpdb.get("label") or f"PDB {cpdb['pdb_id']}",
                    "pdb": p.read_text(encoding="utf-8", errors="replace"),
                    "has_dna": bool(cpdb.get("has_dna", False)),
                }
            )

    # Per-residue lookup maps for instant JS layer switching
    score_by_pos: dict[int, float] = {}
    am_by_pos: dict[int, float] = {}
    dom_color_by_pos: dict[int, str] = {}
    cluster_color_by_pos: dict[int, str] = {}
    k_cl = int((cluster_summary or {}).get("optimal_k") or 0)
    cl_colors = get_cluster_colors(k_cl) if k_cl > 0 else []

    for r in pos_df.itertuples(index=False):
        pos_i = int(r.position)
        if pd.notna(r.mean_score):
            score_by_pos[pos_i] = round(float(r.mean_score), 3)
        if hasattr(r, "mean_am") and pd.notna(r.mean_am):
            am_by_pos[pos_i] = round(float(r.mean_am), 3)
        dom_color_by_pos[pos_i] = dpal.get(str(getattr(r, "domain", "")), "#cbd5e1")
        if hasattr(r, "cluster_id") and pd.notna(r.cluster_id):
            cid = int(r.cluster_id)
            if 1 <= cid <= len(cl_colors):
                cluster_color_by_pos[pos_i] = cl_colors[cid - 1]

    # ClinVar >=min_stars (SpliceAI-filtered) missense P/LP & B/LB positions + exact subcategory colors
    mis = clean_df[clean_df["variant_category"] == "missense"].copy()
    min_stars = int(cv.get("min_stars", 1))
    pass_sa = mis["clinvar_pass_spliceai"].fillna(True) if "clinvar_pass_spliceai" in mis.columns else pd.Series(True, index=mis.index)
    cv_hi = mis[(mis["clinvar_stars"].fillna(-1) >= min_stars) & pass_sa]
    plp_res: dict[int, list[str]] = {}
    blb_res: dict[int, list[str]] = {}
    cv_color_by_pos: dict[int, str] = {}
    for r in cv_hi.itertuples(index=False):
        if pd.isna(r.position):
            continue
        p = int(r.position)
        lbl = f"{r.variant} ({r.score_clean:.2f})"
        exact = str(getattr(r, "clinvar_sig_exact", r.clinvar_class) or r.clinvar_class)
        if r.clinvar_class == "P/LP":
            plp_res.setdefault(p, []).append(lbl)
            cv_color_by_pos[p] = CLINVAR_COLORS.get(exact, CLINVAR_COLORS["P/LP"])
        elif r.clinvar_class == "B/LB":
            blb_res.setdefault(p, []).append(lbl)
            if p not in cv_color_by_pos:
                cv_color_by_pos[p] = CLINVAR_COLORS.get(exact, CLINVAR_COLORS["B/LB"])

    # Zoom buttons for non-linker domains
    zoom_buttons = [{"label": "Full View", "start": None, "end": None}]
    for d in domains:
        if "linker" not in str(d["name"]).lower():
            zoom_buttons.append({"label": f"{d['name']} ({d['start']}–{d['end']})", "start": int(d["start"]), "end": int(d["end"])})
    if cfg.protein.focus_structure_range and len(cfg.protein.focus_structure_range) == 2:
        fs, fe = int(cfg.protein.focus_structure_range[0]), int(cfg.protein.focus_structure_range[1])
        zoom_buttons.append({"label": f"Focus ({fs}–{fe})", "start": fs, "end": fe})

    # Build legends HTML per layer
    dom_legend = " · ".join(
        f'<span class="swatch" style="background:{dpal.get(d["name"], "#94a3b8")}"></span> {html.escape(str(d["name"]))} ({d["start"]}–{d["end"]})'
        for d in domains
    )
    cl_legend = " · ".join(
        f'<span class="swatch" style="background:{cl_colors[int(c["cluster_id"])-1]}"></span> C{c["cluster_id"]}: {html.escape(str(c["label"])[:26])}'
        for c in ((cluster_summary or {}).get("clusters") or [])
    )

    payload = {
        "structures": structures,
        "score_by_pos": score_by_pos,
        "am_by_pos": am_by_pos,
        "dom_color_by_pos": dom_color_by_pos,
        "cluster_color_by_pos": cluster_color_by_pos,
        "cv_color_by_pos": cv_color_by_pos,
        "plp_res": plp_res,
        "blb_res": blb_res,
        "score_stops": FOWLER_SCORE_STOPS,
        "wt_center": cfg.assay.wt_expected,
        "default_zoom_range": (
            [int(cfg.protein.focus_structure_range[0]), int(cfg.protein.focus_structure_range[1])]
            if len(cfg.protein.focus_structure_range) == 2
            else None
        ),
        "legends": {
            "domains": dom_legend,
            "score": 'Fowler Lab scale: <span class="swatch" style="background:#176082"></span> Reduced / LoF · <span class="swatch" style="background:#FAF9FA;border:1px solid #A0A0A0"></span> WT (1.0) · <span class="swatch" style="background:#CA7682"></span> / <span class="swatch" style="background:#3A060D"></span> Increased / GoF · <span class="swatch" style="background:#E0E0E0"></span> Unscored',
            "clinvar": f'<span class="swatch" style="background:{CLINVAR_COLORS["P"]}"></span> Pathogenic / P/LP · <span class="swatch" style="background:{CLINVAR_COLORS["LP"]}"></span> Likely Pathogenic ({len(plp_res)} sites) · <span class="swatch" style="background:{CLINVAR_COLORS["B"]}"></span> Benign / B/LB · <span class="swatch" style="background:{CLINVAR_COLORS["LB"]}"></span> Likely Benign ({len(blb_res)} sites)',
            "clusters": cl_legend or "Cluster assignments unavailable",
            "am": f'<span class="swatch" style="background:{CLINVAR_COLORS["B"]}"></span> Benign (AM ≤ 0.34) · <span class="swatch" style="background:#A0A0A0"></span> Ambiguous · <span class="swatch" style="background:{CLINVAR_COLORS["P"]}"></span> Likely Pathogenic (AM ≥ 0.564)',
        },
    }

    struct_btns = "\n".join(
        f'<button class="vbtn struct-btn{" active" if i == 0 else ""}" data-sid="{html.escape(s["id"])}">{html.escape(s["label"])}</button>'
        for i, s in enumerate(structures)
    )
    zoom_btns_html = "\n".join(
        f'<button class="vbtn zoom-btn" data-start="{zb["start"] if zb["start"] is not None else ""}" data-end="{zb["end"] if zb["end"] is not None else ""}">{html.escape(zb["label"])}</button>'
        for zb in zoom_buttons
    )

    return f"""
<section id="interactive-3d-viewer" class="viewer-card">
  <h3>Interactive 3D Structure Explorer — {html.escape(gene)} (Clickable Layers)</h3>
  <div class="viewer-controls">
    <div class="ctrl-row"><span class="ctrl-label">Structure:</span> {struct_btns}</div>
    <div class="ctrl-row">
      <span class="ctrl-label">Color Layer:</span>
      <button class="vbtn layer-btn active" data-layer="score">Mean DMS Score (Blue=LoF / Red=GoF)</button>
      <button class="vbtn layer-btn" data-layer="domains">Domains</button>
      <button class="vbtn layer-btn" data-layer="clinvar">ClinVar ≥{min_stars}★ P/LP &amp; B/LB</button>
      <button class="vbtn layer-btn" data-layer="clusters">Position Clusters</button>
      <button class="vbtn layer-btn" data-layer="am">AlphaMissense</button>
    </div>
    <div class="ctrl-row"><span class="ctrl-label">Zoom:</span> {zoom_btns_html}</div>
  </div>
  <div id="viewer3d" style="width:100%;height:500px;position:relative;border:1px solid #cbd5e1;border-radius:8px;background:#ffffff;"></div>
  <div id="viewer3d-legend" class="viewer-legend"></div>
  <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
  <script>
    (function() {{
      var DATA = {json.dumps(payload)};
      window.addEventListener("DOMContentLoaded", function() {{
        var el = document.getElementById("viewer3d");
        var legEl = document.getElementById("viewer3d-legend");
        if (typeof $3Dmol === "undefined") {{
          el.innerHTML = "<p style='padding:16px;color:#64748b;'>3Dmol.js requires internet access; open the local score-projected .cif/.pdb file in Mol*, ChimeraX, or PyMOL.</p>";
          return;
        }}
        var viewer = $3Dmol.createViewer(el, {{backgroundColor: "white"}});
        var currentStruct = DATA.structures[0].id;
        var currentLayer = "score";

        function hexToInt(h) {{
          return parseInt(h.replace("#", ""), 16);
        }}
        function scoreColor(val) {{
          if (val === undefined || val === null || isNaN(val)) return 0xe0e0e0;
          var wt = DATA.wt_center || 1.0;
          var stops = DATA.score_stops;
          var mid = 12;
          var idx;
          if (val <= wt) {{
            var u = Math.max(0, Math.min(1, (val - 0.35) / Math.max(0.1, wt - 0.35)));
            idx = Math.round(u * mid);
          }} else {{
            var u = Math.max(0, Math.min(1, (val - wt) / 1.25));
            idx = Math.round(mid + u * (stops.length - 1 - mid));
          }}
          return hexToInt(stops[Math.max(0, Math.min(stops.length - 1, idx))]);
        }}
        function amColor(val) {{
          if (val === undefined || val === null || isNaN(val)) return 0xe0e0e0;
          if (val >= 0.564) return 0xca7682;
          if (val <= 0.34) return 0x1d7aab;
          return 0xa0a0a0;
        }}

        function applyStyle() {{
          viewer.removeAllLabels();
          var stObj = DATA.structures.find(function(s) {{ return s.id === currentStruct; }}) || DATA.structures[0];
          // Base protein ribbon style
          var colorFn = function(atom) {{
            var resi = String(atom.resi);
            if (currentLayer === "domains") return hexToInt(DATA.dom_color_by_pos[resi] || "#e0e0e0");
            if (currentLayer === "clusters") return hexToInt(DATA.cluster_color_by_pos[resi] || "#e0e0e0");
            if (currentLayer === "am") return amColor(DATA.am_by_pos[resi]);
            if (currentLayer === "clinvar") {{
              if (DATA.cv_color_by_pos[resi]) return hexToInt(DATA.cv_color_by_pos[resi]);
              return 0xe0e0e0;
            }}
            return scoreColor(DATA.score_by_pos[resi]);
          }};
          viewer.setStyle({{}}, {{cartoon: {{colorfunc: colorFn}}}});
          if (stObj.has_dna) {{
            viewer.setStyle({{resn: ["DA","DT","DG","DC","A","T","G","C"]}}, {{cartoon: {{color: "#475569"}}, stick: {{colorscheme: "grayCarbon", radius: 0.14}}}});
          }}
          if (currentLayer === "clinvar") {{
            var plpIds = Object.keys(DATA.plp_res).map(Number);
            var blbIds = Object.keys(DATA.blb_res).map(Number);
            if (plpIds.length) {{
              plpIds.forEach(function(p) {{
                var col = DATA.cv_color_by_pos[String(p)] || "#CA7682";
                viewer.addStyle({{resi: p, hetflag: false}}, {{stick: {{color: col, radius: 0.22}}, sphere: {{color: col, radius: 0.55}}}});
                var atoms = viewer.selectedAtoms({{resi: p, atom: "CA"}});
                if (atoms.length) viewer.addLabel(DATA.plp_res[String(p)].join(", "), {{position: atoms[0], backgroundColor: col, fontColor: "#1e293b", fontSize: 10.5}});
              }});
            }}
            if (blbIds.length) {{
              blbIds.forEach(function(p) {{
                var col = DATA.cv_color_by_pos[String(p)] || "#1D7AAB";
                viewer.addStyle({{resi: p, hetflag: false}}, {{stick: {{color: col, radius: 0.20}}, sphere: {{color: col, radius: 0.45}}}});
              }});
            }}
          }}
          legEl.innerHTML = DATA.legends[currentLayer] || "";
          viewer.render();
        }}

        function loadModel(sid) {{
          currentStruct = sid;
          var stObj = DATA.structures.find(function(s) {{ return s.id === sid; }}) || DATA.structures[0];
          viewer.clear();
          viewer.addModel(stObj.pdb, "pdb");
          applyStyle();
          if (DATA.default_zoom_range && DATA.default_zoom_range.length === 2) {{
            var resList = [];
            for (var r = DATA.default_zoom_range[0]; r <= DATA.default_zoom_range[1]; r++) resList.push(r);
            viewer.zoomTo({{resi: resList}});
          }} else {{
            viewer.zoomTo();
          }}
          viewer.render();
        }}

        document.querySelectorAll(".struct-btn").forEach(function(btn) {{
          btn.addEventListener("click", function() {{
            document.querySelectorAll(".struct-btn").forEach(function(b) {{ b.classList.remove("active"); }});
            btn.classList.add("active");
            loadModel(btn.dataset.sid);
          }});
        }});
        document.querySelectorAll(".layer-btn").forEach(function(btn) {{
          btn.addEventListener("click", function() {{
            document.querySelectorAll(".layer-btn").forEach(function(b) {{ b.classList.remove("active"); }});
            btn.classList.add("active");
            currentLayer = btn.dataset.layer;
            applyStyle();
          }});
        }});
        document.querySelectorAll(".zoom-btn").forEach(function(btn) {{
          btn.addEventListener("click", function() {{
            var s = btn.dataset.start, e = btn.dataset.end;
            if (!s || !e) {{ viewer.zoomTo(); }}
            else {{
              var resList = [];
              for (var r = parseInt(s, 10); r <= parseInt(e, 10); r++) resList.push(r);
              viewer.zoomTo({{resi: resList}});
            }}
            viewer.render();
          }});
        }});

        loadModel(currentStruct);
      }});
    }})();
  </script>
</section>
"""


def _md_to_simple_html(
    md_text: str,
    figure_paths: dict[str, dict[str, str]],
    viewer_html: str = "",
) -> str:
    """Zero-dependency Markdown-to-HTML converter supporting clickable links, tables, figures & 3D placeholder."""
    img_map: dict[str, str] = {}
    for _k, paths in figure_paths.items():
        p = Path(paths.get("png", ""))
        if p.exists():
            img_map[f"../figures/{p.name}"] = _embed_png_data_uri(p)

    lines = md_text.splitlines()
    out: list[str] = []
    in_table = False
    in_ul = False
    in_ol = False

    def _inline(s: str) -> str:
        s = html.escape(s)
        # Convert markdown links [text](url or #anchor) BEFORE bold/italic so URLs with underscores stay intact
        s = re.sub(
            r"\[([^\]]+)\]\((https?://[^)\s]+|#[^)\s]+)\)",
            lambda m: (
                f'<a href="{m.group(2)}"'
                + (' target="_blank" rel="noopener"' if m.group(2).startswith("http") else "")
                + f">{m.group(1)}</a>"
            ),
            s,
        )
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
        return s

    def _close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln == "<!-- INTERACTIVE_3D_VIEWER -->":
            if in_table:
                out.append("</tbody></table>")
                in_table = False
            _close_lists()
            if viewer_html:
                out.append(viewer_html)
            i += 1
            continue

        if not ln:
            if in_table:
                out.append("</tbody></table>")
                in_table = False
            _close_lists()
            i += 1
            continue

        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", ln)
        if m_img:
            _close_lists()
            alt, src = m_img.group(1), m_img.group(2)
            uri = img_map.get(src, src)
            # Attach following italic caption line directly into <figcaption> for clean manuscript styling
            cap_html = ""
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("*Figure ") and lines[j].strip().endswith("*"):
                cap_html = f"<figcaption>{_inline(lines[j].strip()[1:-1])}</figcaption>"
                i = j + 1
            else:
                i += 1
            out.append(f'<figure><img src="{uri}" alt="{html.escape(alt)}"/>{cap_html}</figure>')
            continue

        if ln.startswith("|") and ln.endswith("|"):
            _close_lists()
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if not in_table:
                out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
                if i + 1 < len(lines) and set(lines[i + 1].replace("|", "").replace(":", "").replace("-", "").strip()) == set():
                    i += 2
                    continue
            else:
                out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            i += 1
            continue
        elif in_table:
            out.append("</tbody></table>")
            in_table = False

        if ln.startswith("### "):
            _close_lists()
            slug = re.sub(r"[^a-z0-9]+", "-", re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", ln[4:]).lower()).strip("-")
            out.append(f'<h3 id="{slug}">{_inline(ln[4:])}</h3>')
        elif ln.startswith("## "):
            _close_lists()
            slug = re.sub(r"[^a-z0-9]+", "-", re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", ln[3:]).lower()).strip("-")
            out.append(f'<h2 id="{slug}">{_inline(ln[3:])}</h2>')
        elif ln.startswith("# "):
            _close_lists()
            out.append(f"<h1>{_inline(ln[2:])}</h1>")
        elif ln.startswith("> "):
            _close_lists()
            body = ln[2:].strip()
            cls = "callout-warn" if ("WARNING" in body or "MISMATCH" in body) else "callout-ok"
            out.append(f'<div class="{cls}">{_inline(body)}</div>')
        elif ln == "---":
            _close_lists()
            out.append("<hr/>")
        elif ln.startswith("- "):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_inline(ln[2:])}</li>")
        elif re.match(r"^\d+\.\s+", ln):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{_inline(re.sub(r'^\\d+\\.\\s+', '', ln))}</li>")
        else:
            _close_lists()
            out.append(f"<p>{_inline(ln)}</p>")
        i += 1

    if in_table:
        out.append("</tbody></table>")
    _close_lists()
    return "\n".join(out)


def _render_html_report(
    *,
    title: str,
    md_text: str,
    figure_paths: dict[str, dict[str, str]],
    viewer_html: str,
) -> str:
    body_html = _md_to_simple_html(md_text, figure_paths, viewer_html=viewer_html)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: "Iowan Old Style", "Palatino Linotype", Georgia, Cambria, serif; color: #1e293b; background: #f8fafc; margin: 0; padding: 32px 24px; line-height: 1.72; font-size: 16px; }}
    .container {{ max-width: 1080px; margin: 0 auto; background: #ffffff; padding: 48px 58px; border-radius: 10px; box-shadow: 0 2px 16px rgba(15,23,42,0.06); }}
    h1, h2, h3, table, figcaption, .viewer-card, .vbtn, .ctrl-label {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, sans-serif; }}
    h1 {{ font-size: 1.85rem; line-height: 1.25; margin-top: 0; margin-bottom: 10px; color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px; letter-spacing: -0.01em; }}
    h2 {{ font-size: 1.28rem; margin-top: 2.4rem; margin-bottom: 0.75rem; color: #0f172a; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
    h3 {{ font-size: 1.04rem; margin-top: 1.6rem; margin-bottom: 0.55rem; color: #176082; }}
    p {{ margin: 0.85em 0; text-align: left; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, monospace; background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 0.84em; color: #0f172a; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0 22px 0; font-size: 0.84rem; line-height: 1.45; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 6px 9px; text-align: left; }}
    th {{ background: #f4f9fc; font-weight: 600; color: #0f172a; }}
    tr:nth-child(even) td {{ background: #fafcfd; }}
    figure {{ margin: 24px 0 22px 0; text-align: center; }}
    figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 6px; }}
    figcaption {{ margin-top: 9px; font-size: 0.85rem; line-height: 1.5; color: #475569; text-align: left; padding: 0 6px; }}
    a {{ color: #1D7AAB; text-decoration: none; }}
    a:hover {{ text-decoration: underline; color: #176082; }}
    ol, ul {{ margin: 0.75em 0; padding-left: 1.5em; }}
    li {{ margin: 0.35em 0; }}
    .viewer-card {{ margin: 22px 0 26px 0; padding: 18px 22px; border: 1px solid #e2e8f0; border-radius: 10px; background: #f8fafc; }}
    .viewer-card h3 {{ margin-top: 0; margin-bottom: 10px; color: #0f172a; }}
    .viewer-controls {{ display: flex; flex-direction: column; gap: 6px; margin-bottom: 10px; }}
    .ctrl-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }}
    .ctrl-label {{ font-size: 0.82rem; font-weight: 600; color: #475569; min-width: 82px; }}
    .vbtn {{ background: #ffffff; border: 1px solid #cbd5e1; color: #1e293b; border-radius: 6px; padding: 4px 10px; font-size: 0.8rem; cursor: pointer; transition: all 0.12s; }}
    .vbtn:hover {{ background: #edf6fa; border-color: #63A1C4; }}
    .vbtn.active {{ background: #1D7AAB; color: #ffffff; border-color: #1D7AAB; font-weight: 600; }}
    .viewer-legend {{ margin-top: 10px; font-size: 0.84rem; color: #334155; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
    .swatch {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px; vertical-align: middle; margin-right: 3px; }}
    .callout-warn {{ margin: 14px 0 18px 0; padding: 12px 16px; border-left: 4px solid #CA7682; background: #FDF5F6; border-radius: 0 6px 6px 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, sans-serif; font-size: 0.9rem; line-height: 1.55; color: #3A060D; }}
    .callout-ok {{ margin: 12px 0 16px 0; padding: 10px 15px; border-left: 4px solid #1D7AAB; background: #F4F9FC; border-radius: 0 6px 6px 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, sans-serif; font-size: 0.88rem; line-height: 1.5; color: #176082; }}
    @media print {{ body {{ background: white; padding: 0; }} .container {{ box-shadow: none; padding: 10px; }} }}
  </style>
</head>
<body>
  <div class="container">
    {body_html}
  </div>
</body>
</html>
"""
