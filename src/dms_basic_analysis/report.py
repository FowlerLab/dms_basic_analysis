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


def _load_upstream_excluded_replicates(layout: ProjectLayout) -> list[dict[str, Any]]:
    """Inspect fetched upstream seqtoscore qc_summary.json files for excluded replicates & reasons."""
    candidates: list[tuple[str, Path]] = []
    single_qc = layout.data_raw / "qc_summary.json"
    if single_qc.exists():
        candidates.append(("", single_qc))
    tiles_root = layout.data_raw / "tiles"
    if tiles_root.is_dir():
        for qc_p in sorted(tiles_root.glob("*/qc_summary.json")):
            candidates.append((qc_p.parent.name, qc_p))

    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for tile_label, qc_path in candidates:
        try:
            payload = json.loads(qc_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        excl = payload.get("excluded_replicates") or []
        if not excl:
            continue
        reasons_map = payload.get("excluded_replicate_reasons") or {}
        if not isinstance(reasons_map, dict):
            reasons_map = {}
        cell = str(payload.get("cell") or "").strip()
        for rep in excl:
            rep_key = str(rep)
            dedup_key = (tile_label, cell, rep_key)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            reason = reasons_map.get(rep_key)
            if reason is None and isinstance(rep, int):
                reason = reasons_map.get(rep)
            records.append(
                {
                    "tile": tile_label,
                    "cell": cell,
                    "replicate": rep,
                    "reason": str(reason or "").strip(),
                }
            )
    return records


def _format_replicates_summary_cell(
    filter_audit: dict[str, Any],
    upstream_excluded: list[dict[str, Any]],
) -> str:
    kept = filter_audit.get("kept_replicates") or []
    local_excl = filter_audit.get("excluded_replicates") or []
    parts = [f"Kept: `{kept}`"]
    if local_excl:
        parts.append(f"Excluded (downstream QC): `{local_excl}`")
    if upstream_excluded:
        up_items = []
        for rec in upstream_excluded:
            prefix = f"{rec['tile']} " if rec.get("tile") else ""
            up_items.append(f"{prefix}Rep {rec['replicate']}")
        parts.append(f"Excluded (upstream `seqtoscore`): `{', '.join(up_items)}`")
    if not local_excl and not upstream_excluded:
        parts.append("Excluded: `none`")
    return " · ".join(parts)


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
    upstream_excluded = _load_upstream_excluded_replicates(layout)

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
            "<!-- OVERVIEW_SVG -->",
            "",
            f"**Table 1. Summary of {gene} variant effect map metrics and external benchmarks.**",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| MANE Select WT check | {mane_row_val} |",
            f"| Scored variants (post-filter) | **{filter_audit['n_output_variants']:,}** ({n_mis:,} missense, {n_syn:,} synonymous, {n_del:,} 3-nt del, {n_non:,} nonsense) |",
            f"| Missense coverage | {cov_display} |",
            f"| Replicates kept / excluded | {_format_replicates_summary_cell(filter_audit, upstream_excluded)} |",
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
    if upstream_excluded:
        up_lines = [
            "> **Replicate Exclusion Notice (Upstream `seqtoscore`):** "
            "One or more biological replicates were excluded upstream prior to downstream analysis and omitted from final variant scores:"
        ]
        for rec in upstream_excluded:
            scope_parts = [p for p in (rec.get("tile"), rec.get("cell")) if p]
            scope_lbl = f" (`{' / '.join(scope_parts)}`)" if scope_parts else ""
            reason_txt = rec.get("reason") or "No reason recorded in upstream config.yaml."
            up_lines.append(f"> - **Rep {rec['replicate']}**{scope_lbl}: {reason_txt}")
        md.extend(up_lines)
        md.append("")

    if excl_reps:
        reasons_list = [
            f"Rep {item.get('replicate')}: {item.get('reason')}"
            if item.get("replicate") is not None and item.get("reason")
            else str(item.get("reason") or "")
            for item in (filter_audit.get("auto_flagged_replicates") or [])
            if item.get("reason")
        ]
        reason_clause = (
            " — " + "; ".join(reasons_list)
            if reasons_list
            else " (explicitly configured via `filtering.exclude_replicates`)."
        )
        md.append(
            f"> **Replicate Exclusion Notice (Downstream QC):** "
            f"Replicate(s) `{excl_reps}` were excluded during downstream replicate QC and omitted from clean variant aggregation{reason_clause}"
        )
        md.append("")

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
        elif upstream_excluded:
            md.append(
                f"All {len(filter_audit.get('kept_replicates') or [])} retained biological replicates from upstream `seqtoscore` passed downstream correlation and barcode-support quality control "
                f"(see **Replicate Exclusion Notice** above for replicate(s) excluded upstream), "
                f"yielding **{filter_audit['n_output_variants']:,}** scored variants ({cov_pct:.1f}% theoretical missense coverage; **Table 2**, **Figure 2**)."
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
        overview_svg_html = _build_overview_svg_html(
            gene=gene,
            cfg=cfg,
            filter_audit=filter_audit,
            annotation_summary=annotation_summary,
            clean_df=clean_df,
            pos_df=pos_df,
        )
        kpi_items = _build_headline_kpis(
            gene=gene,
            cfg=cfg,
            filter_audit=filter_audit,
            annotation_summary=annotation_summary,
            clean_df=clean_df,
            pos_df=pos_df,
            prot_len=prot_len,
            n_mis=n_mis,
            theo_mis=theo_mis,
            cov_pct=cov_pct,
            pos_scored=pos_scored,
            is_tiled=is_tiled,
            upstream_excluded=upstream_excluded,
        )
        html_doc = _render_html_report(
            title=title,
            md_text=md_text,
            figure_paths=figure_paths,
            viewer_html=viewer_html,
            overview_svg_html=overview_svg_html,
            kpi_items=kpi_items,
        )
        html_path.write_text(html_doc, encoding="utf-8")

    return md_path, html_path


def _build_headline_kpis(
    *,
    gene: str,
    cfg: AnalysisConfig,
    filter_audit: dict[str, Any],
    annotation_summary: dict[str, Any],
    clean_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    prot_len: int,
    n_mis: int,
    theo_mis: int,
    cov_pct: float,
    pos_scored: int,
    is_tiled: bool,
    upstream_excluded: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build 4 concise top-level headline metrics for the editorial report masthead."""
    cv = annotation_summary.get("clinvar") or {}
    vep = annotation_summary.get("vep") or {}
    syn_t = filter_audit.get("synonymous_thresholds") or {}
    scored_pos = pos_df.loc[pos_df["n_missense"] > 0, "position"]

    if is_tiled and len(scored_pos) > 0:
        lo, hi = int(scored_pos.min()), int(scored_pos.max())
        tile_len = hi - lo + 1
        tile_theo = tile_len * 19
        tile_cov = 100.0 * n_mis / max(tile_theo, 1)
        kpi1 = {
            "label": "Tile missense coverage",
            "value": f"{tile_cov:.1f}%",
            "note": f"{n_mis:,} of {tile_theo:,} · aa {lo}–{hi}",
        }
    else:
        kpi1 = {
            "label": "Missense coverage",
            "value": f"{cov_pct:.1f}%",
            "note": f"{n_mis:,} of {theo_mis:,} · {pos_scored}/{prot_len} aa",
        }

    kept = filter_audit.get("kept_replicates") or []
    excl = filter_audit.get("excluded_replicates") or []
    up_excl = upstream_excluded or []
    rep_r = filter_audit.get("kept_pairwise_pearson_mean")
    excl_parts: list[str] = []
    if excl:
        excl_parts.append(f"Rep {','.join(str(x) for x in excl)} excl")
    if up_excl:
        up_lbls = [
            f"{rec['tile']} Rep {rec['replicate']}" if rec.get("tile") else f"Rep {rec['replicate']}"
            for rec in up_excl
        ]
        excl_parts.append(f"{', '.join(up_lbls)} excl upstream")
    excl_note = f" · {'; '.join(excl_parts)}" if excl_parts else " · all reps kept"
    kpi2 = {
        "label": "Replicate agreement",
        "value": f"r = {_fmt_num(rep_r)}" if rep_r is not None else f"{len(kept)} rep(s)",
        "note": f"Kept [{','.join(str(x) for x in kept)}]{excl_note}",
    }

    auroc = cv.get("auroc_plp_vs_blb") or cv.get("auroc_plp_vs_syn")
    n_plp = int(cv.get("n_plp") or 0)
    n_blb = int(cv.get("n_blb") or 0)
    min_st = int(cv.get("min_stars", 1))
    if auroc is not None and n_plp > 0:
        op_hi = (cv.get("odds_path_high") or {}).get("ps3")
        op_lo = (cv.get("odds_path_low") or {}).get("ps3")
        best_op = max([v for v in (op_hi, op_lo) if v is not None], default=None)
        op_str = f" · OddsPath {best_op:.2f}" if best_op is not None else ""
        kpi3 = {
            "label": f"ClinVar ≥{min_st}★ AUROC",
            "value": f"{float(auroc):.3f}",
            "note": f"{n_plp} P/LP vs {n_blb} B/LB{op_str}",
        }
    else:
        kpi3 = {
            "label": "Synonymous 2.5–97.5%",
            "value": f"{_fmt_num(syn_t.get('lower_cutoff'), 2)}–{_fmt_num(syn_t.get('upper_cutoff'), 2)}",
            "note": f"Median {_fmt_num(syn_t.get('synonymous_median'), 3)} (WT {cfg.assay.wt_expected:.1f})",
        }

    am_rho = (vep.get("alphamissense") or {}).get("spearman_rho")
    am_n = int((vep.get("alphamissense") or {}).get("n") or 0)
    rev_rho = (vep.get("revel") or {}).get("spearman_rho")
    if am_rho is not None:
        rev_note = f" · REVEL ρ = {float(rev_rho):.3f}" if rev_rho is not None else f" · n = {am_n:,}"
        kpi4 = {
            "label": "AlphaMissense Spearman",
            "value": f"ρ = {float(am_rho):.3f}",
            "note": f"n = {am_n:,}{rev_note}" if rev_rho is None else f"n = {am_n:,}{rev_note}",
        }
    else:
        kpi4 = {
            "label": "Scored variants",
            "value": f"{int(filter_audit.get('n_output_variants') or len(clean_df)):,}",
            "note": f"{gene} ({cfg.assay.assay_type})",
        }

    return [kpi1, kpi2, kpi3, kpi4]


def _build_overview_svg_html(
    *,
    gene: str,
    cfg: AnalysisConfig,
    filter_audit: dict[str, Any],
    annotation_summary: dict[str, Any],
    clean_df: pd.DataFrame,
    pos_df: pd.DataFrame,
) -> str:
    """Build a gene-agnostic research-visuals subtractive inline SVG summarizing domain medians & ClinVar separation."""
    up = annotation_summary.get("uniprot") or {}
    cv = annotation_summary.get("clinvar") or {}
    syn_t = filter_audit.get("synonymous_thresholds") or {}
    wt = float(cfg.assay.wt_expected if cfg.assay.wt_expected is not None else 1.0)
    low_cut = syn_t.get("lower_cutoff")
    high_cut = syn_t.get("upper_cutoff")

    if pos_df.empty or "position" not in pos_df.columns or "mean_score" not in pos_df.columns:
        return ""

    prot_len = int(up.get("length") or pos_df["position"].max() or 1)
    domains = list(up.get("domains") or [])
    dpal = _domain_palette(domains) if domains else {}

    # Compute domain-level medians on scored positions
    dom_stats: list[dict[str, Any]] = []
    valid_pos = pos_df.dropna(subset=["mean_score"])
    if valid_pos.empty:
        return ""

    if domains:
        for d in domains:
            ds, de = int(d["start"]), int(d["end"])
            sub = valid_pos[(valid_pos["position"] >= ds) & (valid_pos["position"] <= de)]
            if sub.empty:
                continue
            med = float(sub["mean_score"].median())
            plddt = float(sub["plddt"].mean()) if "plddt" in sub.columns and sub["plddt"].notna().any() else None
            dom_stats.append(
                {
                    "name": str(d["name"]),
                    "start": ds,
                    "end": de,
                    "median": med,
                    "n_pos": int(len(sub)),
                    "plddt": plddt,
                    "color": dpal.get(str(d["name"]), "#1D7AAB"),
                    "is_linker": "linker" in str(d["name"]).lower() or "unannotated" in str(d["name"]).lower(),
                }
            )
    else:
        lo, hi = int(valid_pos["position"].min()), int(valid_pos["position"].max())
        dom_stats.append(
            {
                "name": f"{gene} assayed region",
                "start": lo,
                "end": hi,
                "median": float(valid_pos["mean_score"].median()),
                "n_pos": int(len(valid_pos)),
                "plddt": None,
                "color": "#1D7AAB",
                "is_linker": False,
            }
        )

    if not dom_stats:
        return ""

    # Determine score range for Panel A
    y_vals = [wt] + [d["median"] for d in dom_stats]
    if low_cut is not None:
        y_vals.append(float(low_cut))
    if high_cut is not None:
        y_vals.append(float(high_cut))
    y_min = min(y_vals) - 0.25
    y_max = max(y_vals) + 0.25
    if y_max - y_min < 0.8:
        mid = 0.5 * (y_min + y_max)
        y_min, y_max = mid - 0.4, mid + 0.4

    x0, x1 = 68.0, 920.0
    ya_bot, ya_top = 132.0, 48.0

    def _x_pos(aa: float) -> float:
        return x0 + (max(1.0, min(float(prot_len), aa)) - 1.0) / max(1.0, float(prot_len - 1)) * (x1 - x0)

    def _y_sc(val: float) -> float:
        u = (val - y_min) / max(1e-6, y_max - y_min)
        return ya_bot - max(0.0, min(1.0, u)) * (ya_bot - ya_top)

    y_wt = _y_sc(wt)
    panel_a_parts: list[str] = []
    cut_txt_bits = [f"WT = {wt:.2f}"]
    if low_cut is not None and high_cut is not None:
        cut_txt_bits.insert(0, f"Synonymous 2.5–97.5% = {float(low_cut):.2f}–{float(high_cut):.2f}")
    panel_a_parts.append(f'<text x="20" y="24" class="rv-lbl">Domain positional median score across {html.escape(gene)} ({prot_len:,} aa)</text>')
    panel_a_parts.append(f'<text x="940" y="24" text-anchor="end" class="rv-sub">{html.escape(" · ".join(cut_txt_bits))}</text>')

    # Baselines & Y ticks
    panel_a_parts.append(f'<line x1="{x0:.1f}" y1="{ya_bot:.1f}" x2="{x1:.1f}" y2="{ya_bot:.1f}" class="rv-axis"/>')
    panel_a_parts.append(f'<line x1="{x0:.1f}" y1="{y_wt:.1f}" x2="{x1:.1f}" y2="{y_wt:.1f}" class="rv-wt"/>')
    if low_cut is not None:
        yl = _y_sc(float(low_cut))
        panel_a_parts.append(f'<line x1="{x0:.1f}" y1="{yl:.1f}" x2="{x1:.1f}" y2="{yl:.1f}" stroke="#1D7AAB" stroke-width="1.1" stroke-dasharray="4 3" opacity="0.75"/>')
    if high_cut is not None:
        yh = _y_sc(float(high_cut))
        panel_a_parts.append(f'<line x1="{x0:.1f}" y1="{yh:.1f}" x2="{x1:.1f}" y2="{yh:.1f}" class="rv-cut"/>')

    for tick_v in (y_min, wt, y_max):
        yt = _y_sc(tick_v)
        panel_a_parts.append(f'<text x="{x0 - 8:.1f}" y="{yt + 4:.1f}" text-anchor="end" class="rv-sub">{tick_v:.1f}</text>')

    # Backbone
    panel_a_parts.append(f'<line x1="{x0:.1f}" y1="158" x2="{x1:.1f}" y2="158" stroke="#D8DCE0" stroke-width="3"/>')
    panel_a_parts.append(f'<text x="{x0:.1f}" y="186" class="rv-sub">1</text>')
    panel_a_parts.append(f'<text x="{x1:.1f}" y="186" text-anchor="end" class="rv-sub">{prot_len:,} aa</text>')

    # Draw domain plateaus & blocks
    last_label_x = -999.0
    for d in sorted(dom_stats, key=lambda item: item["start"]):
        dx0 = _x_pos(d["start"])
        dx1 = max(dx0 + 6.0, _x_pos(d["end"]))
        dw = dx1 - dx0
        cx = 0.5 * (dx0 + dx1)
        ym = _y_sc(d["median"])
        delta = d["median"] - wt
        if high_cut is not None and d["median"] > float(high_cut):
            bar_col = "#943744"
            fill_col = "#CA7682"
        elif low_cut is not None and d["median"] < float(low_cut):
            bar_col = "#176082"
            fill_col = "#63A1C4"
        else:
            bar_col = d["color"] if not d["is_linker"] else "#99C8DC"
            fill_col = "#E4F1F6"

        top_r = min(ym, y_wt)
        h_r = max(2.5, abs(ym - y_wt))
        panel_a_parts.append(f'<rect x="{dx0:.1f}" y="{top_r:.1f}" width="{dw:.1f}" height="{h_r:.1f}" fill="{fill_col}" opacity="0.32"/>')
        panel_a_parts.append(f'<line x1="{dx0:.1f}" y1="{ym:.1f}" x2="{dx1:.1f}" y2="{ym:.1f}" stroke="{bar_col}" stroke-width="2.4"/>')
        if cx - last_label_x >= 46:
            lbl_y = min(ym, y_wt) - 6.0
            lbl_y = max(38.0, lbl_y)
            weight_style = f'fill:{bar_col};font-weight:700;' if abs(delta) >= 0.2 else 'fill:#111111;font-weight:600;'
            panel_a_parts.append(f'<text x="{cx:.1f}" y="{lbl_y:.1f}" text-anchor="middle" style="{weight_style}font-size:12px;font-variant-numeric:tabular-nums;">{d["median"]:.2f}</text>')
            last_label_x = cx

        # Domain block along backbone
        if d["is_linker"]:
            panel_a_parts.append(f'<rect x="{dx0:.1f}" y="151" width="{dw:.1f}" height="14" rx="2" fill="#E4F1F6" stroke="#99C8DC" stroke-width="1"/>')
            if dw >= 110:
                short_n = html.escape(d["name"][:22])
                panel_a_parts.append(f'<text x="{cx:.1f}" y="186" text-anchor="middle" class="rv-sub">{short_n} ({d["start"]}–{d["end"]})</text>')
        else:
            block_col = "#943744" if (high_cut is not None and d["median"] > float(high_cut)) else (d["color"] or "#1D7AAB")
            panel_a_parts.append(f'<rect x="{dx0:.1f}" y="146" width="{dw:.1f}" height="24" rx="2" fill="{block_col}"/>')
            if dw >= 42:
                max_ch = max(3, int(dw / 7.5))
                short_n = html.escape(d["name"][:max_ch])
                panel_a_parts.append(f'<text x="{cx:.1f}" y="162" text-anchor="middle" style="fill:#FFFFFF;font-size:11.5px;font-weight:600;">{short_n}</text>')

    # Panel B: ClinVar >=min_stars (SpliceAI filtered) strip plot when controls exist
    mis = clean_df[clean_df["variant_category"] == "missense"].copy() if "variant_category" in clean_df.columns else pd.DataFrame()
    min_stars = int(cv.get("min_stars", 1))
    sa_cut = float(cv.get("max_spliceai_cutoff", 0.20))
    has_clinvar_panel = False
    panel_b_parts: list[str] = []

    if not mis.empty and "clinvar_class" in mis.columns and "clinvar_stars" in mis.columns:
        pass_sa = mis["clinvar_pass_spliceai"].fillna(True) if "clinvar_pass_spliceai" in mis.columns else pd.Series(True, index=mis.index)
        cv_hi = mis[(mis["clinvar_stars"].fillna(-1) >= min_stars) & pass_sa & mis["score_clean"].notna()]
        plp_df = cv_hi[cv_hi["clinvar_class"] == "P/LP"].sort_values("score_clean")
        blb_df = cv_hi[cv_hi["clinvar_class"] == "B/LB"].sort_values("score_clean")
        if len(plp_df) >= 2 and len(blb_df) >= 2:
            has_clinvar_panel = True
            all_s = pd.concat([plp_df["score_clean"], blb_df["score_clean"]]).astype(float)
            s_vals = [float(all_s.min()), float(all_s.max()), wt]
            if low_cut is not None:
                s_vals.append(float(low_cut))
            if high_cut is not None:
                s_vals.append(float(high_cut))
            s_lo = min(s_vals) - 0.12
            s_hi = max(s_vals) + 0.14
            if s_hi - s_lo < 0.8:
                s_lo, s_hi = wt - 0.5, wt + 0.5

            bx0, bx1 = 175.0, 920.0

            def _bx(v: float) -> float:
                u = (v - s_lo) / max(1e-6, s_hi - s_lo)
                return bx0 + max(0.0, min(1.0, u)) * (bx1 - bx0)

            auroc_v = cv.get("auroc_plp_vs_blb")
            mw_p = cv.get("mannwhitney_p_plp_vs_blb")
            meta_bits = []
            if auroc_v is not None:
                meta_bits.append(f"AUROC {float(auroc_v):.3f}")
            if mw_p is not None:
                meta_bits.append(f"Mann–Whitney p = {_fmt_p(mw_p)}")
            panel_b_parts.append('<line x1="20" y1="210" x2="940" y2="210" class="rv-axis"/>')
            panel_b_parts.append(f'<text x="20" y="234" class="rv-lbl">ClinVar ≥{min_stars}★ missense separation (SpliceAI ≤ {sa_cut:.2f})</text>')
            panel_b_parts.append(f'<text x="940" y="234" text-anchor="end" class="rv-sub">{html.escape(" · ".join(meta_bits))}</text>')

            # Synonymous band
            if low_cut is not None and high_cut is not None:
                sx0, sx1 = _bx(float(low_cut)), _bx(float(high_cut))
                panel_b_parts.append(f'<rect x="{sx0:.1f}" y="266" width="{max(2.0, sx1 - sx0):.1f}" height="88" fill="#F5F5F7"/>')
                panel_b_parts.append(f'<line x1="{sx0:.1f}" y1="260" x2="{sx0:.1f}" y2="358" stroke="#1D7AAB" stroke-width="1.1" stroke-dasharray="4 3" opacity="0.7"/>')
                panel_b_parts.append(f'<line x1="{sx1:.1f}" y1="260" x2="{sx1:.1f}" y2="358" class="rv-cut"/>')
                panel_b_parts.append(f'<text x="{sx0:.1f}" y="258" class="rv-sub">Synonymous 2.5–97.5% band</text>')
            panel_b_parts.append(f'<line x1="{_bx(wt):.1f}" y1="266" x2="{_bx(wt):.1f}" y2="354" class="rv-wt"/>')

            # B/LB row (y=298)
            blb_med = float(blb_df["score_clean"].median())
            panel_b_parts.append(f'<text x="20" y="294" class="rv-lbl" style="fill:#1D7AAB;">B / LB (n = {len(blb_df)})</text>')
            panel_b_parts.append(f'<text x="20" y="311" class="rv-sub">Median {blb_med:.3f}</text>')
            panel_b_parts.append(f'<line x1="{bx0:.1f}" y1="298" x2="{bx1:.1f}" y2="298" class="rv-axis"/>')
            for idx_b, r_b in enumerate(blb_df.itertuples(index=False)):
                jb = ((idx_b % 5) - 2) * 2.2
                panel_b_parts.append(f'<circle cx="{_bx(float(r_b.score_clean)):.1f}" cy="{298.0 + jb:.1f}" r="3.4" fill="#1D7AAB" opacity="0.72"/>')
            panel_b_parts.append(f'<line x1="{_bx(blb_med):.1f}" y1="286" x2="{_bx(blb_med):.1f}" y2="310" stroke="#176082" stroke-width="2.2"/>')

            # P/LP row (y=339)
            plp_med = float(plp_df["score_clean"].median())
            panel_b_parts.append(f'<text x="20" y="335" class="rv-lbl" style="fill:#943744;">P / LP (n = {len(plp_df)})</text>')
            panel_b_parts.append(f'<text x="20" y="352" class="rv-sub">Median {plp_med:.3f}</text>')
            panel_b_parts.append(f'<line x1="{bx0:.1f}" y1="339" x2="{bx1:.1f}" y2="339" class="rv-axis"/>')
            for idx_p, r_p in enumerate(plp_df.itertuples(index=False)):
                jp = ((idx_p % 5) - 2) * 2.0
                panel_b_parts.append(f'<circle cx="{_bx(float(r_p.score_clean)):.1f}" cy="{339.0 + jp:.1f}" r="4.0" fill="#CA7682" opacity="0.86"/>')
            panel_b_parts.append(f'<line x1="{_bx(plp_med):.1f}" y1="327" x2="{_bx(plp_med):.1f}" y2="351" stroke="#7F2936" stroke-width="2.2"/>')

            # Label up to 4 most-shifted P/LP alleles without x collisions
            plp_sorted = plp_df.assign(_dist=(plp_df["score_clean"].astype(float) - wt).abs()).sort_values("_dist", ascending=False)
            placed_x: list[float] = []
            for r_p in plp_sorted.itertuples(index=False):
                xp = _bx(float(r_p.score_clean))
                if any(abs(xp - ox) < 68 for ox in placed_x):
                    continue
                placed_x.append(xp)
                v_lbl = html.escape(str(r_p.variant).replace("p.", ""))
                anchor = "end" if xp > bx1 - 40 else ("start" if xp < bx0 + 40 else "middle")
                panel_b_parts.append(f'<text x="{xp:.1f}" y="326" text-anchor="{anchor}" style="fill:#7F2936;font-size:11px;font-weight:600;">{v_lbl} ({float(r_p.score_clean):.2f})</text>')
                if len(placed_x) >= 4:
                    break

            # Bottom X axis ticks
            panel_b_parts.append(f'<line x1="{bx0:.1f}" y1="370" x2="{bx1:.1f}" y2="370" class="rv-axis"/>')
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                tv = s_lo + frac * (s_hi - s_lo)
                tx = _bx(tv)
                anc = "start" if frac == 0.0 else ("end" if frac == 1.0 else "middle")
                panel_b_parts.append(f'<text x="{tx:.1f}" y="384" text-anchor="{anc}" class="rv-sub">{tv:.2f}</text>')

    svg_h = 392 if has_clinvar_panel else 198
    most_shifted = max(dom_stats, key=lambda d: abs(d["median"] - wt))
    direction = "elevates" if most_shifted["median"] > wt else "reduces"
    heading = (
        f"{most_shifted['name']} substitutions shift median score to {most_shifted['median']:.2f}"
        + (" and separate ClinVar alleles" if has_clinvar_panel else f" relative to WT ({wt:.1f})")
    )
    if abs(most_shifted["median"] - wt) < 0.12:
        heading = f"Domain-level mutational tolerance across {gene}" + (" and ClinVar allele separation" if has_clinvar_panel else "")

    inner_svg = "\n    ".join(panel_a_parts + panel_b_parts)
    return f"""
<figure class="rv-figure" aria-label="{html.escape(gene)} domain tolerance and clinical overview">
  <div class="rv-title">{html.escape(heading)}</div>
  <svg viewBox="0 0 960 {svg_h}" width="100%" role="img" xmlns="http://www.w3.org/2000/svg" style="display:block;background:#FFFFFF;font-family:Inter,-apple-system,BlinkMacSystemFont,sans-serif;">
    <defs>
      <style>
        .rv-lbl {{ fill:#111111; font-size:13px; font-weight:600; font-variant-numeric:tabular-nums; }}
        .rv-sub {{ fill:#575B5F; font-size:11.5px; font-weight:400; font-variant-numeric:tabular-nums; }}
        .rv-axis {{ stroke:#D8DCE0; stroke-width:1; }}
        .rv-wt {{ stroke:#575B5F; stroke-width:1; stroke-dasharray:3 3; }}
        .rv-cut {{ stroke:#CA7682; stroke-width:1.25; stroke-dasharray:4 3; }}
      </style>
    </defs>
    {inner_svg}
  </svg>
  <figcaption>Overview synthesized directly from quality-filtered {html.escape(gene)} variant scores ({direction} signal in {html.escape(most_shifted['name'])}){', paired with SpliceAI-filtered ClinVar control separation' if has_clinvar_panel else ''}.</figcaption>
</figure>
"""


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
    zoom_buttons = [{"label": "Full protein", "start": None, "end": None}]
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
<section id="interactive-3d-viewer" class="viewer-stage">
  <div class="stage-head">
    <h3 class="stage-title">Interactive 3D structure explorer — {html.escape(gene)}</h3>
    <span class="stage-hint">Drag to rotate, scroll to zoom, switch structures or color layers</span>
  </div>
  <div class="viewer-controls">
    <div class="ctrl-row"><span class="ctrl-label">Structure</span><div class="seg-group" role="group" aria-label="Structure">{struct_btns}</div></div>
    <div class="ctrl-row">
      <span class="ctrl-label">Color layer</span>
      <div class="seg-group" role="group" aria-label="Color layer">
        <button class="vbtn layer-btn active" data-layer="score">Mean DMS score</button>
        <button class="vbtn layer-btn" data-layer="domains">Domains</button>
        <button class="vbtn layer-btn" data-layer="clinvar">ClinVar ≥{min_stars}★ P/LP &amp; B/LB</button>
        <button class="vbtn layer-btn" data-layer="clusters">Clusters</button>
        <button class="vbtn layer-btn" data-layer="am">AlphaMissense</button>
      </div>
    </div>
    <div class="ctrl-row"><span class="ctrl-label">Zoom</span><div class="seg-group" role="group" aria-label="Zoom">{zoom_btns_html}</div></div>
  </div>
  <div id="viewer3d" class="viewer-canvas"></div>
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
    overview_svg_html: str = "",
) -> str:
    """Zero-dependency Markdown-to-HTML converter supporting clickable links, tables, figures, SVG & 3D placeholder."""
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
                out.append("</tbody></table></div>")
                in_table = False
            _close_lists()
            if viewer_html:
                out.append(viewer_html)
            i += 1
            continue

        if ln == "<!-- OVERVIEW_SVG -->":
            if in_table:
                out.append("</tbody></table></div>")
                in_table = False
            _close_lists()
            if overview_svg_html:
                out.append(overview_svg_html)
            i += 1
            continue

        if not ln:
            if in_table:
                out.append("</tbody></table></div>")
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
                out.append('<div class="table-scroll"><table><thead><tr>' + "".join(f"<th>{_inline(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
                if i + 1 < len(lines) and set(lines[i + 1].replace("|", "").replace(":", "").replace("-", "").strip()) == set():
                    i += 2
                    continue
            else:
                out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            i += 1
            continue
        elif in_table:
            out.append("</tbody></table></div>")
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
            p_cls = ' class="table-caption"' if re.match(r"^\*\*(Table \d+\.|Supplementary Table|Construct vs\. MANE Select|Multi-Tile Assembly|Tile Junction)", ln) else ""
            out.append(f"<p{p_cls}>{_inline(ln)}</p>")
        i += 1

    if in_table:
        out.append("</tbody></table></div>")
    _close_lists()
    return "\n".join(out)


def _render_html_report(
    *,
    title: str,
    md_text: str,
    figure_paths: dict[str, dict[str, str]],
    viewer_html: str,
    overview_svg_html: str = "",
    kpi_items: list[dict[str, str]] | None = None,
) -> str:
    body_html = _md_to_simple_html(
        md_text,
        figure_paths,
        viewer_html=viewer_html,
        overview_svg_html=overview_svg_html,
    )

    # Extract masthead H1 + metadata ledger from top of rendered body
    h1_html = html.escape(title)
    meta_html = ""
    m_head = re.match(r"^\s*<h1>(.*?)</h1>\s*<p>(.*?)</p>\s*<hr\s*/?>\s*", body_html, flags=re.S)
    if m_head:
        h1_html = m_head.group(1)
        meta_html = m_head.group(2)
        body_html = body_html[m_head.end():]

    # Build sticky left-rail TOC from H2 headings
    h2_matches = re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body_html)
    toc_links = "\n      ".join(
        f'<a class="toc-link" href="#{hid}" data-target="{hid}">{re.sub(r"<[^>]+>", "", htxt)}</a>'
        for hid, htxt in h2_matches
    )

    # Build contextual top-bar shortcut links (only for sections actually present)
    top_links: list[str] = []
    if viewer_html:
        top_links.append('<a href="#interactive-3d-viewer">3D explorer</a>')
    for hid, htxt in h2_matches:
        plain = re.sub(r"<[^>]+>", "", htxt).lower()
        if "clinical" in plain:
            top_links.append(f'<a href="#{hid}">ClinVar</a>')
        elif "supplementary" in plain:
            top_links.append(f'<a href="#{hid}">Table S1</a>')
        elif "references" in plain:
            top_links.append(f'<a href="#{hid}">References</a>')
    top_links_html = "\n        ".join(top_links)

    kpi_html = ""
    if kpi_items:
        cards = "".join(
            f'<div class="kpi-item">'
            f'<div class="kpi-label">{html.escape(k["label"])}</div>'
            f'<div class="kpi-value">{html.escape(k["value"])}</div>'
            f'<div class="kpi-note">{html.escape(k["note"])}</div>'
            f"</div>"
            for k in kpi_items
        )
        kpi_html = f'<div class="kpi-ledger">{cards}</div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{html.escape(title)}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap" rel="stylesheet"/>
  <style>
    :root {{
      --ground: #FFFFFF;
      --surface-subtle: #F7F8FA;
      --ink: #111111;
      --ink-secondary: #575B5F;
      --hairline: #D8DCE0;
      --hairline-strong: #111111;
      --accent: #1D7AAB;
      --accent-dark: #176082;
      --rose: #943744;

      --font-serif: "Newsreader", "Iowan Old Style", "Palatino Linotype", Georgia, serif;
      --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, monospace;

      --text-heading: 1.375rem;
      --text-body: 1.0625rem;
      --text-sm: 0.875rem;
    }}

    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background: var(--ground);
      color: var(--ink);
      font-family: var(--font-serif);
      font-size: var(--text-body);
      line-height: 1.68;
      -webkit-font-smoothing: antialiased;
    }}

    .topbar {{
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(255, 255, 255, 0.94);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--hairline);
    }}
    .topbar-inner {{
      max-width: 1240px;
      margin: 0 auto;
      padding: 12px 32px;
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 20px;
      font-family: var(--font-sans);
    }}
    .wordmark {{
      font-size: 1rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--ink);
      text-decoration: none;
      white-space: nowrap;
    }}
    .wordmark span {{
      font-weight: 400;
      color: var(--ink-secondary);
      margin-left: 8px;
    }}
    .top-links {{
      display: flex;
      align-items: center;
      gap: 20px;
      font-size: var(--text-sm);
    }}
    .top-links a {{
      color: var(--ink-secondary);
      text-decoration: none;
      white-space: nowrap;
      transition: color 160ms cubic-bezier(0.22, 1, 0.36, 1);
    }}
    .top-links a:hover {{ color: var(--ink); }}

    .page-grid {{
      max-width: 1240px;
      margin: 0 auto;
      padding: 40px 32px 96px 32px;
      display: grid;
      grid-template-columns: 210px minmax(0, 1fr);
      gap: 56px;
      align-items: start;
    }}

    .toc-rail {{
      position: sticky;
      top: 72px;
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      border-right: 1px solid var(--hairline);
      padding-right: 20px;
    }}
    .toc-heading {{
      font-weight: 600;
      color: var(--ink);
      margin-bottom: 10px;
    }}
    .toc-link {{
      display: block;
      padding: 5px 0 5px 10px;
      margin-left: -12px;
      color: var(--ink-secondary);
      text-decoration: none;
      line-height: 1.38;
      border-left: 2px solid transparent;
      transition: color 160ms cubic-bezier(0.22, 1, 0.36, 1), border-color 160ms cubic-bezier(0.22, 1, 0.36, 1);
    }}
    .toc-link:hover {{ color: var(--ink); }}
    .toc-link.active {{
      color: var(--accent-dark);
      font-weight: 600;
      border-left-color: var(--accent);
    }}

    .manuscript {{
      min-width: 0;
      max-width: 920px;
    }}

    .masthead {{
      padding-bottom: 24px;
      border-bottom: 1.5px solid var(--hairline-strong);
      margin-bottom: 32px;
    }}
    .masthead h1 {{
      margin: 0 0 14px 0;
      font-family: var(--font-serif);
      font-size: clamp(2.1rem, 3.6vw, 2.9rem);
      font-weight: 500;
      line-height: 1.08;
      letter-spacing: -0.028em;
      color: var(--ink);
    }}
    .meta-ledger {{
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      color: var(--ink-secondary);
      line-height: 1.55;
      font-variant-numeric: tabular-nums;
    }}
    .meta-ledger strong {{ color: var(--ink); font-weight: 600; }}
    .meta-ledger a {{ color: var(--accent-dark); text-decoration: none; border-bottom: 1px solid rgba(29, 122, 171, 0.3); }}
    .meta-ledger a:hover {{ border-bottom-color: var(--accent-dark); }}

    .kpi-ledger {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 0;
      margin: 24px 0 0 0;
      padding-top: 18px;
      border-top: 1px solid var(--hairline);
      font-family: var(--font-sans);
    }}
    .kpi-item {{ padding-right: 18px; }}
    .kpi-item + .kpi-item {{
      padding-left: 18px;
      border-left: 1px solid var(--hairline);
    }}
    .kpi-label {{
      font-size: var(--text-sm);
      color: var(--ink-secondary);
      margin-bottom: 4px;
    }}
    .kpi-value {{
      font-size: var(--text-heading);
      font-weight: 600;
      letter-spacing: -0.02em;
      color: var(--ink);
      font-variant-numeric: tabular-nums;
      line-height: 1.2;
    }}
    .kpi-note {{
      font-size: var(--text-sm);
      color: var(--ink-secondary);
      margin-top: 3px;
      font-variant-numeric: tabular-nums;
    }}

    .manuscript h2 {{
      font-family: var(--font-sans);
      font-size: var(--text-heading);
      font-weight: 600;
      letter-spacing: -0.02em;
      color: var(--ink);
      margin: 52px 0 16px 0;
      padding-top: 20px;
      border-top: 1px solid var(--hairline);
      scroll-margin-top: 72px;
    }}
    .manuscript > h2:first-of-type {{
      margin-top: 0;
      padding-top: 0;
      border-top: none;
    }}
    .manuscript h3 {{
      font-family: var(--font-sans);
      font-size: var(--text-body);
      font-weight: 600;
      color: var(--ink);
      margin: 30px 0 10px 0;
      scroll-margin-top: 72px;
    }}
    .manuscript p,
    .manuscript ul,
    .manuscript ol {{
      max-width: 65ch;
      font-size: var(--text-body);
      margin: 0 0 1.05em 0;
    }}
    .manuscript ul, .manuscript ol {{ padding-left: 1.35em; }}
    .manuscript li {{ margin-bottom: 0.45em; }}
    .manuscript a {{
      color: var(--accent-dark);
      text-decoration: underline;
      text-decoration-color: rgba(29, 122, 171, 0.35);
      text-underline-offset: 2px;
      transition: text-decoration-color 160ms cubic-bezier(0.22, 1, 0.36, 1);
    }}
    .manuscript a:hover {{ text-decoration-color: var(--accent-dark); }}

    code {{
      font-family: var(--font-mono);
      font-size: 0.85em;
      color: var(--ink);
      background: var(--surface-subtle);
      padding: 1px 5px;
      border-radius: 3px;
    }}

    .callout-warn, .callout-ok {{
      max-width: 65ch;
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      line-height: 1.55;
      padding: 10px 0 10px 16px;
      margin: 20px 0 24px 0;
      background: transparent;
    }}
    .callout-warn {{ border-left: 2.5px solid var(--rose); color: var(--ink); }}
    .callout-warn strong {{ color: var(--rose); }}
    .callout-ok {{ border-left: 2.5px solid var(--accent); color: var(--ink); }}

    .table-caption {{
      max-width: none !important;
      font-family: var(--font-sans);
      font-size: var(--text-sm) !important;
      color: var(--ink);
      margin: 28px 0 8px 0 !important;
    }}
    .table-scroll {{
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      margin: 0 0 32px 0;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      line-height: 1.45;
      font-variant-numeric: tabular-nums;
      border-top: 1.5px solid var(--hairline-strong);
      border-bottom: 1.5px solid var(--hairline-strong);
    }}
    th {{
      text-align: left;
      font-weight: 600;
      color: var(--ink);
      padding: 9px 12px 9px 0;
      border-bottom: 1px solid var(--hairline-strong);
      background: transparent;
      white-space: nowrap;
    }}
    td {{
      padding: 8px 12px 8px 0;
      border-bottom: 1px solid var(--hairline);
      color: var(--ink);
      vertical-align: top;
    }}
    tbody tr:last-child td {{ border-bottom: none; }}

    figure {{
      margin: 32px 0 36px 0;
      padding: 0;
      text-align: left;
    }}
    figure img {{
      display: block;
      max-width: 100%;
      height: auto;
      border: none;
      border-radius: 0;
      background: var(--ground);
    }}
    figcaption {{
      margin-top: 10px;
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      line-height: 1.5;
      color: var(--ink-secondary);
      max-width: 78ch;
    }}
    .rv-figure {{
      margin: 28px 0 36px 0;
      padding: 20px 0 24px 0;
      border-top: 1px solid var(--hairline);
      border-bottom: 1px solid var(--hairline);
    }}
    .rv-title {{
      font-family: var(--font-sans);
      font-size: var(--text-body);
      font-weight: 600;
      color: var(--ink);
      margin-bottom: 14px;
      letter-spacing: -0.01em;
    }}

    .viewer-stage {{
      margin: 36px 0 40px 0;
      padding: 22px 0 24px 0;
      border-top: 1.5px solid var(--hairline-strong);
      border-bottom: 1px solid var(--hairline);
      font-family: var(--font-sans);
    }}
    .stage-head {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px 16px;
      margin-bottom: 14px;
    }}
    .stage-title {{
      margin: 0 !important;
      font-size: var(--text-body);
      font-weight: 600;
      color: var(--ink);
    }}
    .stage-hint {{ font-size: var(--text-sm); color: var(--ink-secondary); }}
    .viewer-controls {{ display: flex; flex-direction: column; gap: 10px; margin-bottom: 16px; }}
    .ctrl-row {{ display: flex; flex-wrap: nowrap; align-items: center; gap: 8px 12px; min-width: 0; }}
    .ctrl-label {{ font-size: var(--text-sm); font-weight: 500; color: var(--ink-secondary); min-width: 78px; flex-shrink: 0; }}
    .seg-group {{
      display: inline-flex;
      flex-wrap: nowrap;
      max-width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      border: 1px solid var(--hairline);
      border-radius: 6px;
      background: var(--ground);
    }}
    .vbtn {{
      appearance: none;
      background: transparent;
      border: none;
      border-right: 1px solid var(--hairline);
      color: var(--ink-secondary);
      padding: 5px 10px;
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      font-weight: 500;
      white-space: nowrap;
      flex-shrink: 0;
      cursor: pointer;
      transition: background-color 160ms cubic-bezier(0.22, 1, 0.36, 1), color 160ms cubic-bezier(0.22, 1, 0.36, 1);
    }}
    .vbtn:last-child {{ border-right: none; }}
    .vbtn:hover {{ background: var(--surface-subtle); color: var(--ink); }}
    .vbtn.active {{ background: var(--ink); color: var(--ground); font-weight: 600; }}
    .viewer-canvas {{
      width: 100%;
      height: 500px;
      position: relative;
      background: var(--ground);
      border-top: 1px solid var(--hairline);
      border-bottom: 1px solid var(--hairline);
    }}
    .viewer-legend {{
      margin-top: 12px;
      font-size: var(--text-sm);
      color: var(--ink-secondary);
      display: flex;
      flex-wrap: wrap;
      gap: 6px 12px;
      align-items: center;
    }}
    .swatch {{ display: inline-block; width: 11px; height: 11px; border-radius: 2px; vertical-align: middle; margin-right: 4px; }}
    hr {{ border: none; border-top: 1px solid var(--hairline); margin: 32px 0; }}

    @media (max-width: 1020px) {{
      .page-grid {{ grid-template-columns: 1fr; gap: 24px; padding: 28px 20px 64px 20px; }}
      .toc-rail {{ position: static; border-right: none; border-bottom: 1px solid var(--hairline); padding: 0 0 14px 0; display: flex; flex-wrap: wrap; gap: 4px 16px; }}
      .toc-heading {{ width: 100%; margin-bottom: 4px; }}
      .toc-link {{ border-left: none; padding-left: 0; margin-left: 0; }}
    }}
    @media (max-width: 680px) {{
      .topbar-inner {{ padding: 10px 16px; gap: 12px; align-items: center; }}
      .wordmark span {{ display: none; }}
      .top-links {{ gap: 12px; overflow-x: auto; white-space: nowrap; -webkit-overflow-scrolling: touch; }}
      .ctrl-row {{ flex-direction: column; align-items: flex-start; gap: 6px; }}
      .kpi-ledger {{ grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 16px; }}
      .kpi-item:nth-child(3) {{ padding-left: 0; border-left: none; }}
      .viewer-canvas {{ height: 360px; }}
    }}
    @media (prefers-reduced-motion: reduce) {{
      html {{ scroll-behavior: auto; }}
      * {{ transition: none !important; animation: none !important; }}
    }}
    @media print {{
      .topbar, .toc-rail {{ display: none !important; }}
      .page-grid {{ display: block; padding: 0; }}
      .manuscript {{ max-width: none; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="wordmark" href="#">Fowler Lab <span>Variant Effect Map Report</span></a>
      <nav class="top-links" aria-label="Report shortcuts">
        {top_links_html}
      </nav>
    </div>
  </header>

  <div class="page-grid">
    <aside class="toc-rail" aria-label="Contents">
      <div class="toc-heading">Contents</div>
      {toc_links}
    </aside>

    <main class="manuscript">
      <header class="masthead">
        <h1>{h1_html}</h1>
        {f'<div class="meta-ledger">{meta_html}</div>' if meta_html else ''}
        {kpi_html}
      </header>
      {body_html}
    </main>
  </div>

  <script>
    (function() {{
      var links = Array.from(document.querySelectorAll('.toc-link'));
      var targets = links.map(function(a) {{ return document.getElementById(a.dataset.target); }}).filter(Boolean);
      if (!('IntersectionObserver' in window) || !targets.length) return;
      var obs = new IntersectionObserver(function(entries) {{
        entries.forEach(function(e) {{
          if (e.isIntersecting) {{
            links.forEach(function(a) {{ a.classList.toggle('active', a.dataset.target === e.target.id); }});
          }}
        }});
      }}, {{ rootMargin: '-12% 0px -72% 0px' }});
      targets.forEach(function(t) {{ obs.observe(t); }});
    }})();
  </script>
</body>
</html>
"""
