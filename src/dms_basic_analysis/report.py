"""Generate the Variant Effect Map Report (Markdown + self-contained interactive HTML)."""

from __future__ import annotations

import base64
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from dms_basic_analysis.config import AnalysisConfig, ProjectLayout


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
    """Build <GENE>_variant_effect_map_report.md and self-contained .html."""
    gene = cfg.protein.gene or "TARGET"
    up = annotation_summary.get("uniprot") or {}
    st = annotation_summary.get("structure") or {}
    cv = annotation_summary.get("clinvar") or {}
    gn = annotation_summary.get("gnomad") or {}
    vep = annotation_summary.get("vep") or {}
    narrative = _load_narrative(cfg.report.narrative_file)

    prot_len = int(up.get("length") or pos_df["position"].max())
    n_mis = int((clean_df["variant_category"] == "missense").sum())
    n_syn = int((clean_df["variant_category"] == "synonymous").sum())
    n_del = int((clean_df["variant_category"] == "3nt deletion").sum())
    n_non = int((clean_df["variant_category"] == "nonsense").sum())
    theo_mis = prot_len * 19
    cov_pct = 100.0 * n_mis / max(theo_mis, 1)
    pos_scored = int((pos_df["n_missense"] > 0).sum())

    syn_t = filter_audit.get("synonymous_thresholds") or {}
    low_cut = syn_t.get("lower_cutoff")
    frac_mis_low = (
        100.0 * float((clean_df.loc[clean_df["variant_category"] == "missense", "score_clean"] < low_cut).mean())
        if low_cut is not None and n_mis > 0
        else None
    )

    title = cfg.report.title or f"{gene} Variant Effect Map Report ({cfg.assay.assay_type})"
    date_str = datetime.now().strftime("%Y-%m-%d")

    # Helper for relative markdown image path from report/
    def _md_img(key: str, caption: str) -> str:
        p_str = (figure_paths.get(key) or {}).get("png")
        if not p_str:
            return ""
        rel = Path("../figures") / Path(p_str).name
        return f"![{caption}]({rel.as_posix()})\n\n*{caption}*\n"

    # Build Markdown sections
    md: list[str] = [
        f"# {title}",
        "",
        f"**Gene:** `{gene}` (UniProt `{up.get('uniprot_id', '—')}`, {prot_len} aa) · "
        f"**Assay:** `{cfg.assay.assay_type}` (`{cfg.assay.condition}`) · "
        f"**Construct:** {cfg.assay.construct_tag or '—'} · "
        f"**Generated:** {date_str}",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
    ]

    if narrative.get("executive_summary"):
        md.append(str(narrative["executive_summary"]).strip())
        md.append("")

    md.extend(
        [
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Scored variants (post-filter) | **{filter_audit['n_output_variants']:,}** ({n_mis:,} missense, {n_syn:,} synonymous, {n_del:,} 3-nt del, {n_non:,} nonsense) |",
            f"| Missense coverage | **{cov_pct:.1f}%** ({n_mis:,} / {theo_mis:,}; {pos_scored}/{prot_len} positions) |",
            f"| Replicates kept / excluded | Kept: `{filter_audit.get('kept_replicates')}` · Excluded: `{filter_audit.get('excluded_replicates') or 'none'}` |",
            f"| Kept-replicate correlation | Mean Pearson *r* = **{_fmt_num(filter_audit.get('kept_pairwise_pearson_mean'))}** · Spearman *ρ* = **{_fmt_num(filter_audit.get('kept_pairwise_spearman_mean'))}** |",
            f"| Synonymous 2.5–97.5% range | {_fmt_num(syn_t.get('lower_cutoff'))} – {_fmt_num(syn_t.get('upper_cutoff'))} (median {_fmt_num(syn_t.get('synonymous_median'))}; {_fmt_num(frac_mis_low, 1, '%')} of missense score low) |",
            f"| Structure–function | Score vs RSA *ρ* = **{_fmt_num(st.get('spearman_score_vs_rsa'))}** (*p* = {_fmt_p(st.get('p_score_vs_rsa'))}); Buried med = {_fmt_num(st.get('buried_median_score'))} vs Exposed = {_fmt_num(st.get('exposed_median_score'))} |",
            f"| ClinVar (≥{cv.get('min_stars', 2)}★ missense) | {cv.get('n_plp', 0)} P/LP (med {_fmt_num(cv.get('plp_median'))}) vs {cv.get('n_blb', 0)} B/LB (med {_fmt_num(cv.get('blb_median'))}); AUROC = **{_fmt_num(cv.get('auroc_plp_vs_blb') or cv.get('auroc_plp_vs_syn'))}** |",
            f"| gnomAD v4 missense | {gn.get('n_observed_in_gnomad', 0):,} observed ({_fmt_num(100*(gn.get('frac_observed_in_gnomad') or 0), 1, '%')}); pLI = {_fmt_num((gn.get('constraint') or {}).get('pLI'), 2)}, LOEUF = {_fmt_num((gn.get('constraint') or {}).get('oe_lof_upper'), 2)} |",
            f"| Variant effect predictors | AlphaMissense *ρ* = **{_fmt_num((vep.get('alphamissense') or {}).get('spearman_rho'))}** (n={(vep.get('alphamissense') or {}).get('n', 0):,}); REVEL *ρ* = **{_fmt_num((vep.get('revel') or {}).get('spearman_rho'))}** (n={(vep.get('revel') or {}).get('n', 0):,}) |",
            "",
        ]
    )

    # Section 2: Protein Background & Assay
    md.extend(["## 2. Protein Background & Assay", ""])
    if narrative.get("protein_background"):
        md.append(str(narrative["protein_background"]).strip())
        md.append("")
    elif up.get("function_summary"):
        md.append(str(up["function_summary"]).strip())
        md.append("")

    if narrative.get("assay_interpretation"):
        md.append("### Assay Design & What It Resolves")
        md.append("")
        md.append(str(narrative["assay_interpretation"]).strip())
        md.append("")
    else:
        md.append(
            f"This dataset measures **{cfg.assay.assay_type}** (`{cfg.assay.condition}`) for **{gene}** "
            f"({cfg.assay.construct_tag or 'tagged construct'}) in {cfg.assay.cell_line} cells. "
            f"Scores are normalized to wild type (`WT = {cfg.assay.wt_expected:.1f}`), where lower values indicate "
            f"reduced steady-state protein abundance (destabilization, misfolding, or accelerated degradation)."
        )
        md.append("")

    # Domain table
    domains = up.get("domains") or []
    if domains:
        md.extend(
            [
                "**Annotated protein domains:**",
                "",
                "| Domain | Residues | Source |",
                "| :--- | :--- | :--- |",
            ]
        )
        for d in domains:
            md.append(f"| {d['name']} | {d['start']}–{d['end']} | {d.get('source', 'Annotated')} |")
        md.append("")

    # Section 3: Data Quantity & Quality
    md.extend(["## 3. Data Quantity, Quality & Filtering", ""])
    excl_reps = filter_audit.get("excluded_replicates") or []
    if excl_reps:
        md.append(
            f"**Filtering decision:** Replicate(s) `{excl_reps}` were excluded prior to final score aggregation. "
        )
        for item in filter_audit.get("auto_flagged_replicates") or []:
            md.append(f"- *Auto-flagged:* {item['reason']}")
        md.append("")
    else:
        md.append(
            f"All {len(filter_audit.get('kept_replicates') or [])} biological replicates passed correlation QC and were retained."
        )
        md.append("")

    if narrative.get("data_quality_notes"):
        md.append(str(narrative["data_quality_notes"]).strip())
        md.append("")

    # Pairwise correlations table
    if filter_audit.get("pairwise_pearson"):
        md.extend(
            [
                "| Replicate Pair | Pearson *r* | Spearman *ρ* | Status |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for k_pair, r_v in filter_audit["pairwise_pearson"].items():
            rho_v = (filter_audit.get("pairwise_spearman") or {}).get(k_pair)
            pair_reps = [int(t.replace("rep", "")) for t in k_pair.split("_vs_")]
            status = "Excluded" if any(r in excl_reps for r in pair_reps) else "Kept"
            md.append(f"| {k_pair.replace('_', ' ')} | {_fmt_num(r_v)} | {_fmt_num(rho_v)} | {status} |")
        md.append("")

    md.append(_md_img("01_qc_replicates", f"Figure 1. {gene} replicate correlations, positional missense coverage, and barcode support."))

    # Section 4: Variant Effect Landscape & Structure–Function (incl. Position Clustering)
    md.extend(
        [
            "## 4. Variant Effect Landscape, Structure–Function & Position Clustering",
            "",
            _md_img("02_heatmap_domains", f"Figure 2. {gene} domain-annotated substitution heatmap with secondary structure and positional mean score."),
        ]
    )
    if narrative.get("structure_function_notes"):
        md.append(str(narrative["structure_function_notes"]).strip())
        md.append("")

    if st.get("domain_summary"):
        md.extend(
            [
                "### Domain-Level Structural & Tolerance Summary",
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

    md.append(_md_img("06_structure_function", f"Figure 3. {gene} structure–function relationships (RSA, burial, pLDDT, domains) and 3D score projections."))

    if cluster_summary and cluster_summary.get("clusters"):
        md.extend(
            [
                "### Position Substitution-Profile Clustering",
                "",
                f"Hierarchical Ward clustering of positions by their 20-amino-acid substitution profiles identified "
                f"**k = {cluster_summary['optimal_k']}** distinct positional archetypes "
                f"(silhouette = {_fmt_num((cluster_summary.get('silhouette_by_k') or {}).get(cluster_summary['optimal_k']))}).",
                "",
                "| Cluster | Archetype Interpretation | Positions | Mean Score | Hydrophobic | Polar/Charged | Proline | % Buried | Mean pLDDT | Mean AM | ClinVar P/LP | Representative Sites |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for c in cluster_summary["clusters"]:
            bur_s = f"{100*c['frac_buried']:.0f}%" if c.get("frac_buried") is not None else "—"
            md.append(
                f"| **C{c['cluster_id']}** | {c['label']} | {c['n_positions']} | {_fmt_num(c['mean_score'])} | "
                f"{_fmt_num(c['mean_hydrophobic_score'])} | {_fmt_num(c['mean_polar_charged_score'])} | "
                f"{_fmt_num(c.get('mean_proline_score'))} | {bur_s} | {_fmt_num(c.get('mean_plddt'), 1)} | "
                f"{_fmt_num(c.get('mean_alphamissense'))} | {c.get('n_clinvar_plp', 0)} | "
                f"`{', '.join(c.get('example_positions') or [])}` |"
            )
        md.append("")
        if narrative.get("clustering_notes"):
            md.append(str(narrative["clustering_notes"]).strip())
            md.append("")
        md.append(_md_img("07_position_clustering", f"Figure 4. {gene} position substitution-profile clustering, PCA, structural enrichment, and sequence layout."))

    # Section 5: Human & Clinical Variants (ClinVar + gnomAD)
    md.extend(["## 5. Human & Clinical Variants (ClinVar & gnomAD)", ""])
    if narrative.get("clinical_variants_notes"):
        md.append(str(narrative["clinical_variants_notes"]).strip())
        md.append("")

    c1 = cv.get("counts_ge_1star") or {}
    dir_note = (
        "elevated-signal / gain-of-signal tail (`> syn 97.5%`)"
        if cv.get("effect_direction") == "high"
        else "low-abundance tail (`< syn 2.5%`)"
    )
    vus_abn_val = cv.get("vus_high_fraction") if cv.get("effect_direction") == "high" else cv.get("vus_low_fraction")
    md.extend(
        [
            f"### ClinVar Missense Classification (Primary Filter: ≥{cv.get('min_stars', 2)}★)",
            "",
            f"- **≥{cv.get('min_stars', 2)}★ scored missense variants:** **{cv.get('n_plp', 0)}** P/LP (median {_fmt_num(cv.get('plp_median'))}), "
            f"**{cv.get('n_blb', 0)}** B/LB (median {_fmt_num(cv.get('blb_median'))}), "
            f"**{cv.get('n_vus', 0)}** VUS (median {_fmt_num(cv.get('vus_median'))}; "
            f"{_fmt_num(100*(vus_abn_val or 0), 1, '%') if vus_abn_val is not None else '—'} score in the {dir_note}).",
            f"- **Separation & evidence strength ({cv.get('effect_direction', 'low')} direction):** AUROC (P/LP vs B/LB) = **{_fmt_num(cv.get('auroc_plp_vs_blb'))}** "
            f"(P/LP vs synonymous = {_fmt_num(cv.get('auroc_plp_vs_syn'))}), "
            f"Mann-Whitney *p* = {_fmt_p(cv.get('mwu_p_plp_vs_blb'))}, "
            f"sensitivity = {_fmt_num(100*(cv.get('sensitivity_at_syn_cutoff') or 0), 1, '%') if cv.get('sensitivity_at_syn_cutoff') is not None else '—'}, "
            f"specificity = {_fmt_num(100*(cv.get('specificity_at_syn_cutoff') or 0), 1, '%') if cv.get('specificity_at_syn_cutoff') is not None else '—'}, "
            f"OddsPath (Pathogenic) = {_fmt_num(cv.get('oddspath_pathogenic'), 2)}.",
            f"- *For reference (≥1★ including single-submitter/conflicting):* {c1.get('P/LP', 0)} P/LP (med {_fmt_num(cv.get('ge_1star_plp_median'))}), "
            f"{c1.get('B/LB', 0)} B/LB (med {_fmt_num(cv.get('ge_1star_blb_median'))}), "
            f"{c1.get('VUS', 0)} VUS, {c1.get('Conflicting', 0)} Conflicting "
            f"(≥1★ AUROC = {_fmt_num(cv.get('ge_1star_auroc_plp_vs_blb'))}, MWU *p* = {_fmt_p(cv.get('ge_1star_mwu_p'))}).",
            "",
            _md_img("03_class_clinvar_histogram", f"Figure 5. {gene} variant effect distributions by mutation class and ClinVar ≥{cv.get('min_stars', 2)}★ missense overlay."),
        ]
    )

    # List notable ClinVar >=2* P/LP variants in a concise table
    mis = clean_df[clean_df["variant_category"] == "missense"].copy()
    cv_plp = mis[(mis["clinvar_stars"].fillna(-1) >= cv.get("min_stars", 2)) & (mis["clinvar_class"] == "P/LP")].sort_values("score_clean")
    if not cv_plp.empty:
        md.extend(
            [
                f"**Scored ClinVar ≥{cv.get('min_stars', 2)}★ P/LP missense variants (showing up to 20):**",
                "",
                "| Variant | Domain | Score | Class | Stars | AlphaMissense | REVEL | gnomAD AF |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in cv_plp.head(20).itertuples(index=False):
            af_v = getattr(r, "gnomad_af", 0.0)
            af_s = f"{af_v:.2e}" if (af_v and af_v > 0) else "0"
            md.append(
                f"| `{r.variant}` | {getattr(r, 'domain', '—')} | {_fmt_num(r.score_clean)} | "
                f"{getattr(r, 'classification_clean', '—')} | {int(r.clinvar_stars)}★ | "
                f"{_fmt_num(getattr(r, 'am_pathogenicity', None))} | {_fmt_num(getattr(r, 'revel_score', None))} | {af_s} |"
            )
        md.append("")

    # gnomAD subsection
    c_gn = gn.get("constraint") or {}
    md.extend(
        [
            "### Population Variation (gnomAD v4)",
            "",
            f"- **Gene constraint:** pLI = **{_fmt_num(c_gn.get('pLI'), 3)}**, LOEUF = **{_fmt_num(c_gn.get('oe_lof_upper'), 3)}**, "
            f"missense Z = **{_fmt_num(c_gn.get('mis_z'), 2)}** (o/e mis = {_fmt_num(c_gn.get('oe_mis'), 3)}).",
            f"- **Population overlap:** **{gn.get('n_observed_in_gnomad', 0):,}** / {gn.get('n_missense_scored', 0):,} scored missense variants "
            f"({_fmt_num(100*(gn.get('frac_observed_in_gnomad') or 0), 1, '%')}) appear in gnomAD v4 "
            f"(observed median = {_fmt_num(gn.get('observed_median_score'))} vs absent median = {_fmt_num(gn.get('absent_median_score'))}; "
            f"MWU *p* = {_fmt_p(gn.get('mwu_p_observed_vs_absent'))}; score vs log10(AF) *ρ* = {_fmt_num(gn.get('spearman_score_vs_log10_af'))}).",
            "",
        ]
    )
    if gn.get("tier_summary"):
        md.extend(
            [
                "| gnomAD v4 AF Tier | Scored Missense | Median Score | % Low Abundance |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for t in gn["tier_summary"]:
            fl = f"{100*t['frac_low']:.1f}%" if t.get("frac_low") is not None else "—"
            md.append(f"| {t['tier']} | {t['n']:,} | {_fmt_num(t['median_score'])} | {fl} |")
        md.append("")
    md.append(_md_img("04_gnomad_human_variants", f"Figure 6. {gene} abundance scores versus gnomAD v4 allele frequencies and frequency tiers."))

    # Section 6: Variant Effect Predictors (AlphaMissense & REVEL)
    am_s = vep.get("alphamissense") or {}
    rev_s = vep.get("revel") or {}
    am_q = am_s.get("quadrants") or {}
    rev_q = rev_s.get("quadrants") or {}
    md.extend(
        [
            "## 6. Variant Effect Predictors (AlphaMissense & REVEL)",
            "",
            "| Predictor | Scored Missense Matched | Spearman *ρ* | Pearson *r* | Concordant LoF (Low Abund + High VEP) | Discordant Non-Destabilizing (WT Abund + High VEP) | Concordant Benign | Low Abund + Low VEP |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **AlphaMissense** (all 19×L; ≥0.564) | {am_s.get('n', 0):,} | **{_fmt_num(am_s.get('spearman_rho'))}** | {_fmt_num(am_s.get('pearson_r'))} | "
            f"{am_q.get('concordant_lof_destabilizing', 0):,} | {am_q.get('discordant_pred_pathogenic_wt_abundance', 0):,} | "
            f"{am_q.get('concordant_benign', 0):,} | {am_q.get('discordant_low_abundance_pred_benign', 0):,} |",
            f"| **REVEL** (SNV-accessible; ≥0.75) | {rev_s.get('n', 0):,} | **{_fmt_num(rev_s.get('spearman_rho'))}** | {_fmt_num(rev_s.get('pearson_r'))} | "
            f"{rev_q.get('concordant_lof_destabilizing', 0):,} | {rev_q.get('discordant_pred_pathogenic_wt_abundance', 0):,} | "
            f"{rev_q.get('concordant_benign', 0):,} | {rev_q.get('discordant_low_abundance_pred_benign', 0):,} |",
            "",
            f"*Direct AlphaMissense vs. REVEL correlation on overlapping SNV-accessible variants (n={vep.get('n_both_am_and_revel', 0):,}):* "
            f"Spearman *ρ* = **{_fmt_num(vep.get('alphamissense_vs_revel_spearman'))}**.",
            "",
        ]
    )
    if narrative.get("vep_notes"):
        md.append(str(narrative["vep_notes"]).strip())
        md.append("")

    top_disc = am_s.get("top_non_destabilizing_predicted_pathogenic_positions") or []
    if top_disc:
        md.extend(
            [
                "**Top positions predicted pathogenic by AlphaMissense (≥0.564) yet retaining WT-like abundance (candidate catalytic, binding, or regulatory sites):**",
                "",
                "| Residue | Domain | Discordant Substitutions | Mean Abundance Score | Mean AlphaMissense |",
                "| :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for drow in top_disc[:10]:
            md.append(
                f"| `{drow['residue']}` | {drow['domain']} | {drow['n_discordant']} | "
                f"{_fmt_num(drow['mean_score'])} | {_fmt_num(drow['mean_vep'])} |"
            )
        md.append("")
    md.append(_md_img("05_vep_predictors", f"Figure 7. {gene} abundance scores versus AlphaMissense and REVEL, highlighting non-destabilizing predicted-pathogenic hotspots."))

    # Section 7: Caveats, Next Steps & Key References
    md.extend(["## 7. Caveats & Recommended Next Steps", ""])
    if narrative.get("caveats_and_next_steps"):
        md.append(str(narrative["caveats_and_next_steps"]).strip())
        md.append("")
    else:
        md.append(
            "- Abundance assays directly identify misfolding/destabilizing loss-of-function variants, "
            "but non-destabilizing functional variants (e.g., DNA-binding, catalytic, or protein–protein interaction interface disruptions) "
            "often remain WT-like in abundance and require orthogonal functional or interaction assays.\n"
        )

    refs = narrative.get("references") or []
    if refs:
        md.extend(["## 8. Key Literature References", ""])
        for idx, ref in enumerate(refs, start=1):
            md.append(f"{idx}. {ref}")
        md.append("")

    md_path = layout.report / f"{gene}_variant_effect_map_report.md"
    md_text = "\n".join(md)
    md_path.write_text(md_text, encoding="utf-8")

    # Build self-contained interactive HTML report with embedded figures + interactive 3Dmol.js structure viewer
    html_path = layout.report / f"{gene}_variant_effect_map_report.html"
    if cfg.report.include_html:
        pdb_path = Path(st.get("projected_pdb", "")) if st.get("projected_pdb") else None
        pdb_text = pdb_path.read_text(encoding="utf-8") if (pdb_path and pdb_path.exists()) else ""
        html_doc = _render_html_report(
            title=title,
            gene=gene,
            md_text=md_text,
            figure_paths=figure_paths,
            pdb_text=pdb_text,
            wt_center=cfg.assay.wt_expected,
        )
        html_path.write_text(html_doc, encoding="utf-8")

    return md_path, html_path


def _md_to_simple_html(md_text: str, figure_paths: dict[str, dict[str, str]]) -> str:
    """Lightweight, zero-dependency Markdown-to-HTML converter tailored for Variant Effect Map reports."""
    import re

    # Map relative image filenames to embedded base64 URIs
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
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
        s = re.sub(
            r"\[([^\]]+)\]\((https?://[^)]+)\)",
            r'<a href="\2" target="_blank" rel="noopener">\1</a>',
            s,
        )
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
        if not ln:
            if in_table:
                out.append("</tbody></table>")
                in_table = False
            _close_lists()
            i += 1
            continue

        # Image line
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", ln)
        if m_img:
            _close_lists()
            alt, src = m_img.group(1), m_img.group(2)
            uri = img_map.get(src, src)
            out.append(f'<figure><img src="{uri}" alt="{html.escape(alt)}"/></figure>')
            i += 1
            continue

        # Table block
        if ln.startswith("|") and ln.endswith("|"):
            _close_lists()
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if not in_table:
                # Peek alignment row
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
            out.append(f"<h3>{_inline(ln[4:])}</h3>")
        elif ln.startswith("## "):
            _close_lists()
            out.append(f"<h2>{_inline(ln[3:])}</h2>")
        elif ln.startswith("# "):
            _close_lists()
            out.append(f"<h1>{_inline(ln[2:])}</h1>")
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
    gene: str,
    md_text: str,
    figure_paths: dict[str, dict[str, str]],
    pdb_text: str,
    wt_center: float,
) -> str:
    body_html = _md_to_simple_html(md_text, figure_paths)
    pdb_js = json.dumps(pdb_text)
    viewer_block = ""
    if pdb_text:
        viewer_block = f"""
<section class="viewer-card">
  <h2>Interactive 3D Structure Viewer ({html.escape(gene)} — Colored by Positional Mean Score)</h2>
  <p class="muted">Red = low abundance / destabilizing · White = WT-like ({wt_center:.1f}) · Blue = high abundance · Gray = unscored. Drag to rotate, scroll to zoom.</p>
  <div id="viewer3d" style="width:100%;height:480px;position:relative;border:1px solid #cbd5e1;border-radius:8px;background:#ffffff;"></div>
  <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
  <script>
    window.addEventListener("DOMContentLoaded", function() {{
      if (typeof $3Dmol === "undefined") {{
        document.getElementById("viewer3d").innerHTML = "<p style='padding:16px;color:#64748b;'>3Dmol.js requires internet access; open the local score-projected .cif/.pdb file in Mol*, ChimeraX, or PyMOL.</p>";
        return;
      }}
      var viewer = $3Dmol.createViewer("viewer3d", {{backgroundColor: "white"}});
      viewer.addModel({pdb_js}, "pdb");
      viewer.setStyle({{}}, {{cartoon: {{colorfunc: function(atom) {{
        if (atom.b < 0) return 0xdbeafe;
        var t = Math.max(0, Math.min(1, (atom.b - 0.35) / 1.15));
        if (t < 0.5) {{
          var u = t / 0.5;
          var r = 215, g = Math.round(48 + u * 207), b = Math.round(39 + u * 216);
          return (r << 16) | (g << 8) | b;
        }} else {{
          var u = (t - 0.5) / 0.5;
          var r = Math.round(255 - u * 210), g = Math.round(255 - u * 145), b = Math.round(255 - u * 40);
          return (r << 16) | (g << 8) | b;
        }}
      }}}}}});
      viewer.zoomTo();
      viewer.render();
    }});
  </script>
</section>
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 28px; line-height: 1.55; }}
    .container {{ max-width: 1120px; margin: 0 auto; background: #ffffff; padding: 36px 44px; border-radius: 12px; box-shadow: 0 2px 14px rgba(15,23,42,0.06); }}
    h1 {{ font-size: 1.85rem; margin-top: 0; color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }}
    h2 {{ font-size: 1.32rem; margin-top: 2rem; color: #1e293b; border-bottom: 1px solid #e2e8f0; padding-bottom: 5px; }}
    h3 {{ font-size: 1.05rem; margin-top: 1.4rem; color: #334155; }}
    code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 0.9em; }}
    table {{ border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 0.88rem; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 6px 10px; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    tr:nth-child(even) td {{ background: #f8fafc; }}
    figure {{ margin: 18px 0 8px 0; text-align: center; }}
    figure img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 6px; }}
    .muted {{ color: #64748b; font-size: 0.88rem; }}
    .viewer-card {{ margin-top: 2rem; }}
    a {{ color: #2563eb; }}
    @media print {{ body {{ background: white; padding: 0; }} .container {{ box-shadow: none; padding: 10px; }} }}
  </style>
</head>
<body>
  <div class="container">
    {body_html}
    {viewer_block}
  </div>
</body>
</html>
"""
