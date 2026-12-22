"""End-to-end orchestration for dms_basic_analysis."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from dms_basic_analysis.annotate import annotate_dataset
from dms_basic_analysis.clustering import cluster_positions, save_clustering_outputs
from dms_basic_analysis.config import AnalysisConfig, ProjectLayout
from dms_basic_analysis.fetch import fetch_from_cluster, fetch_from_local
from dms_basic_analysis.plotting import (
    plot_class_and_clinvar_histogram,
    plot_domain_architecture,
    plot_domain_heatmap,
    plot_gnomad_variants,
    plot_position_clustering,
    plot_qc_replicates,
    plot_structure_function,
    plot_vep_predictors,
)
from dms_basic_analysis.qc_filter import (
    FilterAudit,
    apply_position_offset,
    compute_replicate_correlations,
    detect_outlier_replicates,
    detect_replicate_columns,
    filter_and_reaggregate,
    normalize_variant_columns,
    save_filter_audit,
)
from dms_basic_analysis.report import generate_report
from dms_basic_analysis.structure import parse_mmcif_atoms


def read_scores_table(path: Path) -> pd.DataFrame:
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    return pd.read_csv(path, sep=sep, low_memory=False)


def inspect_raw_scores(layout: ProjectLayout, score_prefix: str = "score") -> dict[str, Any]:
    """Read-only inspection of pulled raw data for the agentic pre-run interview."""
    scores_path = layout.data_raw / "variant_scores.tsv"
    if not scores_path.exists():
        cands = sorted(layout.data_raw.glob("*scores*.tsv")) + sorted(layout.data_raw.glob("*scores*.csv"))
        if not cands:
            raise FileNotFoundError(f"No raw score table found in {layout.data_raw}")
        scores_path = cands[0]

    df = normalize_variant_columns(read_scores_table(scores_path))
    reps = detect_replicate_columns(df, prefix=score_prefix)
    pearson, spearman = compute_replicate_correlations(df, reps, prefix=score_prefix) if reps else ({}, {})
    auto_flagged = detect_outlier_replicates(df, reps, prefix=score_prefix) if reps else []

    rep_bcs = {}
    for r in reps:
        col = f"quant_barcodes_rep_{r}"
        if col in df.columns:
            rep_bcs[r] = round(float(pd.to_numeric(df[col], errors="coerce").median()), 2)

    prov = {}
    prov_path = layout.data_raw / "provenance.json"
    if prov_path.exists():
        try:
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    qc = {}
    qc_path = layout.data_raw / "qc_summary.json"
    if qc_path.exists():
        try:
            qc = json.loads(qc_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    qc_total_reads = qc.get("total_reads")
    qc_mapped_frac = qc.get("mapped_read_fraction")
    if qc_total_reads is None and isinstance(qc.get("samples"), list) and qc["samples"]:
        tot_r = sum(int(s.get("total_reads") or 0) for s in qc["samples"])
        map_r = sum(int(s.get("mapped_reads") or 0) for s in qc["samples"])
        qc_total_reads = tot_r
        if qc_mapped_frac is None and tot_r > 0:
            qc_mapped_frac = round(map_r / tot_r, 4)
    qc_lut_frac = qc.get("lut_recovery_fraction")
    if qc_lut_frac is None and isinstance(qc.get("variant_recovery"), dict):
        qc_lut_frac = qc["variant_recovery"].get("lut_overall_fraction")

    return {
        "scores_path": str(scores_path),
        "n_variants": int(len(df)),
        "variant_categories": {str(k): int(v) for k, v in df["variant_category"].value_counts().items()},
        "replicates": reps,
        "pairwise_pearson": {k: round(v, 4) for k, v in pearson.items()},
        "pairwise_spearman": {k: round(v, 4) for k, v in spearman.items()},
        "replicate_median_barcodes": rep_bcs,
        "auto_flagged_outlier_replicates": auto_flagged,
        "experiment": prov.get("experiment", {}),
        "qc_summary_highlights": {
            "total_reads": qc_total_reads,
            "mapped_read_fraction": qc_mapped_frac,
            "lut_recovery_fraction": qc_lut_frac,
        },
    }


def run_fetch_step(
    cfg: AnalysisConfig,
    layout: ProjectLayout,
    *,
    include_barcode_scores: bool = False,
) -> Path:
    if cfg.source.local_scores_file:
        res = fetch_from_local(
            layout,
            source_path=Path(cfg.source.local_scores_file),
            cell_name=cfg.source.cell_name,
        )
    elif cfg.source.cluster_experiment_dir:
        res = fetch_from_cluster(
            layout,
            host=cfg.source.cluster_host or "gs",
            experiment_dir=cfg.source.cluster_experiment_dir,
            cell_name=cfg.source.cell_name,
            include_barcode_scores=include_barcode_scores,
        )
    else:
        raise ValueError("Configure either source.cluster_experiment_dir or source.local_scores_file.")
    return res.scores_path


def run_filter_step(cfg: AnalysisConfig, layout: ProjectLayout) -> tuple[pd.DataFrame, FilterAudit]:
    scores_path = layout.data_raw / "variant_scores.tsv"
    if not scores_path.exists():
        raise FileNotFoundError(f"Missing {scores_path}. Run `dms-analysis fetch` first.")
    raw_df = read_scores_table(scores_path)
    if cfg.protein.position_offset:
        raw_df = apply_position_offset(
            raw_df,
            cfg.protein.position_offset,
            min_pos=cfg.protein.position_offset_min_pos,
        )
    clean_df, audit = filter_and_reaggregate(
        raw_df, cfg.filtering, score_prefix=cfg.assay.score_column_prefix
    )
    layout.ensure_dirs()
    clean_df.to_csv(layout.data_processed / "variant_scores_clean.tsv", sep="\t", index=False)
    save_filter_audit(audit, layout.data_processed / "filter_audit.json")
    return clean_df, audit


def run_annotate_step(
    cfg: AnalysisConfig,
    layout: ProjectLayout,
    *,
    clinvar_skill_json: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    clean_path = layout.data_processed / "variant_scores_clean.tsv"
    audit_path = layout.data_processed / "filter_audit.json"
    if not clean_path.exists():
        raise FileNotFoundError(f"Missing {clean_path}. Run `dms-analysis filter` first.")
    clean_df = pd.read_csv(clean_path, sep="\t", low_memory=False)
    low_cutoff = None
    high_cutoff = None
    if audit_path.exists():
        audit_d = json.loads(audit_path.read_text(encoding="utf-8"))
        syn_t = audit_d.get("synonymous_thresholds") or {}
        low_cutoff = syn_t.get("lower_cutoff")
        high_cutoff = syn_t.get("upper_cutoff")

    ann_df, pos_df, summary = annotate_dataset(
        clean_df,
        cfg,
        layout,
        low_cutoff=low_cutoff,
        high_cutoff=high_cutoff,
        clinvar_skill_json=clinvar_skill_json,
    )
    ann_df.to_csv(layout.data_processed / "variant_scores_annotated.tsv", sep="\t", index=False)
    pos_df.to_csv(layout.data_processed / "position_summary.tsv", sep="\t", index=False)
    (layout.data_processed / "annotation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return ann_df, pos_df, summary


def run_cluster_step(cfg: AnalysisConfig, layout: ProjectLayout) -> dict[str, Any]:
    ann_path = layout.data_processed / "variant_scores_annotated.tsv"
    pos_path = layout.data_processed / "position_summary.tsv"
    audit_path = layout.data_processed / "filter_audit.json"
    ann_df = pd.read_csv(ann_path, sep="\t", low_memory=False)
    pos_df = pd.read_csv(pos_path, sep="\t", low_memory=False)
    low_cutoff = None
    if audit_path.exists():
        low_cutoff = (json.loads(audit_path.read_text(encoding="utf-8")).get("synonymous_thresholds") or {}).get("lower_cutoff")

    res = cluster_positions(
        ann_df,
        pos_df,
        cfg.clustering,
        score_col="score_clean",
        syn_low_cutoff=low_cutoff,
    )
    save_clustering_outputs(res, layout.data_processed)

    # Merge cluster assignments back into position_summary.tsv
    pos_merged = pos_df.drop(columns=["cluster_id", "cluster_label", "pc1", "pc2"], errors="ignore").merge(
        res.position_assignments, on="position", how="left"
    )
    pos_merged.to_csv(pos_path, sep="\t", index=False)
    return json.loads((layout.data_processed / "position_clusters_summary.json").read_text(encoding="utf-8"))


def run_plot_step(cfg: AnalysisConfig, layout: ProjectLayout) -> dict[str, dict[str, str]]:
    raw_df = read_scores_table(layout.data_raw / "variant_scores.tsv")
    ann_df = pd.read_csv(layout.data_processed / "variant_scores_annotated.tsv", sep="\t", low_memory=False)
    pos_df = pd.read_csv(layout.data_processed / "position_summary.tsv", sep="\t", low_memory=False)
    audit_d = json.loads((layout.data_processed / "filter_audit.json").read_text(encoding="utf-8"))
    ann_sum = json.loads((layout.data_processed / "annotation_summary.json").read_text(encoding="utf-8"))

    audit_obj = FilterAudit(**audit_d)
    gene = cfg.protein.gene or "TARGET"
    up_info = ann_sum.get("uniprot") or {}
    domains = up_info.get("domains") or []
    prot_len = int(up_info.get("length") or pos_df["position"].max())
    syn_t = audit_d.get("synonymous_thresholds")
    low_cut = syn_t.get("lower_cutoff") if syn_t else None
    high_cut = syn_t.get("upper_cutoff") if syn_t else None
    focus_range = (
        (int(cfg.protein.focus_structure_range[0]), int(cfg.protein.focus_structure_range[1]))
        if len(cfg.protein.focus_structure_range) == 2
        else None
    )
    st_info = ann_sum.get("structure") or {}

    scored_pos_s = pos_df.loc[pos_df["n_missense"] > 0, "position"]
    assayed_range: tuple[int, int] | None = None
    if len(scored_pos_s):
        a_lo, a_hi = int(scored_pos_s.min()), int(scored_pos_s.max())
        if (a_hi - a_lo + 1) < int(0.85 * prot_len):
            assayed_range = (a_lo, a_hi)

    figs: dict[str, dict[str, str]] = {}
    figs["00_domain_architecture"] = plot_domain_architecture(
        gene,
        prot_len,
        domains,
        construct_tag=cfg.assay.construct_tag,
        functional_sites=cfg.protein.functional_sites or None,
        canonical_pdbs=st_info.get("canonical_pdbs") or cfg.protein.canonical_pdbs or None,
        assayed_range=assayed_range,
        out_dir=layout.figures,
    )
    figs["01_qc_replicates"] = plot_qc_replicates(
        raw_df, ann_df, pos_df, audit_obj, domains, gene, layout.figures
    )
    figs["02_heatmap_domains"] = plot_domain_heatmap(
        ann_df, pos_df, domains, gene, layout.figures, wt_center=cfg.assay.wt_expected, low_cutoff=low_cut
    )
    figs["03_class_clinvar_histogram"] = plot_class_and_clinvar_histogram(
        ann_df,
        ann_sum.get("clinvar") or {},
        gene,
        layout.figures,
        wt_center=cfg.assay.wt_expected,
        syn_thresholds=syn_t,
        min_stars=cfg.annotations.clinvar_min_stars,
    )
    figs["04_gnomad_human_variants"] = plot_gnomad_variants(
        ann_df,
        ann_sum.get("gnomad") or {},
        gene,
        layout.figures,
        low_cutoff=low_cut,
        high_cutoff=high_cut,
        min_stars=cfg.annotations.clinvar_min_stars,
    )
    figs["05_vep_predictors"] = plot_vep_predictors(
        ann_df, pos_df, ann_sum.get("vep") or {}, domains, gene, layout.figures, low_cutoff=low_cut
    )

    atom_df = None
    proj_cif = Path(st_info.get("projected_cif", "")) if st_info.get("projected_cif") else None
    if proj_cif and proj_cif.exists():
        atom_df, _ = parse_mmcif_atoms(proj_cif)

    figs["06_structure_function"] = plot_structure_function(
        pos_df,
        atom_df,
        st_info,
        gene,
        layout.figures,
        wt_center=cfg.assay.wt_expected,
        focus_range=focus_range,
    )

    # Re-run clustering in-memory for plotting if cluster summary exists
    if (layout.data_processed / "position_clusters_summary.json").exists():
        cl_res = cluster_positions(
            ann_df, pos_df, cfg.clustering, score_col="score_clean", syn_low_cutoff=low_cut
        )
        figs["07_position_clustering"] = plot_position_clustering(
            cl_res,
            pos_df,
            domains,
            gene,
            layout.figures,
            atom_df=atom_df,
            wt_center=cfg.assay.wt_expected,
            focus_range=focus_range,
        )

    (layout.data_processed / "figure_manifest.json").write_text(
        json.dumps(figs, indent=2), encoding="utf-8"
    )
    return figs


def run_report_step(cfg: AnalysisConfig, layout: ProjectLayout) -> tuple[Path, Path]:
    ann_df = pd.read_csv(layout.data_processed / "variant_scores_annotated.tsv", sep="\t", low_memory=False)
    pos_df = pd.read_csv(layout.data_processed / "position_summary.tsv", sep="\t", low_memory=False)
    audit_d = json.loads((layout.data_processed / "filter_audit.json").read_text(encoding="utf-8"))
    ann_sum = json.loads((layout.data_processed / "annotation_summary.json").read_text(encoding="utf-8"))
    cl_path = layout.data_processed / "position_clusters_summary.json"
    cl_sum = json.loads(cl_path.read_text(encoding="utf-8")) if cl_path.exists() else None
    fig_path = layout.data_processed / "figure_manifest.json"
    figs = json.loads(fig_path.read_text(encoding="utf-8")) if fig_path.exists() else {}

    return generate_report(
        cfg,
        layout,
        filter_audit=audit_d,
        annotation_summary=ann_sum,
        cluster_summary=cl_sum,
        figure_paths=figs,
        clean_df=ann_df,
        pos_df=pos_df,
    )


def run_full_pipeline(
    cfg: AnalysisConfig,
    layout: ProjectLayout,
    *,
    skip_fetch_if_present: bool = True,
    clinvar_skill_json: Path | None = None,
) -> dict[str, Any]:
    layout.ensure_dirs()
    if not (skip_fetch_if_present and (layout.data_raw / "variant_scores.tsv").exists()):
        run_fetch_step(cfg, layout)
    _, audit = run_filter_step(cfg, layout)
    _, _, ann_sum = run_annotate_step(cfg, layout, clinvar_skill_json=clinvar_skill_json)
    cl_sum = run_cluster_step(cfg, layout)
    figs = run_plot_step(cfg, layout)
    md_path, html_path = run_report_step(cfg, layout)
    return {
        "project_dir": str(layout.root),
        "filter_audit": asdict(audit),
        "annotation_summary": ann_sum,
        "cluster_summary": cl_sum,
        "figures": figs,
        "report_md": str(md_path),
        "report_html": str(html_path),
    }
