"""Deterministic offline unit and end-to-end tests for dms_basic_analysis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dms_basic_analysis.annotate import (
    classify_clinvar_exact,
    classify_clinvar_significance,
    classify_oddspath_evidence,
    compute_clinvar_metrics,
    compute_gnomad_metrics,
    compute_vep_metrics,
    parse_clinvar_star_rating,
    parse_hgvsp_to_short,
    parse_spdi_to_grch38_vid,
    summarize_clinvar_inventory,
)
from dms_basic_analysis.clustering import AA_ORDER, cluster_positions
from dms_basic_analysis.config import AnalysisConfig, ClusteringConfig, FilterConfig, ProjectLayout
from dms_basic_analysis.palette import (
    CLINVAR_COLORS,
    get_cluster_colors,
    get_fowler_diverging_cmap,
)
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
from dms_basic_analysis.qc_filter import filter_and_reaggregate
from dms_basic_analysis.report import generate_report
from dms_basic_analysis.structure import analyze_structure_file, write_score_projected_structures


def _make_synthetic_mmcif(path: Path, n_res: int = 30) -> None:
    """Create a small valid alpha-helical + coil mmCIF file for offline structural tests."""
    lines = [
        "data_TEST",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    aa3 = ["ALA", "LEU", "VAL", "ILE", "PHE", "GLU", "LYS", "SER", "ASP", "GLY"]
    atom_id = 1
    for i in range(1, n_res + 1):
        comp = aa3[(i - 1) % len(aa3)]
        # Build a compact globular spiral for residues 1..20, extended tail 21..30
        if i <= 20:
            ang = i * 1.75
            cx = 4.0 * np.cos(ang)
            cy = 4.0 * np.sin(ang)
            cz = 1.5 * i
            plddt = 92.0
        else:
            cx = 12.0 + 3.2 * (i - 20)
            cy = 0.0
            cz = 30.0
            plddt = 48.0
        for aname, el, dx, dy, dz in [
            ("N", "N", -1.2, 0.0, -0.5),
            ("CA", "C", 0.0, 0.0, 0.0),
            ("C", "C", 1.2, 0.2, 0.5),
            ("O", "O", 1.5, 1.3, 0.7),
            ("CB", "C", 0.0, -1.4, 0.3),
        ]:
            lines.append(
                f"ATOM {atom_id} {el} {aname} . {comp} A {i} "
                f"{cx + dx:.3f} {cy + dy:.3f} {cz + dz:.3f} {plddt:.2f} {i} {comp} A {aname} 1"
            )
            atom_id += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_synthetic_scores(n_res: int = 30, seed: int = 123) -> pd.DataFrame:
    """Create a realistic 3-rep seqtoscore table where Rep 3 is an outlier replicate."""
    rng = np.random.default_rng(seed)
    seq = ("ALVIFEKSDG" * 4)[:n_res]
    rows = []
    # WT row
    rows.append(
        {
            "variant": "WT",
            "variant_category": "WT",
            "wt_aa": "",
            "mut_aa": "",
            "position": np.nan,
            "quant_barcodes_rep_1": 100,
            "quant_barcodes_rep_2": 100,
            "quant_barcodes_rep_3": 10,
            "score_1": 1.0,
            "score_2": 1.0,
            "score_3": 1.0,
        }
    )
    for pos in range(1, n_res + 1):
        wt = seq[pos - 1]
        # Synonymous
        syn_true = rng.normal(1.0, 0.06)
        rows.append(
            {
                "variant": f"{wt}{pos}{wt}",
                "variant_category": "synonymous",
                "wt_aa": wt,
                "mut_aa": wt,
                "position": pos,
                "quant_barcodes_rep_1": 15,
                "quant_barcodes_rep_2": 14,
                "quant_barcodes_rep_3": 3,
                "score_1": syn_true + rng.normal(0, 0.04),
                "score_2": syn_true + rng.normal(0, 0.04),
                "score_3": rng.uniform(0.3, 3.5),
            }
        )
        # 3nt deletion & nonsense
        rows.append(
            {
                "variant": f"{wt}{pos}-",
                "variant_category": "3nt deletion",
                "wt_aa": wt,
                "mut_aa": "-",
                "position": pos,
                "quant_barcodes_rep_1": 12,
                "quant_barcodes_rep_2": 11,
                "quant_barcodes_rep_3": 2,
                "score_1": 0.45 if pos <= 20 else 0.92,
                "score_2": 0.48 if pos <= 20 else 0.95,
                "score_3": rng.uniform(0.3, 3.5),
            }
        )
        # Missense across 14 AAs per position
        base = 0.45 if pos <= 10 else (0.78 if pos <= 20 else 1.02)
        for mut in AA_ORDER[:14]:
            if mut == wt:
                continue
            eff = base
            if mut in {"D", "E", "K", "R"} and pos <= 10:
                eff -= 0.15
            if mut == "P" and 11 <= pos <= 20:
                eff -= 0.30
            true_sc = float(np.clip(eff + rng.normal(0, 0.08), 0.15, 1.6))
            rows.append(
                {
                    "variant": f"{wt}{pos}{mut}",
                    "variant_category": "missense",
                    "wt_aa": wt,
                    "mut_aa": mut,
                    "position": pos,
                    "quant_barcodes_rep_1": int(rng.integers(8, 25)),
                    "quant_barcodes_rep_2": int(rng.integers(8, 25)),
                    "quant_barcodes_rep_3": int(rng.integers(1, 5)),
                    "score_1": true_sc + rng.normal(0, 0.05),
                    "score_2": true_sc + rng.normal(0, 0.05),
                    "score_3": float(rng.uniform(0.2, 4.0)),  # corrupted Rep 3
                }
            )
    return pd.DataFrame(rows)


def test_outlier_replicate_detection_and_reaggregation() -> None:
    raw_df = _make_synthetic_scores()
    cfg = FilterConfig(auto_detect_outlier_reps=True, min_reps=2)
    clean_df, audit = filter_and_reaggregate(raw_df, cfg)

    assert audit.excluded_replicates == [3]
    assert audit.kept_replicates == [1, 2]
    assert len(audit.replicate_summary) == 3
    assert audit.replicate_summary[2]["status"] == "Excluded"
    assert audit.kept_pairwise_pearson_mean is not None
    assert audit.kept_pairwise_pearson_mean > 0.90
    assert audit.synonymous_thresholds is not None
    assert "classification_clean" in clean_df.columns
    assert len(clean_df) == len(raw_df)


def test_clinvar_gnomad_vep_parsers_and_metrics() -> None:
    assert parse_hgvsp_to_short("NP_057253.2:p.(Arg123Cys)") == "R123C"
    assert parse_hgvsp_to_short("NM_016169.4(SUFU):c.1312del (p.Glu438SerfsTer12)") is None
    assert parse_hgvsp_to_short("p.Thr13Trpfs*42") is None
    assert parse_hgvsp_to_short("p.Ala10Ala") is None
    assert parse_hgvsp_to_short("p.Gln50Ter") is None
    assert parse_clinvar_star_rating("criteria provided, multiple submitters, no conflicts") == 2
    assert parse_clinvar_star_rating("reviewed by expert panel") == 3
    assert parse_clinvar_star_rating("criteria provided, single submitter") == 1
    assert parse_clinvar_star_rating("no assertion criteria provided") == 0
    assert parse_clinvar_star_rating("no classification provided") == 0
    assert (
        parse_spdi_to_grch38_vid(
            "NC_000012.12:11885973:T:C",
            [{"assembly_name": "GRCh38", "chr": "12", "start": "11885974"}],
        )
        == "12-11885974-T-C"
    )
    assert classify_clinvar_significance("Pathogenic/Likely pathogenic") == "P/LP"
    assert classify_clinvar_significance("Benign") == "B/LB"
    assert classify_clinvar_significance("Conflicting classifications of pathogenicity") == "Conflicting"
    assert classify_clinvar_exact("Pathogenic") == "Pathogenic"
    assert classify_clinvar_exact("Pathogenic/Likely pathogenic") == "Pathogenic/Likely pathogenic"
    assert classify_clinvar_exact("Likely pathogenic") == "Likely pathogenic"
    assert classify_clinvar_exact("Benign") == "Benign"
    assert classify_clinvar_exact("Benign/Likely benign") == "Benign/Likely benign"
    assert classify_clinvar_exact("Likely benign") == "Likely benign"
    assert classify_clinvar_exact("Uncertain significance") == "VUS"
    assert classify_clinvar_exact("Conflicting classifications of pathogenicity") == "Conflicting"

    # Palette invariants (Fowler Lab official hexes)
    assert CLINVAR_COLORS["Pathogenic"] == "#CA7682"
    assert CLINVAR_COLORS["P/LP"] == "#CA7682"
    assert CLINVAR_COLORS["Likely pathogenic"] == "#E6B1B8"
    assert CLINVAR_COLORS["Benign"] == "#1D7AAB"
    assert CLINVAR_COLORS["B/LB"] == "#1D7AAB"
    assert CLINVAR_COLORS["Likely benign"] == "#63A1C4"
    assert CLINVAR_COLORS["VUS"] == "#A0A0A0"
    cmap = get_fowler_diverging_cmap()
    assert cmap is not None
    assert len(get_cluster_colors(5)) == 5

    # Gene-wide inventory funnel
    raw_cv_df = pd.DataFrame(
        {
            "variant": ["A1V", "A2V", "A3V", "A4V", "A5V"],
            "clinvar_stars": [2, 1, 1, 0, 2],
            "clinvar_class": ["P/LP", "P/LP", "B/LB", "VUS", "VUS"],
            "clinvar_sig_exact": ["Pathogenic", "Likely pathogenic", "Likely benign", "VUS", "VUS"],
            "clinvar_spliceai_ds_max": [0.85, 0.02, 0.01, 0.0, 0.05],
        }
    )
    inv = summarize_clinvar_inventory(raw_cv_df, scored_variants={"A2V", "A3V", "A5V"}, min_stars=1, max_spliceai=0.20)
    assert inv["totals"]["total_clinvar_missense"] == 5
    assert inv["totals"]["ge_min_stars"] == 4
    assert inv["totals"]["pass_spliceai"] == 3
    assert inv["totals"]["scored_in_assay"] == 3
    path_row = next(r for r in inv["rows"] if r["category"] == "Pathogenic")
    assert path_row["total_clinvar_missense"] == 1
    assert path_row["pass_spliceai"] == 0

    df = pd.DataFrame(
        {
            "variant": [f"A{i}V" for i in range(1, 31)],
            "variant_category": ["missense"] * 20 + ["synonymous"] * 10,
            "position": list(range(1, 21)) + list(range(1, 11)),
            "wt_aa": ["A"] * 30,
            "domain": ["Core"] * 10 + ["Tail"] * 10 + ["Core"] * 10,
            "score_clean": [0.35 + 0.02 * i for i in range(10)]
            + [0.95 + 0.02 * i for i in range(10)]
            + [1.0 + 0.01 * i for i in range(10)],
            "clinvar_stars": [2, 1, 1, 2, 1, 2, 1, 1, 2, 1] + [2, 1, 1, 2, 1, 1, 1, 2, 1, 1] + [np.nan] * 10,
            "clinvar_class": ["P/LP"] * 6 + ["VUS"] * 4 + ["B/LB"] * 6 + ["VUS"] * 4 + [""] * 10,
            "clinvar_sig_exact": ["Pathogenic"] * 3 + ["Likely pathogenic"] * 3 + ["VUS"] * 4 + ["Benign"] * 3 + ["Likely benign"] * 3 + ["VUS"] * 4 + [""] * 10,
            "clinvar_spliceai_ds_max": [0.85] + [0.02] * 19 + [np.nan] * 10,
            "gnomad_af": [0.0] * 10 + [1e-5, 5e-5, 2e-4, 2e-3, 1e-6, 0, 0, 0, 0, 0] + [0.0] * 10,
            "am_pathogenicity": [0.90] * 10 + [0.15] * 6 + [0.85] * 4 + [np.nan] * 10,
            "revel_score": [0.88] * 10 + [0.12] * 6 + [0.82] * 4 + [np.nan] * 10,
        }
    )

    cv = compute_clinvar_metrics(df, min_stars=1, max_spliceai=0.20, low_cutoff=0.75, high_cutoff=1.30)
    assert cv["n_plp"] == 5  # 1 excluded by SpliceAI > 0.20
    assert cv["n_excluded_spliceai"] == 1
    assert cv["n_blb"] == 6
    assert cv["auroc_plp_vs_blb"] == 1.0
    assert cv["oddspath_pathogenic"] is not None and cv["oddspath_pathogenic"] > 4.0
    assert cv["oddspath_benign"] is not None and cv["oddspath_benign"] < 0.48
    assert cv["oddspath_ps3_strength"] in {"PS3_Moderate", "PS3_Strong"}
    assert cv["oddspath_bs3_strength"] in {"BS3_Supporting", "BS3_Moderate", "BS3_Strong"}
    assert "low_tail" in cv["oddspath_by_direction"] and "high_tail" in cv["oddspath_by_direction"]
    assert classify_oddspath_evidence(20.0, benign=False) == "PS3_Strong"
    assert classify_oddspath_evidence(7.1, benign=False) == "PS3_Moderate"
    assert classify_oddspath_evidence(0.18, benign=True) == "BS3_Moderate"
    assert classify_oddspath_evidence(0.04, benign=True) == "BS3_Strong"
    assert cv["counts_ge_2star"]["P/LP"] == 2
    assert cv["counts_ge_2star"]["B/LB"] == 2

    gn = compute_gnomad_metrics(df, {"pLI": 0.99, "oe_lof_upper": 0.15}, low_cutoff=0.75)
    assert gn["n_observed_in_gnomad"] == 5

    vep = compute_vep_metrics(df, low_cutoff=0.75)
    assert vep["alphamissense"]["quadrants"]["discordant_pred_pathogenic_wt_abundance"] == 4
    assert vep["revel"]["quadrants"]["concordant_lof_destabilizing"] == 10


def test_structure_clustering_plots_and_report_end_to_end(tmp_path: Path) -> None:
    layout = ProjectLayout.from_root(tmp_path / "TESTGENE")
    layout.ensure_dirs()

    cif_path = layout.data_reference / "AF-TEST-model.cif"
    _make_synthetic_mmcif(cif_path, n_res=30)
    res_df, atom_df = analyze_structure_file(cif_path)
    assert len(res_df) == 30
    assert res_df["rsa"].between(0.0, 1.0).all()

    raw_df = _make_synthetic_scores(n_res=30)
    clean_df, audit = filter_and_reaggregate(raw_df, FilterConfig(auto_detect_outlier_reps=True))

    # Add synthetic annotations
    rng = np.random.default_rng(7)
    clean_df["domain"] = np.where(clean_df["position"].fillna(0) <= 20, "Core Domain", "Disordered Tail")
    clean_df["am_pathogenicity"] = np.clip(1.2 - clean_df["score_clean"] + rng.normal(0, 0.1, len(clean_df)), 0.01, 0.99)
    clean_df["revel_score"] = np.clip(1.1 - clean_df["score_clean"] + rng.normal(0, 0.12, len(clean_df)), 0.01, 0.99)
    clean_df["gnomad_af"] = np.where(rng.random(len(clean_df)) < 0.25, 10 ** rng.uniform(-6, -2.5, len(clean_df)), 0.0)
    clean_df["clinvar_stars"] = np.where(rng.random(len(clean_df)) < 0.12, 2, np.nan)
    clean_df["clinvar_class"] = np.where(
        clean_df["clinvar_stars"].notna(),
        np.where(clean_df["score_clean"] < 0.65, "P/LP", np.where(clean_df["score_clean"] > 0.95, "B/LB", "VUS")),
        "",
    )

    mis = clean_df[clean_df["variant_category"] == "missense"]
    pos_df = (
        mis.groupby("position", as_index=False)
        .agg(
            wt_aa=("wt_aa", "first"),
            domain=("domain", "first"),
            n_missense=("score_clean", "count"),
            mean_score=("score_clean", "mean"),
            mean_am=("am_pathogenicity", "mean"),
            mean_revel=("revel_score", "mean"),
        )
        .merge(res_df, on="position", how="left")
    )
    pos_df["n_clinvar_plp"] = 0
    pos_df["del_score"] = 0.5

    proj_cif = layout.data_processed / "TEST_structure_scores.cif"
    proj_pdb = layout.data_processed / "TEST_structure_scores.pdb"
    write_score_projected_structures(
        cif_path,
        atom_df,
        dict(zip(pos_df["position"], pos_df["mean_score"])),
        out_cif=proj_cif,
        out_pdb=proj_pdb,
    )
    assert proj_cif.exists() and proj_pdb.exists()

    cl_res = cluster_positions(
        clean_df,
        pos_df,
        ClusteringConfig(min_missense_per_position=5, k_min=3, k_max=5),
        syn_low_cutoff=audit.synonymous_thresholds["lower_cutoff"],
    )
    assert 3 <= cl_res.optimal_k <= 5
    assert len(cl_res.cluster_summaries) == cl_res.optimal_k

    domains = [{"name": "Core Domain", "start": 1, "end": 20, "source": "Test"}]
    cv_stats = compute_clinvar_metrics(clean_df, min_stars=2, low_cutoff=audit.synonymous_thresholds["lower_cutoff"])
    gn_stats = compute_gnomad_metrics(clean_df, {"pLI": 0.95, "oe_lof_upper": 0.2}, low_cutoff=audit.synonymous_thresholds["lower_cutoff"])
    vep_stats = compute_vep_metrics(clean_df, low_cutoff=audit.synonymous_thresholds["lower_cutoff"])
    st_stats = {"projected_pdb": str(proj_pdb), "projected_cif": str(proj_cif), "spearman_score_vs_rsa": 0.65}

    figs = {
        "00_domain_architecture": plot_domain_architecture("TEST", 30, domains, construct_tag="N-term 3xFlag-MCP", out_dir=layout.figures),
        "01_qc_replicates": plot_qc_replicates(raw_df, clean_df, pos_df, audit, domains, "TEST", layout.figures),
        "02_heatmap_domains": plot_domain_heatmap(clean_df, pos_df, domains, "TEST", layout.figures),
        "03_class_clinvar_histogram": plot_class_and_clinvar_histogram(clean_df, cv_stats, "TEST", layout.figures, syn_thresholds=audit.synonymous_thresholds),
        "04_gnomad_human_variants": plot_gnomad_variants(clean_df, gn_stats, "TEST", layout.figures),
        "05_vep_predictors": plot_vep_predictors(clean_df, pos_df, vep_stats, domains, "TEST", layout.figures),
        "06_structure_function": plot_structure_function(pos_df, atom_df, st_stats, "TEST", layout.figures),
        "07_position_clustering": plot_position_clustering(cl_res, pos_df, domains, "TEST", layout.figures, atom_df=atom_df),
    }
    for key, paths in figs.items():
        assert Path(paths["png"]).exists(), f"Missing PNG for {key}"
        assert Path(paths["svg"]).exists(), f"Missing SVG for {key}"

    cfg = AnalysisConfig(project_dir=str(layout.root))
    cfg.protein.gene = "TEST"
    from dataclasses import asdict

    md_path, html_path = generate_report(
        cfg,
        layout,
        filter_audit=asdict(audit),
        annotation_summary={
            "uniprot": {"uniprot_id": "P00000", "gene": "TEST", "length": 30, "domains": domains},
            "structure": st_stats,
            "clinvar": cv_stats,
            "gnomad": gn_stats,
            "vep": vep_stats,
        },
        cluster_summary={
            "optimal_k": cl_res.optimal_k,
            "silhouette_by_k": cl_res.silhouette_by_k,
            "clusters": [asdict(s) for s in cl_res.cluster_summaries],
        },
        figure_paths=figs,
        clean_df=clean_df,
        pos_df=pos_df,
    )
    assert md_path.exists() and html_path.exists()
    html_txt = html_path.read_text(encoding="utf-8")
    assert "3Dmol" in html_txt and "data:image/png;base64," in html_txt
    assert "layer-btn" in html_txt and "clinvar" in html_txt
