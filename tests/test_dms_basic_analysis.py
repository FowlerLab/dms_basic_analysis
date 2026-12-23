"""Deterministic offline unit and end-to-end tests for dms_basic_analysis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dms_basic_analysis.annotate import (
    check_construct_vs_mane_select,
    classify_clinvar_exact,
    classify_clinvar_significance,
    classify_oddspath_evidence,
    compute_clinvar_metrics,
    compute_gnomad_metrics,
    compute_vep_metrics,
    enumerate_cds_snv_coordinates,
    parse_clinvar_star_rating,
    parse_hgvsp_to_short,
    parse_spdi_to_grch38_vid,
    summarize_clinvar_inventory,
)
from dms_basic_analysis.clustering import AA_ORDER, cluster_positions
from dms_basic_analysis.config import AnalysisConfig, ClusteringConfig, FilterConfig, ProjectLayout
from dms_basic_analysis.mavedb import (
    compare_local_vs_mavedb_mappings,
    delete_mavedb_draft,
    export_mavedb_bundle,
    fetch_mavedb_annotations,
    mavehgvs_pro_to_short,
    parse_variant_details_ndjson,
    to_mavehgvs_pro,
    upload_mavedb_draft,
)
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
from dms_basic_analysis.qc_filter import apply_position_offset, filter_and_reaggregate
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


def test_mane_snv_coordinate_enumeration_both_strands() -> None:
    # 3-aa protein: M(ATG) A(GCT) R(CGT) + stop(TAA) -> CDS len 12 split across 2 exons
    cds = "ATGGCTCGTTAA"
    # Forward (+1) strand: Exon 1 = 100..105 (ATG GCT), Exon 2 = 200..205 (CGT TAA)
    exons_fwd = [{"start": 95, "end": 105}, {"start": 200, "end": 210}]
    df_fwd = enumerate_cds_snv_coordinates(
        cds,
        exons_fwd,
        translation_start=100,
        translation_end=205,
        chrom="12",
        strand=1,
        canonical_seq="MAR",
    )
    # R3W: CGT -> TGG is 2 bp (MNV-only, NOT in df_fwd), R3C: CGT -> TGT (pos 200 C>T)
    assert "R3W" not in set(df_fwd["variant"])
    r3c = df_fwd[df_fwd["variant"] == "R3C"].iloc[0]
    assert r3c["grch38_snv_ids"] == "12-200-C-T"
    assert r3c["hgvs_c_snvs"] == "c.7C>T"
    assert int(r3c["n_snv_alleles"]) == 1
    # Synonymous A2A: GCT -> GCA/GCC/GCG at pos 105 (3 alleles)
    a2a = df_fwd[df_fwd["variant"] == "A2A"].iloc[0]
    assert int(a2a["n_snv_alleles"]) == 3

    # Reverse (-1) strand: Exon 1 (5' CDS) = 200..205 (indices 0..5 -> 205..200), Exon 2 (3' CDS) = 100..105 (indices 6..11 -> 105..100)
    exons_rev = [{"start": 100, "end": 105}, {"start": 200, "end": 205}]
    df_rev = enumerate_cds_snv_coordinates(
        cds,
        exons_rev,
        translation_start=100,
        translation_end=205,
        chrom="17",
        strand=-1,
        canonical_seq="MAR",
    )
    # R3C: CDS index 6 is genomic pos 105; CDS C>T -> forward-strand G>A!
    r3c_rev = df_rev[df_rev["variant"] == "R3C"].iloc[0]
    assert r3c_rev["grch38_snv_ids"] == "17-105-G-A"
    assert r3c_rev["hgvs_c_snvs"] == "c.7C>T"


def test_check_construct_vs_mane_select() -> None:
    # MANE Select protein: M A D R (CDS: ATG GCT GAC CGT)
    mane_prot = "MADR"
    mane_cds = "ATGGCTGACCGT"
    meta = {"ensembl_transcript_id": "ENST00000396373", "refseq_transcript_id": "NM_001987.5", "is_mane_select": True}

    # Case 1: 100% match
    df_ok = pd.DataFrame(
        {
            "variant": ["A2V", "D3E", "R4W"],
            "variant_category": ["missense", "missense", "missense"],
            "position": [2, 3, 4],
            "wt_aa": ["A", "D", "R"],
            "score_clean": [0.9, 1.0, 0.4],
        }
    )
    chk_ok = check_construct_vs_mane_select(df_ok, mane_protein_seq=mane_prot, canonical_seq=mane_prot, genomic_meta=meta, mane_cds_seq=mane_cds)
    assert chk_ok["status"] == "PASS"
    assert chk_ok["n_positions_matched"] == 3
    assert chk_ok["n_mismatches"] == 0

    # Case 2: Construct carries D3E background mutation (with reversion E3D scored)
    df_mm = pd.DataFrame(
        {
            "variant": ["A2V", "E3A", "E3D", "E3E", "R4W"],
            "variant_category": ["missense", "missense", "missense", "synonymous", "missense"],
            "position": [2, 3, 3, 3, 4],
            "wt_aa": ["A", "E", "E", "E", "R"],
            "score_clean": [0.95, 0.93, 0.85, 1.03, 0.40],
        }
    )
    chk_mm = check_construct_vs_mane_select(df_mm, mane_protein_seq=mane_prot, canonical_seq=mane_prot, genomic_meta=meta, mane_cds_seq=mane_cds)
    assert chk_mm["status"] == "MISMATCH"
    assert chk_mm["severity"] == "CONSTRUCT_MISMATCH"
    assert chk_mm["mismatch_labels"] == ["D3E"]
    assert chk_mm["n_variants_affected"] == 3
    mm0 = chk_mm["mismatches"][0]
    assert mm0["mane_codon"] == "GAC"
    assert mm0["reversion_variant"] == "E3D"
    assert mm0["reversion_score_clean"] == 0.85
    assert mm0["synonymous_score_clean"] == 1.03


def test_mavedb_export_mock_upload_and_fetch_annotations(tmp_path: Path) -> None:
    assert to_mavehgvs_pro("WT", variant_category="WT") == "p.="
    assert to_mavehgvs_pro("R369W", variant_category="missense") == "p.Arg369Trp"
    assert to_mavehgvs_pro("S2S", variant_category="synonymous") == "p.Ser2="
    assert to_mavehgvs_pro("S2-", variant_category="3nt deletion") == "p.Ser2del"
    assert to_mavehgvs_pro("E3_T4delinsA", variant_category="3nt deletion") == "p.Glu3_Thr4delinsAla"
    assert to_mavehgvs_pro("Y38_G39delins*", variant_category="other") == "p.Tyr38_Gly39delinsTer"
    assert to_mavehgvs_pro("Q50*", variant_category="nonsense") == "p.Gln50Ter"
    assert to_mavehgvs_pro("E10fs", variant_category="frameshift") is None
    # Inverted ranges (start > end) must be rejected cleanly
    assert to_mavehgvs_pro("H1735_V1055delinsL", variant_category="3nt deletion") is None
    assert to_mavehgvs_pro("H1735_V1055del", variant_category="3nt deletion") is None

    layout = ProjectLayout.from_root(tmp_path / "ETV6_TEST")
    layout.ensure_dirs()
    cfg = AnalysisConfig(project_dir=str(layout.root))
    cfg.protein.gene = "ETV6"
    cfg.protein.uniprot_id = "P41212"
    cfg.assay.construct_tag = "N-term 3xFlag-MCP"
    cfg.save(layout.config_path)

    clean_df = pd.DataFrame(
        {
            "variant": ["WT", "R369W", "S2S", "S2-", "E10fs"],
            "variant_category": ["WT", "missense", "synonymous", "3nt deletion", "frameshift"],
            "position": [np.nan, 369, 2, 2, 10],
            "wt_aa": ["", "R", "S", "S", "E"],
            "score_clean": [1.0, 2.48, 1.02, 0.90, 0.40],
            "score_clean_se": [0.0, 0.08, 0.03, 0.05, 0.10],
            "score_clean_sd": [0.0, 0.11, 0.04, 0.07, 0.14],
            "score_clean_ci_low": [1.0, 2.10, 0.90, 0.70, 0.10],
            "score_clean_ci_high": [1.0, 2.86, 1.14, 1.10, 0.70],
            "score_clean_n_reps": [2, 2, 2, 2, 2],
            "mean_quant_barcodes_clean": [50.0, 14.0, 12.0, 10.0, 8.0],
            "count_Flag_1": [1000, 500, 400, 300, 100],
            "count_HT_1": [1000, 200, 400, 320, 250],
        }
    )
    clean_df.to_csv(layout.data_processed / "variant_scores_clean.tsv", sep="\t", index=False)
    (layout.data_processed / "filter_audit.json").write_text(
        json.dumps({"kept_replicates": [1, 2], "excluded_replicates": [3]}),
        encoding="utf-8",
    )
    (layout.data_raw / "provenance.json").write_text(
        json.dumps({"experiment": {"id": "20261218_dfowler_ETV6_abundance_basal"}}),
        encoding="utf-8",
    )
    # Deliberately put 'T' at pos 2 in canonical UniProt to verify construct reconciliation ('T2S')
    (layout.data_reference / "uniprot.json").write_text(
        json.dumps({"sequence": {"value": "MT" + "A" * 10}}),
        encoding="utf-8",
    )

    bundle = export_mavedb_bundle(cfg, layout, license_id=1)
    assert bundle["n_variants_exported"] == 4  # frameshift skipped cleanly
    assert bundle["n_variants_skipped"] == 1
    assert bundle["construct_vs_canonical_diffs"] == ["T2S"]
    # Standard columns (score/se/sd) must NOT appear in score_columns_metadata.json,
    # while ci95_low/ci95_high MUST be exported from score_clean_ci_low/score_clean_ci_high.
    score_meta = json.loads(Path(bundle["score_columns_metadata"]).read_text(encoding="utf-8"))
    assert not ({"score", "se", "sd"} & set(score_meta.keys()))
    assert {"ci95_low", "ci95_high"}.issubset(set(score_meta.keys()))
    exported_scores = pd.read_csv(bundle["scores_csv"])
    assert {"ci95_low", "ci95_high"}.issubset(set(exported_scores.columns))
    payload = json.loads(Path(bundle["deposition_payload"]).read_text(encoding="utf-8"))
    assert "20261218_dfowler_ETV6_abundance_basal" in payload["score_set"]["methodText"]
    assert Path(bundle["scores_csv"]).exists() and Path(bundle["counts_csv"]).exists()

    # Offline mocked requests.Session verifying exact headers, private draft creation, and zero /publish call
    class _FakeResp:
        def __init__(self, payload: object = None, text: str = "", ok: bool = True) -> None:
            self._payload = payload
            self.text = text
            self.ok = ok

        def raise_for_status(self) -> None:
            if not self.ok:
                raise RuntimeError("HTTP error")

        def json(self) -> object:
            return self._payload

    class _FakeSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, dict]] = []
            self.published_urns = {"urn:mavedb:00000001-a-1"}

        def get(self, url: str, headers: dict | None = None, timeout: int = 30) -> _FakeResp:
            self.calls.append(("GET", url, headers or {}))
            if url.endswith("/licenses/active"):
                return _FakeResp([{"id": 5, "shortName": "CC0 1.0"}])
            if url.endswith("/variant-details"):
                nd = "\n".join(
                    [
                        json.dumps(
                            {
                                "urn": "tmp:00000099-a-1#1",
                                "targetHgvs": "p.Arg369Trp",
                                "referenceHgvs": "NP_001978.1:p.Arg369Trp",
                                "assayLevel": "protein",
                                "mapped": {"protein": {"hgvs": "NP_001978.1:p.Arg369Trp"}},
                                "alleles": {
                                    "ga4gh:VA.g1": {"level": "genomic", "hgvs": "NC_000012.12:g.11885974C>T", "isFocus": False},
                                    "ga4gh:VA.c1": {"level": "cdna", "hgvs": "NM_001987.5:c.1105C>T", "isFocus": False},
                                },
                                "annotations": {
                                    "ga4gh:VA.g1": {
                                        "clinvar": [{"clinvarVariationId": "12345", "clinicalSignificance": "Pathogenic"}],
                                        "gnomad": {"dbIdentifier": "12-11885974-C-T", "alleleFrequency": 1e-5},
                                    }
                                },
                                "clingenAlleleId": "CA12345",
                                "preMapped": {"id": "ga4gh:VA.pre"},
                                "postMapped": {"id": "ga4gh:VA.post"},
                            }
                        ),
                        json.dumps(
                            {
                                "urn": "tmp:00000099-a-1#2",
                                "targetHgvs": "p.Ser2=",
                                "referenceHgvs": "NP_001978.1:p.Ser2=",
                                "assayLevel": "protein",
                                "mapped": {"protein": {"hgvs": "NP_001978.1:p.Ser2="}},
                                "alleles": {},
                                "annotations": {},
                            }
                        ),
                    ]
                )
                return _FakeResp(text=nd + "\n")
            if url.endswith("/clinical-controls"):
                return _FakeResp({"controls": []})
            if url.endswith("/gnomad-variants"):
                return _FakeResp({"variants": []})
            if url.endswith("/urn:mavedb:00000001-a-1"):
                return _FakeResp(
                    {
                        "urn": "urn:mavedb:00000001-a-1",
                        "private": False,
                        "publishedDate": "2026-01-01T00:00:00Z",
                    }
                )
            if "/experiments/" in url:
                return _FakeResp({"urn": "tmp:00000099-a", "publishedDate": None})
            return _FakeResp(
                {
                    "urn": "tmp:00000099-a-1",
                    "private": True,
                    "publishedDate": None,
                    "experiment": {"urn": "tmp:00000099-a"},
                    "processingState": "completed",
                    "mappingState": "completed",
                }
            )

        def post(self, url: str, json: object = None, files: object = None, data: object = None, headers: dict | None = None, timeout: int = 60) -> _FakeResp:
            self.calls.append(("POST", url, headers or {}))
            assert "/publish" not in url  # Strict invariant: never auto-publish
            if url.endswith("/experiments/"):
                return _FakeResp({"urn": "tmp:00000099-a"})
            if url.endswith("/score-sets/"):
                return _FakeResp({"urn": "tmp:00000099-a-1", "private": True})
            if url.endswith("/variants/data"):
                return _FakeResp({"urn": "tmp:00000099-a-1", "private": True, "processingState": "completed", "mappingState": "completed"})
            return _FakeResp({})

        def put(self, url: str, json: object = None, headers: dict | None = None, timeout: int = 60) -> _FakeResp:
            self.calls.append(("PUT", url, headers or {}))
            assert "experimentUrn" not in (json or {})  # ScoreSetUpdate omits experimentUrn
            return _FakeResp({"urn": "tmp:00000099-a-1", "private": True})

        def delete(self, url: str, headers: dict | None = None, timeout: int = 60) -> _FakeResp:
            self.calls.append(("DELETE", url, headers or {}))
            return _FakeResp({})

    fake = _FakeSession()
    receipt = upload_mavedb_draft(cfg, layout, api_key="secret-test-key", poll_seconds=0, session=fake)  # type: ignore[arg-type]
    assert receipt["score_set_urn"] == "tmp:00000099-a-1"
    assert receipt["private"] is True
    assert receipt["replaced_existing"] is False
    assert any(h.get("X-API-key") == "secret-test-key" for _, _, h in fake.calls)
    # Verify API key is NEVER written to receipt on disk
    receipt_disk = (layout.root / "mavedb" / "upload_receipt.json").read_text(encoding="utf-8")
    assert "secret-test-key" not in receipt_disk

    # Replace existing private draft in place
    rep = upload_mavedb_draft(
        cfg,
        layout,
        api_key="secret-test-key",
        score_set_urn="tmp:00000099-a-1",
        poll_seconds=0,
        session=fake,  # type: ignore[arg-type]
    )
    assert rep["replaced_existing"] is True
    assert any(m == "PUT" and u.endswith("/score-sets/tmp:00000099-a-1") for m, u, _ in fake.calls)

    # Refuse replacing or deleting a published score set
    import pytest

    with pytest.raises(RuntimeError, match="published"):
        upload_mavedb_draft(
            cfg,
            layout,
            api_key="secret-test-key",
            score_set_urn="urn:mavedb:00000001-a-1",
            poll_seconds=0,
            session=fake,  # type: ignore[arg-type]
        )
    with pytest.raises(RuntimeError, match="published"):
        delete_mavedb_draft("urn:mavedb:00000001-a-1", api_key="secret-test-key", session=fake)  # type: ignore[arg-type]

    # Delete private draft score set + parent draft experiment
    del_res = delete_mavedb_draft(
        "tmp:00000099-a-1",
        delete_experiment=True,
        api_key="secret-test-key",
        session=fake,  # type: ignore[arg-type]
    )
    assert [d["urn"] for d in del_res["deleted"]] == ["tmp:00000099-a-1", "tmp:00000099-a"]

    ann = fetch_mavedb_annotations("tmp:00000099-a-1", layout.root / "mavedb" / "annotations", api_key="secret-test-key", session=fake)  # type: ignore[arg-type]
    assert ann["n_mapped_variants"] == 2
    parsed = parse_variant_details_ndjson(Path(ann["variant_details_ndjson"]).read_text(encoding="utf-8"))
    assert parsed.iloc[0]["clingen_allele_id"] == "CA12345"
    assert parsed.iloc[0]["post_mapped_vrs_id"] == "ga4gh:VA.post"
    assert parsed.iloc[0]["mavedb_grch38_snv_ids"] == "12-11885974-C-T"
    assert parsed.iloc[0]["mavedb_hgvs_c_snvs"] == "c.1105C>T"
    assert mavehgvs_pro_to_short("p.Glu3_Thr4delinsAla") == "E3_T4delinsA"

    # Cross-check local annotated table vs MaveDB reverse-translated mappings
    ann_df = clean_df.copy()
    ann_df["grch38_snv_ids"] = ["", "12-11885974-C-T", "", "", ""]
    ann_df["hgvs_c_snvs"] = ["", "c.1105C>T", "", "", ""]
    ann_df["clinvar_class"] = ["", "P/LP", "", "", ""]
    ann_df["clinvar_stars"] = [np.nan, 2, np.nan, np.nan, np.nan]
    ann_df["gnomad_af"] = [0.0, 1e-5, 0.0, 0.0, 0.0]
    ann_df["gnomad_variant_id"] = ["", "12-11885974-C-T", "", "", ""]
    ann_df.to_csv(layout.data_processed / "variant_scores_annotated.tsv", sep="\t", index=False)

    cmp_res = compare_local_vs_mavedb_mappings(layout, layout.root / "mavedb" / "annotations")
    assert cmp_res["verdict"] == "PASS"
    assert cmp_res["genomic_grch38_snv"]["n_both_snv_exact_match"] == 1
    assert cmp_res["genomic_grch38_snv"]["snv_exact_agreement_rate"] == 1.0
    assert cmp_res["cdna_snv"]["n_both_exact_match"] == 1
    assert cmp_res["clinvar_missense"]["n_both"] == 1
    assert cmp_res["gnomad_missense"]["n_vid_exact_match"] == 1
    assert Path(cmp_res["discrepancies_tsv"]).exists()


def test_apply_position_offset_with_min_pos() -> None:
    """Verify construct-to-canonical +offset shifts single, delins, range, and multi-mutant sites cleanly."""
    df = pd.DataFrame(
        [
            {"variant": "WT", "hgvs_p": "WT", "variant_category": "WT", "wt_aa": "", "mut_aa": "", "position": np.nan},
            {"variant": "D1469V_std", "hgvs_p": "", "variant_category": "standard", "wt_aa": "", "mut_aa": "", "position": np.nan},
            {"variant": "Q2fs", "hgvs_p": "p.Gln2fs", "variant_category": "frameshift", "wt_aa": "Q", "mut_aa": "fs", "position": 2},
            {"variant": "Q1052fs*12", "hgvs_p": "p.Gln1052fsTer12", "variant_category": "frameshift", "wt_aa": "Q", "mut_aa": "fs", "position": 1052},
            {"variant": "S1052A", "hgvs_p": "p.Ser1052Ala", "variant_category": "missense", "wt_aa": "S", "mut_aa": "A", "position": 1052},
            {"variant": "P1053del", "hgvs_p": "p.Pro1053del", "variant_category": "3nt deletion", "wt_aa": "P", "mut_aa": "-", "position": 1053},
            {"variant": "H1054*", "hgvs_p": "p.His1054Ter", "variant_category": "nonsense", "wt_aa": "H", "mut_aa": "*", "position": 1054},
            {"variant": "H1054_V1055delinsL", "hgvs_p": "p.His1054_Val1055delinsLeu", "variant_category": "3nt deletion", "wt_aa": "H", "mut_aa": "delinsL", "position": 1054},
            {"variant": "F1068_K1069delins*", "hgvs_p": "p.Phe1068_Lys1069delinsTer", "variant_category": "other", "wt_aa": "F", "mut_aa": "delins*", "position": 1068},
            {"variant": "L1056H|G1079C", "hgvs_p": "p.[Leu1056His;Gly1079Cys]", "variant_category": "other", "wt_aa": "", "mut_aa": "", "position": 1056},
            {"variant": "A10V|G1079C", "hgvs_p": "p.[Ala10Val;Gly1079Cys]", "variant_category": "other", "wt_aa": "", "mut_aa": "", "position": 10},
        ]
    )
    shifted = apply_position_offset(df, 681, min_pos=986)
    assert list(shifted["variant"]) == [
        "WT",
        "D1469V_std",
        "Q2fs",
        "Q1733fs*12",
        "S1733A",
        "P1734del",
        "H1735*",
        "H1735_V1736delinsL",
        "F1749_K1750delins*",
        "L1737H|G1760C",
        "A10V|G1760C",
    ]
    assert list(shifted["hgvs_p"]) == [
        "WT",
        "",
        "p.Gln2fs",
        "p.Gln1733fsTer12",
        "p.Ser1733Ala",
        "p.Pro1734del",
        "p.His1735Ter",
        "p.His1735_Val1736delinsLeu",
        "p.Phe1749_Lys1750delinsTer",
        "p.[Leu1737His;Gly1760Cys]",
        "p.[Ala10Val;Gly1760Cys]",
    ]
    assert int(shifted.loc[4, "position"]) == 1733
    assert int(shifted.loc[4, "construct_position"]) == 1052
    assert shifted.loc[4, "construct_variant"] == "S1052A"
    assert int(shifted.loc[2, "position"]) == 2
    assert int(shifted.loc[10, "position"]) == 10
    assert to_mavehgvs_pro(shifted.loc[7, "variant"], variant_category="3nt deletion") == "p.His1735_Val1736delinsLeu"
    assert to_mavehgvs_pro(shifted.loc[8, "variant"], variant_category="other") == "p.Phe1749_Lys1750delinsTer"


def test_tiled_region_plotting(tmp_path: Path) -> None:
    """Verify domain architecture and heatmap render cleanly for a sub-region tile inside a large protein."""
    domains = [
        {"name": "A1", "start": 20, "end": 355},
        {"name": "A3", "start": 1709, "end": 2038},
        {"name": "C2", "start": 2192, "end": 2351},
    ]
    res_dom = plot_domain_architecture(
        "F8",
        2351,
        domains,
        construct_tag="BDD-F8 (F8-N6)",
        assayed_range=(1733, 1752),
        out_dir=tmp_path,
    )
    assert Path(res_dom["png"]).exists()

    pos_rows = [
        {
            "position": p,
            "wt_aa": "A",
            "domain": "A3" if 1709 <= p <= 2038 else "Unannotated / Linker",
            "n_missense": 5 if 1733 <= p <= 1752 else 0,
            "mean_score": 0.9 if 1733 <= p <= 1752 else np.nan,
            "secondary_structure": "sheet",
        }
        for p in range(1, 2352)
    ]
    pos_df = pd.DataFrame(pos_rows)
    clean_rows = [
        {"variant": f"A{p}V", "variant_category": "missense", "position": p, "wt_aa": "A", "mut_aa": "V", "score_clean": 0.85}
        for p in range(1733, 1753)
    ]
    clean_df = pd.DataFrame(clean_rows)
    res_hm = plot_domain_heatmap(clean_df, pos_df, domains, "F8", tmp_path, wt_center=1.0, low_cutoff=0.8)
    assert Path(res_hm["png"]).exists()


def test_multi_tile_assembly_sync_publish_and_catalog(tmp_path: Path) -> None:
    """Verify multi-tile stitching, overlap QC, sync-to-seqtoscore, and ASSEMBLED_DATASETS publish/catalog."""
    import os

    from dms_basic_analysis.config import AnalysisConfig, ProjectLayout, TileSourceConfig
    from dms_basic_analysis.publish import (
        build_analysis_provenance,
        build_assembled_catalog,
        publish_assembled_dataset,
        sync_qc_to_seqtoscore,
    )
    from dms_basic_analysis.qc_filter import assemble_tiles

    # Simulate two overlapping tiles (e.g. RET SB1 aa 3-12 and SB2 aa 10-20, overlap at 10-12)
    rng = np.random.default_rng(7)
    rows_a = [
        {"variant": "WT", "hgvs_p": "p.=", "variant_category": "WT", "wt_aa": "", "mut_aa": "", "position": np.nan, "score_1": 1.0, "score_2": 1.0, "quant_barcodes_rep_1": 50, "quant_barcodes_rep_2": 50},
    ]
    rows_b = [
        {"variant": "WT", "hgvs_p": "p.=", "variant_category": "WT", "wt_aa": "", "mut_aa": "", "position": np.nan, "score_1": 1.0, "score_2": 1.0, "quant_barcodes_rep_1": 40, "quant_barcodes_rep_2": 40},
    ]
    for p in range(3, 13):
        rows_a.append({"variant": f"A{p}A", "hgvs_p": f"p.Ala{p}=", "variant_category": "synonymous", "wt_aa": "A", "mut_aa": "A", "position": p, "score_1": 1.0, "score_2": 1.01, "quant_barcodes_rep_1": 12, "quant_barcodes_rep_2": 12})
        for m in ("C", "D", "E", "G"):
            v = float(0.2 + 0.08 * p + rng.normal(0, 0.02))
            rows_a.append({"variant": f"A{p}{m}", "hgvs_p": f"p.Ala{p}Cys", "variant_category": "missense", "wt_aa": "A", "mut_aa": m, "position": p, "score_1": v, "score_2": v + 0.02, "quant_barcodes_rep_1": 15, "quant_barcodes_rep_2": 15})
    for p in range(10, 21):
        rows_b.append({"variant": f"A{p}A", "hgvs_p": f"p.Ala{p}=", "variant_category": "synonymous", "wt_aa": "A", "mut_aa": "A", "position": p, "score_1": 0.99, "score_2": 1.02, "quant_barcodes_rep_1": 25, "quant_barcodes_rep_2": 25})
        for m in ("C", "D", "E", "G"):
            v = float(0.2 + 0.08 * p + rng.normal(0, 0.02))
            rows_b.append({"variant": f"A{p}{m}", "hgvs_p": f"p.Ala{p}Cys", "variant_category": "missense", "wt_aa": "A", "mut_aa": m, "position": p, "score_1": v, "score_2": v - 0.01, "quant_barcodes_rep_1": 25, "quant_barcodes_rep_2": 25})

    cfg = AnalysisConfig(project_dir=str(tmp_path / "RET" / "20261222_SB1_SB2"))
    cfg.protein.gene = "RET"
    cfg.protein.uniprot_id = "P07949"
    cfg.assay.assay_type = "labelseq_activity"
    cfg.assay.condition = "No_treatment"
    t1 = TileSourceConfig(tile_id="SB1", cluster_experiment_dir="/net/fowler/vol1/shared/pipeline_outputs/LABELSEQ/20261118_dfowler_RET_SB1-SB2_activity_basal", cell_name="RET_SB1_act__labelseq_activity__No_treatment")
    t2 = TileSourceConfig(tile_id="SB2", cluster_experiment_dir="/net/fowler/vol1/shared/pipeline_outputs/LABELSEQ/20261118_dfowler_RET_SB1-SB2_activity_basal", cell_name="RET_sb2_act__labelseq_activity__No_treatment")
    cfg.sources = [t1, t2]

    assembled, audit = assemble_tiles([(t1, pd.DataFrame(rows_a)), (t2, pd.DataFrame(rows_b))], cfg)
    assert len(audit.tiles) == 2
    assert len(audit.tile_overlaps) == 1
    assert audit.tile_overlaps[0]["overlap_positions"] == [10, 11, 12]
    assert audit.tile_overlaps[0]["n_overlap_variants"] == 15  # 3 syn + 12 missense
    assert audit.tile_overlaps[0]["overlap_pearson_r"] > 0.90
    # Overlap row picks SB2 (25 BCs > 15 BCs) and records both tile_ids
    ov_row = assembled.loc[assembled["variant"] == "A10C"].iloc[0]
    assert ov_row["tile_id"] == "SB2"
    assert ov_row["tile_ids"] == "SB1;SB2"
    assert int((assembled["variant"] == "WT").sum()) == 1

    # Verify sync-to-seqtoscore, provenance, publish, and catalog end-to-end
    layout = ProjectLayout.from_root(tmp_path / "RET" / "20261222_SB1_SB2")
    layout.ensure_dirs()
    cfg.filtering.exclude_replicates = [3]
    cfg.save(layout.config_path)
    assembled.to_csv(layout.data_processed / "variant_scores_annotated.tsv", sep="\t", index=False)
    pd.DataFrame([{"position": p, "n_missense": 4} for p in range(3, 21)]).to_csv(
        layout.data_processed / "position_summary.tsv", sep="\t", index=False
    )
    from dms_basic_analysis.qc_filter import save_filter_audit

    save_filter_audit(audit, layout.data_processed / "filter_audit.json")
    (layout.data_processed / "annotation_summary.json").write_text(
        json.dumps({"uniprot": {"gene": "RET", "uniprot_id": "P07949"}, "mane_select_check": {"status": "PASS", "ensembl_transcript_id": "ENST00000355710"}}),
        encoding="utf-8",
    )
    (layout.report / "RET_variant_effect_map_report.html").write_text("<html>ok</html>", encoding="utf-8")

    # Local sync-to-seqtoscore dry-run detects exclude_replicates patch
    t1_raw = layout.data_raw / "tiles" / "SB1"
    t1_raw.mkdir(parents=True, exist_ok=True)
    (t1_raw / "seqtoscore_config.yaml").write_text("experiment:\n  id: test\n", encoding="utf-8")
    t1.exclude_replicates = [3]
    sync_res = sync_qc_to_seqtoscore(cfg, layout, apply=False)
    assert sync_res["actions"][0]["status"] == "pending_patch"
    assert sync_res["actions"][0]["patch"]["exclude_replicates"] == {
        "RET_SB1_act__labelseq_activity__No_treatment": [3]
    }

    prov = build_analysis_provenance(cfg, layout)
    assert prov["software"]["name"] == "dms_basic_analysis"
    assert prov["assembly"]["n_tiles"] == 2

    # Dry-run publish writes nothing to destination; --confirm publishes and builds catalog
    assembled_root = tmp_path / "ASSEMBLED_DATASETS"
    dry = publish_assembled_dataset(cfg, layout, dest_root=str(assembled_root), dry_run=True)
    assert dry["dry_run"] is True
    assert not assembled_root.exists()

    pub = publish_assembled_dataset(cfg, layout, dest_root=str(assembled_root), note="Initial SB1+SB2 assembly", dry_run=False)
    assert pub["published"] is True
    assert pub["version"] == 1
    assert (assembled_root / "assembled_datasets.tsv").exists()
    assert (assembled_root / "assembled_datasets.html").exists()
    latest_link = assembled_root / "RET" / "latest_labelseq_activity_No_treatment"
    assert latest_link.is_symlink()
    assert os.readlink(latest_link) == "20261222_SB1_SB2"

    # Immutable snapshot guard: re-publishing identical dataset_id without force fails
    import pytest

    with pytest.raises(FileExistsError):
        publish_assembled_dataset(cfg, layout, dest_root=str(assembled_root), dry_run=False)

    # Publishing v2 on the same track auto-supersedes v1 and updates latest symlink
    cfg.publish.dataset_id = "20261223_SB1_SB2_v2"
    cfg.publish.status = "canonical"
    pub2 = publish_assembled_dataset(
        cfg, layout, dest_root=str(assembled_root), note="Frozen canonical v2", dry_run=False
    )
    assert pub2["version"] == 2
    assert pub2["supersedes"] == "20261222_SB1_SB2"
    assert os.readlink(latest_link) == "20261223_SB1_SB2_v2"

    cat_df = pd.read_csv(assembled_root / "assembled_datasets.tsv", sep="\t")
    assert len(cat_df) == 2
    by_id = cat_df.set_index("dataset_id")
    assert by_id.loc["20261222_SB1_SB2", "status"] == "superseded"
    assert by_id.loc["20261223_SB1_SB2_v2", "status"] == "canonical"
    assert int(by_id.loc["20261223_SB1_SB2_v2", "version"]) == 2
    assert by_id.loc["20261223_SB1_SB2_v2", "supersedes"] == "20261222_SB1_SB2"
    assert by_id.loc["20261223_SB1_SB2_v2", "changelog"] == "Frozen canonical v2"
    assert "latest_labelseq_activity_No_treatment" in str(by_id.loc["20261223_SB1_SB2_v2", "latest_symlink"])

    # Canonical snapshot cannot be auto-superseded without replace_canonical=True
    cfg.publish.dataset_id = "20261224_SB1_SB2_v3"
    cfg.publish.status = "active"
    with pytest.raises(RuntimeError, match="canonical"):
        publish_assembled_dataset(cfg, layout, dest_root=str(assembled_root), dry_run=False)

    # Upstream SHA-256 freshness detection in build_assembled_catalog
    upstream_ws = tmp_path / "pipeline_outputs" / "LABELSEQ" / "20261118_dfowler_RET_SB1-SB2_activity_basal"
    cell_dir = upstream_ws / "scores" / "RET_SB1_act__labelseq_activity__No_treatment"
    cell_dir.mkdir(parents=True, exist_ok=True)
    scores_file = cell_dir / "variant_scores.tsv"
    scores_file.write_text("variant\tscore_mean\nWT\t1.0\n", encoding="utf-8")
    # Update v2 provenance to point at our local mock upstream with a mismatched SHA-256
    v2_prov_p = assembled_root / "RET" / "20261223_SB1_SB2_v2" / "analysis_provenance.json"
    v2_prov = json.loads(v2_prov_p.read_text(encoding="utf-8"))
    v2_prov["assembly"]["tiles"][0]["upstream_experiment_dir"] = str(upstream_ws)
    v2_prov["assembly"]["tiles"][0]["scores_sha256"] = "0000000000000000"
    v2_prov_p.write_text(json.dumps(v2_prov, indent=2), encoding="utf-8")

    build_assembled_catalog(assembled_root, pipeline_outputs_root=tmp_path / "pipeline_outputs")
    cat_stale = pd.read_csv(assembled_root / "assembled_datasets.tsv", sep="\t").set_index("dataset_id")
    assert cat_stale.loc["20261223_SB1_SB2_v2", "freshness"] == "stale_upstream"
    assert "upstream changed" in str(cat_stale.loc["20261223_SB1_SB2_v2", "warnings"])


def test_report_surfaces_upstream_excluded_replicates_and_reasons(tmp_path: Path) -> None:
    layout = ProjectLayout.from_root(tmp_path / "EGFR_TEST")
    layout.ensure_dirs()
    (layout.data_raw / "qc_summary.json").write_text(
        json.dumps(
            {
                "cell": "EGFR_SB2__labelseq_abundance__HSP90i",
                "excluded_replicates": [3],
                "excluded_replicate_reasons": {
                    "3": "Outlier replicate (Rep 1 vs 2 r=0.529; Rep 3 r=0.225-0.244)"
                },
            }
        ),
        encoding="utf-8",
    )

    raw_df = _make_synthetic_scores(n_res=15)
    clean_df, audit = filter_and_reaggregate(raw_df, FilterConfig(auto_detect_outlier_reps=False))
    clean_df["domain"] = "Kinase"
    clean_df["clinvar_stars"] = np.nan
    clean_df["clinvar_class"] = ""
    clean_df["gnomad_af"] = 0.0
    clean_df["am_pathogenicity"] = np.nan
    clean_df["revel_score"] = np.nan
    pos_df = (
        clean_df[clean_df["variant_category"] == "missense"]
        .groupby("position", as_index=False)
        .agg(wt_aa=("wt_aa", "first"), domain=("domain", "first"), n_missense=("score_clean", "count"), mean_score=("score_clean", "mean"))
    )
    pos_df["n_clinvar_plp"] = 0

    cfg = AnalysisConfig(project_dir=str(layout.root))
    cfg.protein.gene = "EGFR"
    cfg.assay.condition = "HSP90i"
    from dataclasses import asdict

    md_path, html_path = generate_report(
        cfg,
        layout,
        filter_audit=asdict(audit),
        annotation_summary={"uniprot": {"uniprot_id": "P00533", "gene": "EGFR", "length": 15, "domains": []}},
        cluster_summary=None,
        figure_paths={},
        clean_df=clean_df,
        pos_df=pos_df,
    )
    md_txt = md_path.read_text(encoding="utf-8")
    html_txt = html_path.read_text(encoding="utf-8")
    assert "Replicate Exclusion Notice (Upstream `seqtoscore`)" in md_txt
    assert "Rep 3" in md_txt
    assert "Outlier replicate (Rep 1 vs 2 r=0.529; Rep 3 r=0.225-0.244)" in md_txt
    assert "Excluded (upstream `seqtoscore`)" in md_txt
    assert "Rep 3 excl upstream" in html_txt
    assert "Outlier replicate (Rep 1 vs 2 r=0.529; Rep 3 r=0.225-0.244)" in html_txt



