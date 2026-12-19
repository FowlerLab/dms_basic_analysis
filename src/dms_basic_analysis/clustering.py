"""Position-level substitution profile clustering and biochemical/structural interpretation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from dms_basic_analysis.config import ClusteringConfig

# Standard biochemical grouping order for DMS heatmaps & substitution profiles
AA_ORDER: list[str] = list("AVILMFYWSTNQKRHDECGP")
HYDROPHOBIC_AAS = set("AVILMFYW")
POLAR_CHARGED_AAS = set("STNQKRHDE")
CHARGED_AAS = set("KRHDE")
AROMATIC_AAS = set("FYW")


@dataclass
class ClusterSummary:
    """Biochemical and structural summary of one position cluster."""

    cluster_id: int
    label: str
    n_positions: int
    mean_score: float
    sd_score: float
    mean_hydrophobic_score: float
    mean_polar_charged_score: float
    mean_proline_score: float | None
    mean_glycine_score: float | None
    mean_deletion_score: float | None
    mean_rsa: float | None
    frac_buried: float | None
    mean_plddt: float | None
    frac_helix: float | None
    frac_sheet: float | None
    frac_coil: float | None
    mean_alphamissense: float | None
    n_clinvar_plp: int
    top_domains: list[str]
    example_positions: list[str]


@dataclass
class ClusteringResult:
    """Outputs of hierarchical position clustering."""

    optimal_k: int
    silhouette_by_k: dict[int, float]
    position_assignments: pd.DataFrame  # position, cluster_id, cluster_label, pc1, pc2
    profile_matrix: pd.DataFrame  # indexed by position, columns = AA_ORDER (raw NaNs kept)
    imputed_matrix: pd.DataFrame  # indexed by position, columns = AA_ORDER (imputed)
    cluster_summaries: list[ClusterSummary]
    linkage_matrix: np.ndarray


def build_position_matrix(
    scores_df: pd.DataFrame,
    *,
    score_col: str = "score_clean",
    min_missense_per_position: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pivot missense scores to a (position x 20 AA) matrix and impute missing entries for clustering."""
    mis = scores_df[scores_df["variant_category"] == "missense"].copy()
    mis["position"] = pd.to_numeric(mis["position"], errors="coerce")
    mis = mis[mis["position"].notna() & mis["mut_aa"].isin(AA_ORDER)].copy()
    mis["position"] = mis["position"].astype(int)

    mat = mis.pivot_table(
        index="position", columns="mut_aa", values=score_col, aggfunc="mean"
    ).reindex(columns=AA_ORDER)

    # Filter to positions with enough scored substitutions
    counts = mat.notna().sum(axis=1)
    mat = mat.loc[counts >= min_missense_per_position].sort_index()
    if len(mat) < 6:
        # Relax gracefully if dataset is very sparse
        mat = mis.pivot_table(
            index="position", columns="mut_aa", values=score_col, aggfunc="mean"
        ).reindex(columns=AA_ORDER)
        mat = mat.loc[mat.notna().sum(axis=1) >= max(2, min_missense_per_position // 2)].sort_index()

    # Additive row + column effect imputation (standard in DMS position clustering)
    global_mean = float(np.nanmean(mat.to_numpy(dtype=float)))
    row_means = mat.mean(axis=1).fillna(global_mean)
    col_effects = (mat.sub(row_means, axis=0)).mean(axis=0).fillna(0.0)
    expected = pd.DataFrame(
        row_means.to_numpy()[:, None] + col_effects.to_numpy()[None, :],
        index=mat.index,
        columns=mat.columns,
    )
    imputed = mat.fillna(expected).fillna(global_mean)
    return mat, imputed


def _interpret_cluster(
    sub_mat: pd.DataFrame,
    pos_info: pd.DataFrame,
    *,
    global_mean: float,
    syn_low_cutoff: float | None,
) -> str:
    """Assign a concise, biologically meaningful archetype label to a position cluster."""
    mean_sc = float(np.nanmean(sub_mat.to_numpy(dtype=float)))
    hydro = float(np.nanmean(sub_mat[[a for a in AA_ORDER if a in HYDROPHOBIC_AAS]].to_numpy(dtype=float)))
    polar = float(np.nanmean(sub_mat[[a for a in AA_ORDER if a in POLAR_CHARGED_AAS]].to_numpy(dtype=float)))
    pro_vals = sub_mat["P"].dropna()
    pro_sc = float(pro_vals.mean()) if len(pro_vals) else np.nan

    frac_buried = (
        float((pos_info["burial_class"] == "buried").mean())
        if "burial_class" in pos_info.columns and pos_info["burial_class"].notna().any()
        else None
    )
    mean_plddt = (
        float(pos_info["plddt"].mean())
        if "plddt" in pos_info.columns and pos_info["plddt"].notna().any()
        else None
    )
    frac_helix = (
        float((pos_info["secondary_structure"] == "helix").mean())
        if "secondary_structure" in pos_info.columns and pos_info["secondary_structure"].notna().any()
        else None
    )

    low_cut = syn_low_cutoff if syn_low_cutoff is not None else (global_mean - 0.25)

    # Strong gain-of-signal / hyper-abundance (e.g., chromatin release or stabilizing sites)
    if mean_sc > max(1.30, global_mean + 0.25):
        if mean_sc >= 2.05 and frac_buried is not None and frac_buried >= 0.65:
            return "Strong gain-of-signal buried core"
        if frac_buried is not None and frac_buried >= 0.55:
            return "High gain-of-signal structured core"
        if (hydro - polar) >= 0.25:
            return "Hydrophobic-enriched gain-of-signal sites"
        return "Gain-of-signal / elevated-abundance sites"
    # Severely intolerant across nearly all substitutions
    if mean_sc < low_cut - 0.15:
        if frac_buried is not None and frac_buried >= 0.65:
            return "Severely intolerant buried core"
        return "Severely intolerant constrained sites"
    # Hydrophobic-tolerant, polar/charged-intolerant (classic hydrophobic packing core)
    if (hydro - polar) >= 0.14 and mean_sc < global_mean:
        if frac_buried is not None and frac_buried >= 0.50:
            return "Buried hydrophobic packing core (polar-intolerant)"
        return "Hydrophobic-preferring / polar-sensitive"
    # Proline / helix-breaker sensitive
    if np.isfinite(pro_sc) and (mean_sc - pro_sc) >= 0.22 and mean_sc >= low_cut:
        if frac_helix is not None and frac_helix >= 0.45:
            return "Helix-breaker / proline-sensitive sites"
        return "Proline-sensitive structured sites"
    # Moderately sensitive
    if mean_sc < low_cut + 0.08:
        if frac_buried is not None and frac_buried >= 0.50:
            return "Moderately sensitive buried / structural sites"
        return "Moderately sensitive structured sites"
    # Tolerant
    if mean_plddt is not None and mean_plddt < 65.0:
        return "Tolerant disordered / flexible regions"
    if frac_buried is not None and frac_buried <= 0.30:
        return "Tolerant solvent-exposed surface"
    return "Broadly tolerant sites"


def cluster_positions(
    scores_df: pd.DataFrame,
    position_summary: pd.DataFrame,
    cfg: ClusteringConfig,
    *,
    score_col: str = "score_clean",
    syn_low_cutoff: float | None = None,
) -> ClusteringResult:
    """Cluster protein positions by their 20-AA substitution profile and interpret each cluster."""
    raw_mat, imp_mat = build_position_matrix(
        scores_df,
        score_col=score_col,
        min_missense_per_position=cfg.min_missense_per_position,
    )
    X = imp_mat.to_numpy(dtype=float)
    n_pos = X.shape[0]
    if n_pos < 4:
        raise ValueError(f"Too few positions ({n_pos}) with sufficient missense coverage for clustering.")

    Z = linkage(pdist(X, metric="euclidean"), method=cfg.linkage_method)

    k_lo = max(2, min(cfg.k_min, n_pos - 1))
    k_hi = max(k_lo, min(cfg.k_max, n_pos - 1))
    sil_scores: dict[int, float] = {}
    for k in range(k_lo, k_hi + 1):
        lbls = fcluster(Z, t=k, criterion="maxclust")
        if len(set(lbls)) >= 2:
            sil_scores[k] = round(float(silhouette_score(X, lbls)), 4)

    if cfg.fixed_k is not None:
        opt_k = max(2, min(cfg.fixed_k, n_pos - 1))
    elif sil_scores:
        opt_k = max(sil_scores, key=lambda k: sil_scores[k])
    else:
        opt_k = k_lo

    raw_labels = fcluster(Z, t=opt_k, criterion="maxclust")

    # Relabel cluster IDs 1..K sorted by ascending cluster mean score (C1 = most intolerant)
    cluster_means = {
        c: float(np.nanmean(raw_mat.iloc[raw_labels == c].to_numpy(dtype=float)))
        for c in sorted(set(raw_labels))
    }
    ordered_old = sorted(cluster_means, key=lambda c: cluster_means[c])
    remap = {old_c: new_c for new_c, old_c in enumerate(ordered_old, start=1)}
    labels = np.array([remap[c] for c in raw_labels], dtype=int)

    # 2D PCA for cluster visualization
    pca = PCA(n_components=min(2, X.shape[1], X.shape[0]))
    pcs = pca.fit_transform(X)
    pc1 = pcs[:, 0]
    pc2 = pcs[:, 1] if pcs.shape[1] > 1 else np.zeros(n_pos)

    pos_index = raw_mat.index.to_numpy(dtype=int)
    pos_meta = position_summary.set_index("position") if "position" in position_summary.columns else pd.DataFrame()
    global_mean = float(np.nanmean(raw_mat.to_numpy(dtype=float)))

    summaries: list[ClusterSummary] = []
    label_map: dict[int, str] = {}
    seen_labels: dict[str, int] = {}

    for cid in range(1, opt_k + 1):
        mask = labels == cid
        c_positions = pos_index[mask]
        sub_raw = raw_mat.loc[c_positions]
        c_meta = pos_meta.reindex(c_positions) if not pos_meta.empty else pd.DataFrame(index=c_positions)

        base_lbl = _interpret_cluster(
            sub_raw, c_meta, global_mean=global_mean, syn_low_cutoff=syn_low_cutoff
        )
        seen_labels[base_lbl] = seen_labels.get(base_lbl, 0) + 1
        final_lbl = (
            base_lbl if seen_labels[base_lbl] == 1 else f"{base_lbl} ({seen_labels[base_lbl]})"
        )
        label_map[cid] = final_lbl

        vals = sub_raw.to_numpy(dtype=float)
        hydro_vals = sub_raw[[a for a in AA_ORDER if a in HYDROPHOBIC_AAS]].to_numpy(dtype=float)
        polar_vals = sub_raw[[a for a in AA_ORDER if a in POLAR_CHARGED_AAS]].to_numpy(dtype=float)
        pro_vals = sub_raw["P"].dropna()
        gly_vals = sub_raw["G"].dropna()

        def _safe_mean(series_name: str) -> float | None:
            if series_name in c_meta.columns:
                s = pd.to_numeric(c_meta[series_name], errors="coerce").dropna()
                return round(float(s.mean()), 3) if len(s) else None
            return None

        def _safe_frac(series_name: str, val: str) -> float | None:
            if series_name in c_meta.columns:
                s = c_meta[series_name].dropna()
                return round(float((s == val).mean()), 3) if len(s) else None
            return None

        top_domains: list[str] = []
        if "domain" in c_meta.columns:
            vc = c_meta["domain"].fillna("Unannotated").value_counts().head(3)
            top_domains = [f"{d} ({int(cnt)})" for d, cnt in vc.items()]

        # Representative positions (closest to cluster centroid)
        sub_imp = imp_mat.loc[c_positions].to_numpy(dtype=float)
        centroid = np.mean(sub_imp, axis=0)
        dists = np.linalg.norm(sub_imp - centroid, axis=1)
        rep_idx = np.argsort(dists)[:5]
        examples = []
        for r_i in rep_idx:
            p = int(c_positions[r_i])
            wt = str(c_meta.loc[p, "wt_aa"]) if ("wt_aa" in c_meta.columns and pd.notna(c_meta.loc[p, "wt_aa"])) else ""
            examples.append(f"{wt}{p}")

        n_plp = (
            int(pd.to_numeric(c_meta["n_clinvar_plp"], errors="coerce").fillna(0).sum())
            if "n_clinvar_plp" in c_meta.columns
            else 0
        )

        summaries.append(
            ClusterSummary(
                cluster_id=cid,
                label=final_lbl,
                n_positions=int(len(c_positions)),
                mean_score=round(float(np.nanmean(vals)), 3),
                sd_score=round(float(np.nanstd(vals)), 3),
                mean_hydrophobic_score=round(float(np.nanmean(hydro_vals)), 3),
                mean_polar_charged_score=round(float(np.nanmean(polar_vals)), 3),
                mean_proline_score=round(float(pro_vals.mean()), 3) if len(pro_vals) else None,
                mean_glycine_score=round(float(gly_vals.mean()), 3) if len(gly_vals) else None,
                mean_deletion_score=_safe_mean("del_score"),
                mean_rsa=_safe_mean("rsa"),
                frac_buried=_safe_frac("burial_class", "buried"),
                mean_plddt=_safe_mean("plddt"),
                frac_helix=_safe_frac("secondary_structure", "helix"),
                frac_sheet=_safe_frac("secondary_structure", "sheet"),
                frac_coil=_safe_frac("secondary_structure", "coil"),
                mean_alphamissense=_safe_mean("mean_am"),
                n_clinvar_plp=n_plp,
                top_domains=top_domains,
                example_positions=examples,
            )
        )

    assign_df = pd.DataFrame(
        {
            "position": pos_index,
            "cluster_id": labels,
            "cluster_label": [label_map[c] for c in labels],
            "pc1": pc1,
            "pc2": pc2,
        }
    )

    return ClusteringResult(
        optimal_k=opt_k,
        silhouette_by_k=sil_scores,
        position_assignments=assign_df,
        profile_matrix=raw_mat,
        imputed_matrix=imp_mat,
        cluster_summaries=summaries,
        linkage_matrix=Z,
    )


def save_clustering_outputs(result: ClusteringResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    result.position_assignments.to_csv(out_dir / "position_clusters.tsv", sep="\t", index=False)
    summary_payload = {
        "optimal_k": result.optimal_k,
        "silhouette_by_k": result.silhouette_by_k,
        "clusters": [asdict(s) for s in result.cluster_summaries],
    }
    (out_dir / "position_clusters_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
