"""Replicate QC audit, outlier replicate detection/exclusion, and variant score re-aggregation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from dms_basic_analysis.config import FilterConfig

_REP_COL_RE = re.compile(r"^(?P<prefix>[a-zA-Z0-9_]+)_(?P<rep>\d+)$")
_MISSENSE_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")
_SYN_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")
_NONSENSE_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)(\*|_stop|Ter)$")
_DEL_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)(-|del)$")


@dataclass
class FilterAudit:
    """Machine-readable record of replicate QC and filtering decisions."""

    n_input_variants: int
    n_output_variants: int
    score_prefix: str
    available_replicates: list[int]
    pairwise_pearson: dict[str, float]
    pairwise_spearman: dict[str, float]
    replicate_median_barcodes: dict[int, float]
    replicate_summary: list[dict[str, Any]]
    auto_flagged_replicates: list[dict[str, Any]]
    excluded_replicates: list[int]
    kept_replicates: list[int]
    kept_pairwise_pearson_mean: float | None
    kept_pairwise_spearman_mean: float | None
    synonymous_thresholds: dict[str, float] | None
    class_counts_before: dict[str, int]
    class_counts_after: dict[str, int]
    dropped_reasons: dict[str, int]


def detect_replicate_columns(df: pd.DataFrame, prefix: str = "score") -> list[int]:
    """Return sorted integer replicate IDs for columns named `<prefix>_<int>`."""
    reps: list[int] = []
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    for col in df.columns:
        m = pat.match(col)
        if m:
            reps.append(int(m.group(1)))
    return sorted(reps)


def normalize_variant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure standard variant identity columns exist (works for seqtoscore or generic DMS tables)."""
    out = df.copy()
    if "variant" not in out.columns and "hgvs_p" in out.columns:
        out["variant"] = out["hgvs_p"].astype(str)

    if "variant_category" not in out.columns:
        cats = []
        wt_aas = []
        mut_aas = []
        positions = []
        for v in out["variant"].astype(str):
            v_s = v.strip()
            if v_s.upper() in {"WT", "_WT", "WILDTYPE"}:
                cats.append("WT")
                wt_aas.append("")
                mut_aas.append("")
                positions.append(np.nan)
                continue
            m = _MISSENSE_RE.match(v_s)
            if m:
                w, p, a = m.group(1), int(m.group(2)), m.group(3)
                cats.append("synonymous" if w == a else "missense")
                wt_aas.append(w)
                mut_aas.append(a)
                positions.append(p)
                continue
            m = _NONSENSE_RE.match(v_s)
            if m:
                cats.append("nonsense")
                wt_aas.append(m.group(1))
                mut_aas.append("*")
                positions.append(int(m.group(2)))
                continue
            m = _DEL_RE.match(v_s)
            if m:
                cats.append("3nt deletion")
                wt_aas.append(m.group(1))
                mut_aas.append("-")
                positions.append(int(m.group(2)))
                continue
            if "fs" in v_s.lower():
                cats.append("frameshift")
            else:
                cats.append("other")
            wt_aas.append("")
            mut_aas.append("")
            positions.append(np.nan)
        out["variant_category"] = cats
        if "wt_aa" not in out.columns:
            out["wt_aa"] = wt_aas
        if "mut_aa" not in out.columns:
            out["mut_aa"] = mut_aas
        if "position" not in out.columns:
            out["position"] = positions

    out["position"] = pd.to_numeric(out["position"], errors="coerce")
    return out


_SHORT_VAR_RE = re.compile(r"^([A-Za-z*]+)(\d+)(.*)$")
_HGVSP_SINGLE_RE = re.compile(r"^(p\.\(?[A-Z][a-z]{2})(\d+)(.+)$")


def apply_position_offset(
    df: pd.DataFrame,
    offset: int,
    *,
    min_pos: int = 1,
) -> pd.DataFrame:
    """Remap construct residue positions/variants to canonical UniProt coordinates by +offset.

    Rows with variant_category in {'WT', 'standard'} or numeric position < min_pos are left unshifted
    (supporting internal deletion constructs such as B-domain-deleted Factor VIII). Original values
    are preserved in `construct_position` and `construct_variant`.
    """
    if not offset:
        return df
    out = normalize_variant_columns(df)
    out["construct_position"] = out["position"]
    out["construct_variant"] = out["variant"].astype(str)

    cats = out["variant_category"].astype(str)
    pos_num = pd.to_numeric(out["position"], errors="coerce")
    shift_mask = (~cats.isin({"WT", "standard"})) & pos_num.notna() & (pos_num >= min_pos)

    new_pos = pos_num.copy()
    new_pos.loc[shift_mask] = pos_num.loc[shift_mask] + int(offset)
    out["position"] = new_pos

    new_vars = out["variant"].astype(str).tolist()
    has_hgvsp = "hgvs_p" in out.columns
    new_hgvsp = out["hgvs_p"].astype(str).tolist() if has_hgvsp else []

    for idx in np.where(shift_mask.to_numpy())[0]:
        old_p = int(pos_num.iloc[idx])
        shifted_p = old_p + int(offset)
        v_str = new_vars[idx].strip()
        m_v = _SHORT_VAR_RE.match(v_str)
        if m_v and int(m_v.group(2)) == old_p:
            new_vars[idx] = f"{m_v.group(1)}{shifted_p}{m_v.group(3)}"
        if has_hgvsp:
            h_str = new_hgvsp[idx].strip()
            m_h = _HGVSP_SINGLE_RE.match(h_str)
            if m_h and int(m_h.group(2)) == old_p:
                new_hgvsp[idx] = f"{m_h.group(1)}{shifted_p}{m_h.group(3)}"

    out["variant"] = new_vars
    if has_hgvsp:
        out["hgvs_p"] = new_hgvsp
    return out


def compute_replicate_correlations(
    df: pd.DataFrame, reps: list[int], prefix: str = "score"
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute pairwise Pearson r and Spearman rho across replicate score columns."""
    pearson: dict[str, float] = {}
    spearman: dict[str, float] = {}
    for i, r1 in enumerate(reps):
        c1 = pd.to_numeric(df[f"{prefix}_{r1}"], errors="coerce")
        for r2 in reps[i + 1 :]:
            c2 = pd.to_numeric(df[f"{prefix}_{r2}"], errors="coerce")
            mask = c1.notna() & c2.notna() & np.isfinite(c1) & np.isfinite(c2)
            key = f"rep{r1}_vs_rep{r2}"
            if mask.sum() >= 5:
                r_val, _ = stats.pearsonr(c1[mask], c2[mask])
                rho_val, _ = stats.spearmanr(c1[mask], c2[mask])
                pearson[key] = float(r_val)
                spearman[key] = float(rho_val)
            else:
                pearson[key] = float("nan")
                spearman[key] = float("nan")
    return pearson, spearman


def detect_outlier_replicates(
    df: pd.DataFrame,
    reps: list[int],
    *,
    prefix: str = "score",
    r_threshold: float = 0.45,
    r_margin: float = 0.20,
) -> list[dict[str, Any]]:
    """Flag any replicate whose correlation with peers collapses well below the remaining pairs."""
    if len(reps) < 3:
        return []
    pearson, spearman = compute_replicate_correlations(df, reps, prefix=prefix)
    flagged: list[dict[str, Any]] = []

    for r in reps:
        with_r = [
            v
            for k, v in pearson.items()
            if (k.startswith(f"rep{r}_vs_") or k.endswith(f"_vs_rep{r}")) and np.isfinite(v)
        ]
        without_r = [
            v
            for k, v in pearson.items()
            if not (k.startswith(f"rep{r}_vs_") or k.endswith(f"_vs_rep{r}")) and np.isfinite(v)
        ]
        if not with_r or not without_r:
            continue
        mean_with = float(np.mean(with_r))
        mean_without = float(np.mean(without_r))
        if mean_with < r_threshold and (mean_without - mean_with) >= r_margin:
            bc_note = ""
            bc_col = f"quant_barcodes_rep_{r}"
            if bc_col in df.columns:
                med_r = float(pd.to_numeric(df[bc_col], errors="coerce").median())
                other_meds = [
                    float(pd.to_numeric(df[f"quant_barcodes_rep_{o}"], errors="coerce").median())
                    for o in reps
                    if o != r and f"quant_barcodes_rep_{o}" in df.columns
                ]
                if other_meds:
                    bc_note = (
                        f"; median quant barcodes = {med_r:.1f} vs "
                        f"{np.mean(other_meds):.1f} in other reps"
                    )
            flagged.append(
                {
                    "replicate": r,
                    "mean_pearson_with_others": round(mean_with, 4),
                    "peer_pearson_without_rep": round(mean_without, 4),
                    "reason": (
                        f"Replicate {r} mean pairwise r = {mean_with:.3f} "
                        f"(< {r_threshold:.2f}) vs remaining pairs r = {mean_without:.3f}"
                        f"{bc_note}"
                    ),
                }
            )
    return flagged


def filter_and_reaggregate(
    df: pd.DataFrame,
    cfg: FilterConfig,
    *,
    score_prefix: str = "score",
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, FilterAudit]:
    """Audit replicates, drop bad/excluded replicates, recompute mean/SD/SE/CI, and reclassify."""
    work = normalize_variant_columns(df)
    n_input = len(work)
    class_before = {
        str(k): int(v) for k, v in work["variant_category"].value_counts(dropna=False).items()
    }

    reps = detect_replicate_columns(work, prefix=score_prefix)
    # Fallback to single pre-computed score column if no per-replicate columns exist
    if not reps:
        score_col = f"{score_prefix}_mean" if f"{score_prefix}_mean" in work.columns else "score"
        if score_col not in work.columns:
            raise ValueError(
                f"No replicate columns ({score_prefix}_1..) or '{score_col}' column found."
            )
        work["score_clean"] = pd.to_numeric(work[score_col], errors="coerce")
        work["score_clean_sd"] = pd.to_numeric(
            work.get(f"{score_prefix}_sd", np.nan), errors="coerce"
        )
        work["score_clean_se"] = pd.to_numeric(
            work.get(f"{score_prefix}_se", np.nan), errors="coerce"
        )
        work["score_clean_n_reps"] = pd.to_numeric(
            work.get(f"{score_prefix}_n_reps", 1), errors="coerce"
        )
        cleaned = work[work["score_clean"].notna()].copy()
        syn_thresh = _classify_in_place(cleaned, cfg)
        audit = FilterAudit(
            n_input_variants=n_input,
            n_output_variants=len(cleaned),
            score_prefix=score_prefix,
            available_replicates=[],
            pairwise_pearson={},
            pairwise_spearman={},
            replicate_median_barcodes={},
            replicate_summary=[],
            auto_flagged_replicates=[],
            excluded_replicates=[],
            kept_replicates=[],
            kept_pairwise_pearson_mean=None,
            kept_pairwise_spearman_mean=None,
            synonymous_thresholds=syn_thresh,
            class_counts_before=class_before,
            class_counts_after={
                str(k): int(v)
                for k, v in cleaned["variant_category"].value_counts(dropna=False).items()
            },
            dropped_reasons={"missing_score": int(n_input - len(cleaned))},
        )
        return cleaned, audit

    pearson, spearman = compute_replicate_correlations(work, reps, prefix=score_prefix)
    rep_med_bcs: dict[int, float] = {}
    for r in reps:
        bc_col = f"quant_barcodes_rep_{r}"
        if bc_col in work.columns:
            rep_med_bcs[r] = float(pd.to_numeric(work[bc_col], errors="coerce").median())

    auto_flagged = (
        detect_outlier_replicates(
            work,
            reps,
            prefix=score_prefix,
            r_threshold=cfg.outlier_rep_r_threshold,
            r_margin=cfg.outlier_rep_r_margin,
        )
        if cfg.auto_detect_outlier_reps
        else []
    )

    excl_set = set(cfg.exclude_replicates)
    if cfg.auto_detect_outlier_reps:
        for item in auto_flagged:
            excl_set.add(int(item["replicate"]))

    kept_reps = [r for r in reps if r not in excl_set]
    if not kept_reps:
        raise ValueError(
            f"All replicates ({reps}) were excluded! Check exclude_replicates={cfg.exclude_replicates}."
        )

    kept_cols = [f"{score_prefix}_{r}" for r in kept_reps]
    mat = work[kept_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    n_reps = np.sum(np.isfinite(mat), axis=1)

    with np.errstate(invalid="ignore"):
        mean_arr = np.nanmean(mat, axis=1)
        sd_arr = np.where(n_reps >= 2, np.nanstd(mat, axis=1, ddof=1), np.nan)
        se_arr = np.where(n_reps >= 2, sd_arr / np.sqrt(n_reps), np.nan)
        t_crit = np.where(
            n_reps >= 2,
            stats.t.ppf(1.0 - alpha / 2.0, np.maximum(n_reps - 1, 1)),
            np.nan,
        )
        ci_low = mean_arr - t_crit * se_arr
        ci_high = mean_arr + t_crit * se_arr

    work["score_clean"] = mean_arr
    work["score_clean_sd"] = sd_arr
    work["score_clean_se"] = se_arr
    work["score_clean_ci_low"] = ci_low
    work["score_clean_ci_high"] = ci_high
    work["score_clean_n_reps"] = n_reps

    kept_bc_cols = [f"quant_barcodes_rep_{r}" for r in kept_reps if f"quant_barcodes_rep_{r}" in work.columns]
    if kept_bc_cols:
        bc_mat = work[kept_bc_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            work["mean_quant_barcodes_clean"] = np.nanmean(bc_mat, axis=1)
    elif "mean_quant_barcodes" in work.columns:
        work["mean_quant_barcodes_clean"] = pd.to_numeric(
            work["mean_quant_barcodes"], errors="coerce"
        )

    eff_min_reps = min(max(1, cfg.min_reps), len(kept_reps))
    dropped_reasons: dict[str, int] = {}

    keep_mask = np.isfinite(work["score_clean"].to_numpy(dtype=float))
    dropped_reasons["non_finite_score"] = int((~keep_mask).sum())

    rep_mask = work["score_clean_n_reps"].to_numpy() >= eff_min_reps
    dropped_reasons[f"n_reps<{eff_min_reps}"] = int((keep_mask & ~rep_mask).sum())
    keep_mask &= rep_mask

    if cfg.min_mean_barcodes is not None and "mean_quant_barcodes_clean" in work.columns:
        bc_vals = work["mean_quant_barcodes_clean"].to_numpy(dtype=float)
        # Never drop WT row on barcode threshold
        is_wt = work["variant_category"].astype(str).eq("WT").to_numpy()
        bc_mask = is_wt | (np.isfinite(bc_vals) & (bc_vals >= cfg.min_mean_barcodes))
        dropped_reasons[f"mean_barcodes<{cfg.min_mean_barcodes}"] = int(
            (keep_mask & ~bc_mask).sum()
        )
        keep_mask &= bc_mask

    cleaned = work.loc[keep_mask].copy()
    syn_thresh = _classify_in_place(cleaned, cfg)

    kept_p_vals = [
        v
        for k, v in pearson.items()
        if all(int(tok.replace("rep", "")) in kept_reps for tok in k.split("_vs_"))
        and np.isfinite(v)
    ]
    kept_s_vals = [
        v
        for k, v in spearman.items()
        if all(int(tok.replace("rep", "")) in kept_reps for tok in k.split("_vs_"))
        and np.isfinite(v)
    ]

    # Build per-replicate summary table (one row per replicate with counts, barcodes & vs-other-rep r/rho)
    count_channels = sorted(
        {
            col.rsplit("_", 1)[0].replace("count_", "", 1)
            for col in work.columns
            if col.startswith("count_") and col.rsplit("_", 1)[-1].isdigit()
        }
    )
    rep_summary: list[dict[str, Any]] = []
    for r in reps:
        sc_col = f"{score_prefix}_{r}"
        sc_vals = pd.to_numeric(work[sc_col], errors="coerce")
        bc_col = f"quant_barcodes_rep_{r}"
        med_bc = (
            round(float(pd.to_numeric(work[bc_col], errors="coerce").median()), 2)
            if bc_col in work.columns
            else None
        )
        ch_meds: dict[str, float] = {}
        for ch in count_channels:
            cc = f"count_{ch}_{r}"
            if cc in work.columns:
                ch_meds[ch] = round(float(pd.to_numeric(work[cc], errors="coerce").median()), 1)
        vs_corrs: dict[str, dict[str, float | None]] = {}
        for o in reps:
            if o == r:
                vs_corrs[str(o)] = {"r": None, "rho": None}
            else:
                key = f"rep{min(r, o)}_vs_rep{max(r, o)}"
                rv = pearson.get(key)
                rhov = spearman.get(key)
                vs_corrs[str(o)] = {
                    "r": round(float(rv), 4) if (rv is not None and np.isfinite(rv)) else None,
                    "rho": round(float(rhov), 4) if (rhov is not None and np.isfinite(rhov)) else None,
                }
        rep_summary.append(
            {
                "replicate": int(r),
                "status": "Excluded" if r in excl_set else "Kept",
                "n_scored": int(np.isfinite(sc_vals.to_numpy(dtype=float)).sum()),
                "median_barcodes": med_bc,
                "median_counts_by_channel": ch_meds,
                "vs_replicates": vs_corrs,
            }
        )

    audit = FilterAudit(
        n_input_variants=n_input,
        n_output_variants=len(cleaned),
        score_prefix=score_prefix,
        available_replicates=reps,
        pairwise_pearson=pearson,
        pairwise_spearman=spearman,
        replicate_median_barcodes=rep_med_bcs,
        replicate_summary=rep_summary,
        auto_flagged_replicates=auto_flagged,
        excluded_replicates=sorted(excl_set),
        kept_replicates=kept_reps,
        kept_pairwise_pearson_mean=float(np.mean(kept_p_vals)) if kept_p_vals else None,
        kept_pairwise_spearman_mean=float(np.mean(kept_s_vals)) if kept_s_vals else None,
        synonymous_thresholds=syn_thresh,
        class_counts_before=class_before,
        class_counts_after={
            str(k): int(v)
            for k, v in cleaned["variant_category"].value_counts(dropna=False).items()
        },
        dropped_reasons={k: v for k, v in dropped_reasons.items() if v > 0},
    )
    return cleaned, audit


def _classify_in_place(df: pd.DataFrame, cfg: FilterConfig) -> dict[str, float] | None:
    """Classify variants as low / wt-like / high against synonymous percentile bounds."""
    if not cfg.reclassify_against_synonymous:
        if "classification" in df.columns:
            df["classification_clean"] = df["classification"]
        return None
    syn_scores = df.loc[df["variant_category"] == "synonymous", "score_clean"].dropna()
    if len(syn_scores) < 10:
        df["classification_clean"] = df.get("classification", "unclassified")
        return None
    lo = float(np.percentile(syn_scores, cfg.synonymous_lower_pct))
    hi = float(np.percentile(syn_scores, cfg.synonymous_upper_pct))
    med = float(np.median(syn_scores))
    sd = float(np.std(syn_scores, ddof=1))

    def _lbl(val: float) -> str:
        if not np.isfinite(val):
            return "unclassified"
        if val < lo:
            return "low"
        if val > hi:
            return "high"
        return "wt-like"

    df["classification_clean"] = [_lbl(v) for v in df["score_clean"].to_numpy(dtype=float)]
    return {
        "n_synonymous": int(len(syn_scores)),
        "synonymous_median": round(med, 4),
        "synonymous_sd": round(sd, 4),
        "lower_pct": cfg.synonymous_lower_pct,
        "upper_pct": cfg.synonymous_upper_pct,
        "lower_cutoff": round(lo, 4),
        "upper_cutoff": round(hi, 4),
    }


def save_filter_audit(audit: FilterAudit, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    from dataclasses import asdict

    path.write_text(json.dumps(asdict(audit), indent=2), encoding="utf-8")
