"""MaveDB export, private-draft API deposition, and mapped variant-details retrieval."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml

from dms_basic_analysis.annotate import AA1_TO_3, AA3_TO_1
from dms_basic_analysis.config import AnalysisConfig, ProjectLayout

DEFAULT_MAVEDB_API = "https://api.mavedb.org/api/v1"
DEFAULT_MAVEDB_WEB = "https://www.mavedb.org"

_REFSEQ_CHR_RE = re.compile(r"^NC_0*(\d+)\.\d+:g\.(\d+)([ACGT])>([ACGT])$")
_CDNA_SNV_RE = re.compile(r":(c\.\d+[ACGT]>[ACGT])$")
_MAVEHGVS_SUB_RE = re.compile(r"^p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|Ter|=|del)$")
_MAVEHGVS_DELINS_RE = re.compile(
    r"^p\.([A-Z][a-z]{2})(\d+)(?:_([A-Z][a-z]{2})(\d+))?delins((?:[A-Z][a-z]{2}|Ter)+)$"
)
_MAVEHGVS_AA3_TOKEN_RE = re.compile(r"[A-Z][a-z]{2}|Ter")

_SINGLE_MISSENSE_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY*])$")
_SINGLE_DEL_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)-$")
_RANGE_DEL_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)_([ACDEFGHIKLMNPQRSTVWY])(\d+)del$")
_DELINS_RE = re.compile(
    r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)(?:_([ACDEFGHIKLMNPQRSTVWY])(\d+))?delins([ACDEFGHIKLMNPQRSTVWY*]+)$"
)
_VALID_MAVEHGVS_PRO_RE = re.compile(
    r"^(_wt|p\.=|"
    r"p\.[A-Z][a-z]{2}\d+(?:[A-Z][a-z]{2}|Ter|=|del|dup)|"
    r"p\.[A-Z][a-z]{2}\d+_[A-Z][a-z]{2}\d+(?:del|dup|ins(?:[A-Z][a-z]{2}|Ter)+)|"
    r"p\.[A-Z][a-z]{2}\d+(?:_[A-Z][a-z]{2}\d+)?delins(?:[A-Z][a-z]{2}|Ter)+)$"
)


def to_mavehgvs_pro(
    variant: str,
    *,
    variant_category: str = "",
    hgvs_p: str = "",
) -> str | None:
    """Convert a seqtoscore variant row to strict single-variant MaveHGVS `hgvs_pro`.

    Returns None for variants without a clean protein-level MaveHGVS representation
    (e.g., frameshifts without nucleotide coordinates).
    """
    v = str(variant or "").strip()
    cat = str(variant_category or "").strip().lower()
    hp = str(hgvs_p or "").strip()
    if hp.lower() == "nan":
        hp = ""

    if v.upper() == "WT" or cat == "wt":
        return "p.="
    if cat == "frameshift" or "fs" in hp.lower():
        return None

    m_sub = _SINGLE_MISSENSE_RE.match(v)
    if m_sub:
        wt, pos, mut = m_sub.group(1), m_sub.group(2), m_sub.group(3)
        wt3 = AA1_TO_3.get(wt)
        if not wt3:
            return None
        if mut == wt or cat == "synonymous":
            return f"p.{wt3}{pos}="
        if mut == "*" or cat == "nonsense":
            return f"p.{wt3}{pos}Ter"
        mut3 = AA1_TO_3.get(mut)
        if not mut3:
            return None
        return f"p.{wt3}{pos}{mut3}"

    m_del = _SINGLE_DEL_RE.match(v)
    if m_del:
        wt, pos = m_del.group(1), m_del.group(2)
        wt3 = AA1_TO_3.get(wt)
        if wt3:
            return f"p.{wt3}{pos}del"

    m_rdel = _RANGE_DEL_RE.match(v)
    if m_rdel:
        w1, p1, w2, p2 = m_rdel.groups()
        w1_3, w2_3 = AA1_TO_3.get(w1), AA1_TO_3.get(w2)
        if w1_3 and w2_3 and int(p1) <= int(p2):
            return f"p.{w1_3}{p1}_{w2_3}{p2}del"
        return None

    m_di = _DELINS_RE.match(v)
    if m_di:
        w1, p1, w2, p2, ins = m_di.groups()
        w1_3 = AA1_TO_3.get(w1)
        ins_parts = ["Ter" if c == "*" else AA1_TO_3.get(c, "") for c in ins]
        if w1_3 and all(ins_parts):
            ins3 = "".join(ins_parts)
            if w2 and p2:
                w2_3 = AA1_TO_3.get(w2)
                if w2_3 and int(p1) <= int(p2):
                    return f"p.{w1_3}{p1}_{w2_3}{p2}delins{ins3}"
                return None
            else:
                return f"p.{w1_3}{p1}delins{ins3}"

    if hp:
        hp_norm = hp.replace("*", "Ter")
        if _VALID_MAVEHGVS_PRO_RE.match(hp_norm):
            return hp_norm
    return None


def _load_optional_json(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _load_optional_narrative(path_str: str) -> dict[str, Any]:
    if not path_str:
        return {}
    p = Path(path_str).expanduser()
    if not p.exists():
        return {}
    if p.suffix.lower() in {".yaml", ".yml"}:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return json.loads(p.read_text(encoding="utf-8"))


def export_mavedb_bundle(
    cfg: AnalysisConfig,
    layout: ProjectLayout,
    *,
    out_dir: Path | None = None,
    include_counts: bool = True,
    orcid_ids: list[str] | None = None,
    license_id: int | None = None,
) -> dict[str, Any]:
    """Export MaveDB-ready scores.csv, counts.csv, column metadata, and draft API payloads."""
    ann_path = layout.data_processed / "variant_scores_annotated.tsv"
    clean_path = layout.data_processed / "variant_scores_clean.tsv"
    src_path = ann_path if ann_path.exists() else clean_path
    if not src_path.exists():
        raise FileNotFoundError(
            f"Missing processed scores table ({clean_path}). Run `dms-analysis filter` (and `annotate`) first."
        )

    df = pd.read_csv(src_path, sep="\t")
    audit = _load_optional_json(layout.data_processed / "filter_audit.json")
    ann_sum = _load_optional_json(layout.data_processed / "annotation_summary.json")
    prov = _load_optional_json(layout.data_raw / "provenance.json")
    narrative = _load_optional_narrative(cfg.report.narrative_file)

    mave_dir = Path(out_dir).expanduser().resolve() if out_dir else (layout.root / "mavedb")
    mave_dir.mkdir(parents=True, exist_ok=True)

    # Map rows to MaveHGVS hgvs_pro
    hgvs_list: list[str | None] = []
    for r in df.itertuples(index=False):
        hp = getattr(r, "hgvs_p", "") if hasattr(r, "hgvs_p") else ""
        hgvs_list.append(
            to_mavehgvs_pro(
                str(getattr(r, "variant", "")),
                variant_category=str(getattr(r, "variant_category", "")),
                hgvs_p=str(hp),
            )
        )
    work = df.copy()
    work["hgvs_pro"] = hgvs_list
    skipped_n = int(work["hgvs_pro"].isna().sum())
    work = work.dropna(subset=["hgvs_pro", "score_clean"]).copy()
    work = work.drop_duplicates(subset=["hgvs_pro"], keep="first").reset_index(drop=True)

    # Build scores.csv (strictly MaveDB-compatible columns: hgvs_pro + score + numeric QC columns)
    # Note: MaveDB rejects metadata entries for standard score columns (`score`, `se`, `sd`), so only
    # custom QC columns are recorded in `score_columns_metadata.json`.
    scores_out = pd.DataFrame({"hgvs_pro": work["hgvs_pro"], "score": work["score_clean"]})
    standard_score_cols = {"score", "se", "sd"}
    score_col_meta: dict[str, dict[str, str]] = {}
    optional_score_cols = [
        ("score_clean_se", "se", "Standard error of the mean across kept replicates"),
        ("score_clean_sd", "sd", "Sample standard deviation across kept replicates (ddof=1)"),
        ("score_clean_ci_low", "ci95_low", "Lower bound of 95% Student's t confidence interval"),
        ("score_clean_ci_high", "ci95_high", "Upper bound of 95% Student's t confidence interval"),
        ("score_clean_n_reps", "n_reps", "Number of kept biological replicates quantifying this variant"),
        ("mean_quant_barcodes_clean", "mean_barcodes", "Mean quantified barcodes per kept replicate"),
    ]
    for src_col, dst_col, desc in optional_score_cols:
        if src_col in work.columns:
            scores_out[dst_col] = work[src_col]
            if dst_col not in standard_score_cols:
                score_col_meta[dst_col] = {"description": desc}

    scores_csv = mave_dir / "scores.csv"
    scores_out.to_csv(scores_csv, index=False)
    score_meta_path = mave_dir / "score_columns_metadata.json"
    score_meta_path.write_text(json.dumps(score_col_meta, indent=2), encoding="utf-8")

    # Build optional counts.csv from kept-replicate channel count columns
    counts_csv: Path | None = None
    count_meta_path: Path | None = None
    kept_reps = set(audit.get("kept_replicates") or [])
    count_cols = [
        c
        for c in work.columns
        if c.startswith("count_")
        and (
            not kept_reps
            or (c.rsplit("_", 1)[-1].isdigit() and int(c.rsplit("_", 1)[-1]) in kept_reps)
        )
    ]
    if include_counts and count_cols:
        counts_out = pd.DataFrame({"hgvs_pro": work["hgvs_pro"]})
        count_col_meta: dict[str, dict[str, str]] = {}
        for cc in count_cols:
            counts_out[cc] = pd.to_numeric(work[cc], errors="coerce").fillna(0).round().astype(int)
            count_col_meta[cc] = {"description": f"Raw read counts for {cc} (kept replicate)"}
        counts_csv = mave_dir / "counts.csv"
        counts_out.to_csv(counts_csv, index=False)
        count_meta_path = mave_dir / "count_columns_metadata.json"
        count_meta_path.write_text(json.dumps(count_col_meta, indent=2), encoding="utf-8")

    # Extract canonical protein sequence & IDs from UniProt cache
    up_meta = ann_sum.get("uniprot") or {}
    uniprot_id = cfg.protein.uniprot_id or up_meta.get("uniprot_id", "")
    ensg = cfg.protein.ensembl_gene_id or up_meta.get("ensembl_gene_id", "")
    gene = cfg.protein.gene or up_meta.get("gene", "TARGET")
    canonical_seq = ""
    up_cache = layout.data_reference / "uniprot.json"
    if up_cache.exists():
        up_raw = json.loads(up_cache.read_text(encoding="utf-8"))
        canonical_seq = str((up_raw.get("sequence") or {}).get("value") or "")

    # Reconcile targetSequence with actual assayed construct wt_aa (e.g., plasmid background SNPs like D311E)
    target_seq = canonical_seq
    construct_diffs: list[str] = []
    if canonical_seq and "position" in work.columns and "wt_aa" in work.columns:
        seq_chars = list(canonical_seq)
        wt_obs = work.dropna(subset=["position", "wt_aa"])
        for pos_val, grp in wt_obs.groupby("position"):
            try:
                p_int = int(pos_val)
            except (TypeError, ValueError):
                continue
            if 1 <= p_int <= len(seq_chars):
                obs_wt = str(grp["wt_aa"].mode().iloc[0]).strip().upper()
                if len(obs_wt) == 1 and obs_wt in AA1_TO_3 and obs_wt != seq_chars[p_int - 1]:
                    construct_diffs.append(f"{seq_chars[p_int - 1]}{p_int}{obs_wt}")
                    seq_chars[p_int - 1] = obs_wt
        target_seq = "".join(seq_chars)

    short_desc = (
        cfg.assay.description
        or f"{gene} ({cfg.assay.construct_tag or 'tagged'}) {cfg.assay.assay_type} ({cfg.assay.condition}) in {cfg.assay.cell_line} cells."
    )
    abstract_txt = str(narrative.get("executive_summary") or short_desc).strip()
    method_parts = [
        f"Assay: {cfg.assay.assay_type} ({cfg.assay.condition}) on {cfg.assay.construct_tag or gene} in {cfg.assay.cell_line}.",
        f"Kept biological replicates: {audit.get('kept_replicates', [])}; excluded: {audit.get('excluded_replicates', [])}.",
        f"Clean scores represent arithmetic means normalized to WT = {cfg.assay.wt_expected:.1f}; "
        f"synonymous 2.5–97.5% range: {(audit.get('synonymous_thresholds') or {}).get('lower_cutoff')}–{(audit.get('synonymous_thresholds') or {}).get('upper_cutoff')}.",
    ]
    upstream_exp_ids: list[str] = []
    primary_exp_id = (prov.get("experiment") or {}).get("id") or prov.get("experiment_id")
    if primary_exp_id:
        upstream_exp_ids.append(str(primary_exp_id))
    for t_info in audit.get("tiles") or []:
        t_dir = str(t_info.get("cluster_experiment_dir") or "")
        if t_dir:
            eid = Path(t_dir).name
            if eid and eid not in upstream_exp_ids:
                upstream_exp_ids.append(eid)
    if upstream_exp_ids:
        method_parts.append(f"Upstream seqtoscore experiment ID(s): {', '.join(upstream_exp_ids)}.")
    if len(audit.get("tiles") or []) > 1:
        tile_desc = ", ".join(
            f"{t.get('tile_id')} (aa {t.get('pos_min')}–{t.get('pos_max')})"
            for t in (audit.get("tiles") or [])
        )
        method_parts.append(
            f"Multi-tile assembly ({cfg.assembly.overlap_policy} overlap resolution, "
            f"scale={cfg.assembly.tile_scale_mode}): {tile_desc}."
        )
    method_txt = " ".join(method_parts)

    ext_ids: list[dict[str, Any]] = []
    if uniprot_id:
        ext_ids.append({"identifier": {"dbName": "UniProt", "identifier": uniprot_id}, "offset": 0})
    if ensg:
        ext_ids.append({"identifier": {"dbName": "Ensembl", "identifier": ensg}, "offset": 0})

    target_gene: dict[str, Any] = {
        "name": gene,
        "category": "protein_coding",
        "externalIdentifiers": ext_ids,
    }
    if target_seq:
        target_gene["targetSequence"] = {
            "sequenceType": "protein",
            "sequence": target_seq,
            "taxonomy": {"code": 9606},
        }

    contributors = [{"orcidId": oid.strip()} for oid in (orcid_ids or []) if oid.strip()]
    exp_payload: dict[str, Any] = {
        "title": f"{gene} {cfg.assay.assay_type} ({cfg.assay.condition})",
        "shortDescription": short_desc[:250],
        "abstractText": abstract_txt,
        "methodText": method_txt,
        "extraMetadata": {
            "pipeline": "dms_basic_analysis",
            "construct_tag": cfg.assay.construct_tag,
            "cell_line": cfg.assay.cell_line,
            "condition": cfg.assay.condition,
        },
    }
    if contributors:
        exp_payload["contributors"] = contributors

    ss_payload: dict[str, Any] = {
        "title": f"{gene} {cfg.assay.assay_type} — {cfg.assay.condition}",
        "shortDescription": short_desc[:250],
        "abstractText": abstract_txt,
        "methodText": method_txt,
        "targetGenes": [target_gene],
        "licenseId": license_id,
        "extraMetadata": {
            "kept_replicates": audit.get("kept_replicates", []),
            "excluded_replicates": audit.get("excluded_replicates", []),
            "n_variants_exported": int(len(scores_out)),
            "construct_vs_canonical_diffs": construct_diffs,
            "upstream_experiment_ids": upstream_exp_ids,
            "n_tiles": len(audit.get("tiles") or []) or 1,
        },
    }
    if contributors:
        ss_payload["contributors"] = contributors

    payload_path = mave_dir / "deposition_payload.json"
    payload_path.write_text(
        json.dumps({"experiment": exp_payload, "score_set": ss_payload}, indent=2),
        encoding="utf-8",
    )

    return {
        "mavedb_dir": str(mave_dir),
        "scores_csv": str(scores_csv),
        "counts_csv": str(counts_csv) if counts_csv else None,
        "score_columns_metadata": str(score_meta_path),
        "count_columns_metadata": str(count_meta_path) if count_meta_path else None,
        "deposition_payload": str(payload_path),
        "n_variants_exported": int(len(scores_out)),
        "n_variants_skipped": skipped_n,
        "construct_vs_canonical_diffs": construct_diffs,
    }


def _resolve_mavedb_api_key(api_key: str | None = None) -> str:
    """Resolve MAVEDB_API_KEY from explicit arg, environment, or ~/.env without ever logging it."""
    if api_key and api_key.strip():
        return api_key.strip()
    env_val = (os.environ.get("MAVEDB_API_KEY") or "").strip()
    if env_val:
        return env_val
    dotenv_path = Path("~/.env").expanduser()
    if dotenv_path.exists():
        for raw_ln in dotenv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw_ln.strip()
            if ln.startswith("export "):
                ln = ln[len("export "):].strip()
            if ln.startswith("MAVEDB_API_KEY="):
                val = ln.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def _raise_for_status_with_body(resp: Any) -> None:
    """Raise RuntimeError with server response body on HTTP errors for clear diagnostics."""
    try:
        resp.raise_for_status()
    except Exception as exc:
        body = (getattr(resp, "text", "") or "").strip()
        if body:
            raise RuntimeError(f"{exc} | server response: {body[:500]}") from exc
        raise


def _mavedb_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Accept": "application/json", "User-Agent": "FowlerLab-dms-basic-analysis/0.1"}
    if api_key:
        headers["X-API-key"] = api_key.strip()
    return headers


def resolve_default_license_id(
    *,
    base_url: str = DEFAULT_MAVEDB_API,
    preferred: tuple[str, ...] = ("CC0", "CC BY 4.0", "CC-BY"),
    session: requests.Session | None = None,
) -> int:
    """Query MaveDB active licenses and return an appropriate default licenseId (preferring CC0 / CC BY)."""
    sess = session or requests.Session()
    resp = sess.get(f"{base_url.rstrip('/')}/licenses/active", headers=_mavedb_headers(None), timeout=30)
    resp.raise_for_status()
    licenses = resp.json() or []
    for pref in preferred:
        for lic in licenses:
            sname = str(lic.get("shortName") or "").upper()
            lname = str(lic.get("longName") or "").upper()
            if pref.upper() in sname or pref.upper() in lname:
                return int(lic["id"])
    if licenses:
        return int(licenses[0]["id"])
    raise RuntimeError("No active licenses returned by MaveDB /licenses/active.")


def _assert_private_draft(obj: dict[str, Any], *, urn: str, resource: str = "score set") -> None:
    """Refuse mutating or deleting any published MaveDB record."""
    pub_date = obj.get("publishedDate")
    if pub_date:
        raise RuntimeError(
            f"Refusing to modify/delete published MaveDB {resource} {urn} (publishedDate={pub_date}). "
            "Published records are immutable; supersede instead."
        )
    if resource == "score set":
        if obj.get("private") is False:
            raise RuntimeError(
                f"Refusing to modify/delete public MaveDB score set {urn} (private=False)."
            )
    elif not str(urn).startswith("tmp:"):
        raise RuntimeError(
            f"Refusing to delete non-temporary MaveDB {resource} {urn} (only `tmp:` drafts may be deleted)."
        )


def upload_mavedb_draft(
    cfg: AnalysisConfig,
    layout: ProjectLayout,
    *,
    api_key: str | None = None,
    base_url: str = DEFAULT_MAVEDB_API,
    experiment_urn: str = "",
    score_set_urn: str = "",
    license_id: int | None = None,
    orcid_ids: list[str] | None = None,
    include_counts: bool = True,
    poll_seconds: int = 0,
    out_dir: Path | None = None,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Create or replace a PRIVATE DRAFT Score Set on MaveDB and upload scores/counts CSVs.

    Pass `score_set_urn` to replace an existing private draft (`tmp:...`) in place via PUT + re-upload.
    Never calls `/publish` — the scientist reviews the private draft on mavedb.org before publishing.
    """
    key = _resolve_mavedb_api_key(api_key)
    if not key:
        raise RuntimeError(
            "Missing MaveDB API key. Sign in at https://www.mavedb.org -> User icon (top right) -> "
            "Settings -> API Key, then set `MAVEDB_API_KEY` in `~/.env` or your environment."
        )

    sess = session or requests.Session()
    headers = _mavedb_headers(key)
    api = base_url.rstrip("/")

    lic_id = license_id if license_id is not None else resolve_default_license_id(base_url=api, session=sess)
    bundle = export_mavedb_bundle(
        cfg,
        layout,
        out_dir=out_dir,
        include_counts=include_counts,
        orcid_ids=orcid_ids,
        license_id=lic_id,
    )
    mave_dir = Path(bundle["mavedb_dir"])
    payloads = json.loads(Path(bundle["deposition_payload"]).read_text(encoding="utf-8"))

    target_ss_urn = score_set_urn.strip()
    replaced_existing = False

    if target_ss_urn:
        # Verify existing score set is a private draft before updating in place
        r_chk = sess.get(f"{api}/score-sets/{target_ss_urn}", headers=headers, timeout=45)
        r_chk.raise_for_status()
        existing = r_chk.json()
        _assert_private_draft(existing, urn=target_ss_urn, resource="score set")
        exp_urn = str(
            experiment_urn.strip()
            or (existing.get("experiment") or {}).get("urn")
            or existing.get("experimentUrn")
            or ""
        )
        ss_update = dict(payloads["score_set"])
        ss_update.pop("experimentUrn", None)
        ss_update["licenseId"] = lic_id
        r_put = sess.put(f"{api}/score-sets/{target_ss_urn}", json=ss_update, headers=headers, timeout=60)
        _raise_for_status_with_body(r_put)
        ss_urn = target_ss_urn
        replaced_existing = True
    else:
        # 1. Create Experiment (unless attaching to an existing experiment URN)
        exp_urn = experiment_urn.strip()
        if not exp_urn:
            r_exp = sess.post(f"{api}/experiments/", json=payloads["experiment"], headers=headers, timeout=60)
            _raise_for_status_with_body(r_exp)
            exp_urn = str(r_exp.json()["urn"])

        # 2. Create PRIVATE draft Score Set
        ss_payload = dict(payloads["score_set"])
        ss_payload["experimentUrn"] = exp_urn
        ss_payload["licenseId"] = lic_id
        r_ss = sess.post(f"{api}/score-sets/", json=ss_payload, headers=headers, timeout=60)
        _raise_for_status_with_body(r_ss)
        ss_obj = r_ss.json()
        ss_urn = str(ss_obj["urn"])

    # 3. Upload scores.csv (and optional counts.csv) with column metadata as multipart form JSON strings
    files: list[tuple[str, tuple[str, bytes, str]]] = [
        ("scores_file", ("scores.csv", Path(bundle["scores_csv"]).read_bytes(), "text/csv")),
    ]
    form_data: dict[str, str] = {}
    score_meta_txt = Path(bundle["score_columns_metadata"]).read_text(encoding="utf-8")
    if json.loads(score_meta_txt):
        form_data["score_columns_metadata"] = score_meta_txt
    if bundle.get("counts_csv") and Path(bundle["counts_csv"]).exists():
        files.append(("counts_file", ("counts.csv", Path(bundle["counts_csv"]).read_bytes(), "text/csv")))
        if bundle.get("count_columns_metadata") and Path(bundle["count_columns_metadata"]).exists():
            count_meta_txt = Path(bundle["count_columns_metadata"]).read_text(encoding="utf-8")
            if json.loads(count_meta_txt):
                form_data["count_columns_metadata"] = count_meta_txt

    r_up = sess.post(
        f"{api}/score-sets/{ss_urn}/variants/data",
        files=files,
        data=form_data,
        headers=headers,
        timeout=180,
    )
    _raise_for_status_with_body(r_up)
    up_obj = r_up.json()

    # 4. Optional bounded polling for async processing/mapping completion
    if poll_seconds > 0:
        deadline = time.time() + poll_seconds
        while time.time() < deadline:
            r_st = sess.get(f"{api}/score-sets/{ss_urn}", headers=headers, timeout=30)
            if r_st.ok:
                up_obj = r_st.json()
                p_st = str(up_obj.get("processingState") or "").lower()
                m_st = str(up_obj.get("mappingState") or "").lower()
                if p_st in {"failed", "error"}:
                    break
                if p_st in {"success", "succeeded", "complete", "completed"} and m_st in {
                    "success",
                    "succeeded",
                    "complete",
                    "completed",
                    "failed",
                    "error",
                }:
                    break
            time.sleep(5.0)

    receipt = {
        "experiment_urn": exp_urn,
        "score_set_urn": ss_urn,
        "web_url": f"{DEFAULT_MAVEDB_WEB}/score-sets/{ss_urn}",
        "private": bool(up_obj.get("private", True)),
        "replaced_existing": replaced_existing,
        "processingState": up_obj.get("processingState"),
        "mappingState": up_obj.get("mappingState"),
        "processingErrors": up_obj.get("processingErrors"),
        "mappingErrors": up_obj.get("mappingErrors"),
        "n_variants_exported": bundle["n_variants_exported"],
        "n_variants_skipped": bundle["n_variants_skipped"],
    }
    receipt_path = mave_dir / "upload_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def delete_mavedb_draft(
    urn: str,
    *,
    resource: str = "score-set",
    delete_experiment: bool = False,
    api_key: str | None = None,
    base_url: str = DEFAULT_MAVEDB_API,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Delete a PRIVATE DRAFT score set (and optionally its parent draft experiment) on MaveDB.

    Strictly verifies `private == True` and `publishedDate is None` before sending DELETE.
    """
    key = _resolve_mavedb_api_key(api_key)
    if not key:
        raise RuntimeError(
            "Missing MaveDB API key. Set `MAVEDB_API_KEY` in `~/.env` or your environment (or pass `--api-key`)."
        )
    target_urn = urn.strip()
    if not target_urn:
        raise ValueError("A score set or experiment URN is required.")

    sess = session or requests.Session()
    headers = _mavedb_headers(key)
    api = base_url.rstrip("/")
    res_norm = resource.strip().lower().replace("_", "-")
    deleted: list[dict[str, Any]] = []

    if res_norm == "score-set":
        r_chk = sess.get(f"{api}/score-sets/{target_urn}", headers=headers, timeout=45)
        _raise_for_status_with_body(r_chk)
        obj = r_chk.json()
        _assert_private_draft(obj, urn=target_urn, resource="score set")
        parent_exp_urn = str(
            (obj.get("experiment") or {}).get("urn") or obj.get("experimentUrn") or ""
        )

        r_del = sess.delete(f"{api}/score-sets/{target_urn}", headers=headers, timeout=300)
        _raise_for_status_with_body(r_del)
        deleted.append({"resource": "score-set", "urn": target_urn, "status_code": getattr(r_del, "status_code", 200)})

        if delete_experiment and parent_exp_urn:
            r_echk = sess.get(f"{api}/experiments/{parent_exp_urn}", headers=headers, timeout=45)
            _raise_for_status_with_body(r_echk)
            eobj = r_echk.json()
            _assert_private_draft(eobj, urn=parent_exp_urn, resource="experiment")
            r_edel = sess.delete(f"{api}/experiments/{parent_exp_urn}", headers=headers, timeout=180)
            _raise_for_status_with_body(r_edel)
            deleted.append(
                {
                    "resource": "experiment",
                    "urn": parent_exp_urn,
                    "status_code": getattr(r_edel, "status_code", 200),
                }
            )
    elif res_norm == "experiment":
        r_echk = sess.get(f"{api}/experiments/{target_urn}", headers=headers, timeout=45)
        _raise_for_status_with_body(r_echk)
        eobj = r_echk.json()
        _assert_private_draft(eobj, urn=target_urn, resource="experiment")
        r_edel = sess.delete(f"{api}/experiments/{target_urn}", headers=headers, timeout=180)
        _raise_for_status_with_body(r_edel)
        deleted.append({"resource": "experiment", "urn": target_urn, "status_code": getattr(r_edel, "status_code", 200)})
    else:
        raise ValueError(f"Unknown resource '{resource}'. Use 'score-set' or 'experiment'.")

    return {"deleted": deleted}


def _refseq_genomic_snv_to_vid(hgvs_g: str) -> str | None:
    """Convert RefSeq GRCh38 SNV HGVS (e.g. `NC_000012.12:g.11885974T>C`) to `12-11885974-T-C`."""
    m = _REFSEQ_CHR_RE.match(str(hgvs_g or "").strip())
    if not m:
        return None
    chr_num = int(m.group(1))
    if 1 <= chr_num <= 22:
        chrom = str(chr_num)
    elif chr_num == 23:
        chrom = "X"
    elif chr_num == 24:
        chrom = "Y"
    elif chr_num == 12920:
        chrom = "MT"
    else:
        return None
    return f"{chrom}-{int(m.group(2))}-{m.group(3)}-{m.group(4)}"


def mavehgvs_pro_to_short(hgvs_pro: str) -> str:
    """Convert a MaveHGVS `hgvs_pro` string back to `seqtoscore` short notation (e.g. `p.Arg369Trp` -> `R369W`)."""
    s = str(hgvs_pro or "").strip()
    if ":" in s:
        s = s.rsplit(":", 1)[-1]
    s = s.replace("(", "").replace(")", "")
    if s in {"_wt", "p.="}:
        return "WT"
    m = _MAVEHGVS_SUB_RE.match(s)
    if m:
        wt3, pos, mut3 = m.groups()
        wt1 = AA3_TO_1.get(wt3)
        if not wt1:
            return s
        if mut3 == "=":
            return f"{wt1}{pos}{wt1}"
        if mut3 == "Ter":
            return f"{wt1}{pos}*"
        if mut3 == "del":
            return f"{wt1}{pos}-"
        mut1 = AA3_TO_1.get(mut3)
        return f"{wt1}{pos}{mut1}" if mut1 else s
    m_di = _MAVEHGVS_DELINS_RE.match(s)
    if m_di:
        w1_3, p1, w2_3, p2, ins_str = m_di.groups()
        w1 = AA3_TO_1.get(w1_3)
        tokens = _MAVEHGVS_AA3_TOKEN_RE.findall(ins_str)
        ins1 = "".join("*" if t == "Ter" else AA3_TO_1.get(t, "") for t in tokens)
        if w1 and ins1 and len(ins1) == len(tokens):
            if w2_3 and p2:
                w2 = AA3_TO_1.get(w2_3)
                if w2:
                    return f"{w1}{p1}_{w2}{p2}delins{ins1}"
            else:
                return f"{w1}{p1}delins{ins1}"
    return s


def parse_variant_details_ndjson(ndjson_text: str) -> pd.DataFrame:
    """Parse MaveDB `/score-sets/{urn}/variant-details` NDJSON into a flat summary DataFrame.

    Extracts both the primary `mapped` triple AND the full cross-layer `alleles` equivalence class
    (reverse-translated genomic GRCh38 SNVs, cDNA SNVs) and `annotations` (ClinVar, gnomAD, VEP).
    """
    cols = [
        "mavedb_variant_urn",
        "variant",
        "target_hgvs",
        "reference_hgvs",
        "assay_level",
        "mapped_protein",
        "mapped_cdna",
        "mapped_genomic",
        "mavedb_grch38_snv_ids",
        "mavedb_genomic_hgvs_all",
        "mavedb_hgvs_c_snvs",
        "mavedb_cdna_hgvs_all",
        "mavedb_n_genomic_alleles",
        "mavedb_n_snv_alleles",
        "mavedb_clinvar_ids",
        "mavedb_clinvar_sigs",
        "mavedb_gnomad_ids",
        "mavedb_gnomad_max_af",
        "mavedb_vep_transcripts",
        "clingen_allele_id",
        "pre_mapped_vrs_id",
        "post_mapped_vrs_id",
    ]
    rows: list[dict[str, Any]] = []
    for raw_ln in ndjson_text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        obj = json.loads(ln)
        mapped = obj.get("mapped") or {}

        def _hgvs_val(slot: Any) -> str:
            if isinstance(slot, dict):
                return str(slot.get("hgvs") or slot.get("value") or "")
            return str(slot or "")

        mapped_pro = _hgvs_val(mapped.get("protein"))
        mapped_cdna = _hgvs_val(mapped.get("cdna"))
        mapped_gen = _hgvs_val(mapped.get("genomic"))
        target_hgvs = str(obj.get("targetHgvs") or "")
        short_var = mavehgvs_pro_to_short(target_hgvs or mapped_pro)

        genomic_hgvs_set: set[str] = set()
        genomic_snv_vids: set[str] = set()
        cdna_hgvs_set: set[str] = set()
        cdna_snv_set: set[str] = set()

        if mapped_gen:
            genomic_hgvs_set.add(mapped_gen)
            vid = _refseq_genomic_snv_to_vid(mapped_gen)
            if vid:
                genomic_snv_vids.add(vid)
        if mapped_cdna:
            cdna_hgvs_set.add(mapped_cdna)
            mc = _CDNA_SNV_RE.search(mapped_cdna)
            if mc:
                cdna_snv_set.add(mc.group(1))

        alleles_map = obj.get("alleles") or {}
        if isinstance(alleles_map, dict):
            for a_info in alleles_map.values():
                if not isinstance(a_info, dict):
                    continue
                lvl = str(a_info.get("level") or "").lower()
                ah = str(a_info.get("hgvs") or "").strip()
                if not ah:
                    continue
                if lvl == "genomic":
                    genomic_hgvs_set.add(ah)
                    vid = _refseq_genomic_snv_to_vid(ah)
                    if vid:
                        genomic_snv_vids.add(vid)
                elif lvl == "cdna":
                    cdna_hgvs_set.add(ah)
                    mc = _CDNA_SNV_RE.search(ah)
                    if mc:
                        cdna_snv_set.add(mc.group(1))

        clinvar_ids: set[str] = set()
        clinvar_sigs: set[str] = set()
        gnomad_ids: set[str] = set()
        gnomad_afs: list[float] = []
        vep_txs: set[str] = set()

        ann_map = obj.get("annotations") or {}
        if isinstance(ann_map, dict):
            for a_ann in ann_map.values():
                if not isinstance(a_ann, dict):
                    continue
                for cv in a_ann.get("clinvar") or []:
                    if not isinstance(cv, dict):
                        continue
                    vid_c = str(cv.get("clinvarVariationId") or cv.get("clinvarAlleleId") or "").strip()
                    if vid_c:
                        clinvar_ids.add(vid_c)
                    sig_c = str(cv.get("clinicalSignificance") or "").strip()
                    if sig_c:
                        clinvar_sigs.add(sig_c)
                gn = a_ann.get("gnomad")
                if isinstance(gn, dict):
                    gid = str(gn.get("dbIdentifier") or "").strip()
                    if gid:
                        gnomad_ids.add(gid)
                    af = gn.get("alleleFrequency")
                    if af is not None:
                        try:
                            gnomad_afs.append(float(af))
                        except (TypeError, ValueError):
                            pass
                vep = a_ann.get("vep")
                if isinstance(vep, dict):
                    tx = str(vep.get("matchedTranscript") or "").strip()
                    if tx:
                        vep_txs.add(tx)

        pre_m = obj.get("preMapped") or {}
        post_m = obj.get("postMapped") or {}
        rows.append(
            {
                "mavedb_variant_urn": str(obj.get("urn") or ""),
                "variant": short_var,
                "target_hgvs": target_hgvs,
                "reference_hgvs": str(obj.get("referenceHgvs") or ""),
                "assay_level": str(obj.get("assayLevel") or ""),
                "mapped_protein": mapped_pro,
                "mapped_cdna": mapped_cdna,
                "mapped_genomic": mapped_gen,
                "mavedb_grch38_snv_ids": ";".join(sorted(genomic_snv_vids)),
                "mavedb_genomic_hgvs_all": ";".join(sorted(genomic_hgvs_set)),
                "mavedb_hgvs_c_snvs": ";".join(sorted(cdna_snv_set)),
                "mavedb_cdna_hgvs_all": ";".join(sorted(cdna_hgvs_set)),
                "mavedb_n_genomic_alleles": len(genomic_hgvs_set),
                "mavedb_n_snv_alleles": len(genomic_snv_vids),
                "mavedb_clinvar_ids": ";".join(sorted(clinvar_ids)),
                "mavedb_clinvar_sigs": ";".join(sorted(clinvar_sigs)),
                "mavedb_gnomad_ids": ";".join(sorted(gnomad_ids)),
                "mavedb_gnomad_max_af": max(gnomad_afs) if gnomad_afs else None,
                "mavedb_vep_transcripts": ";".join(sorted(vep_txs)),
                "clingen_allele_id": str(obj.get("clingenAlleleId") or ""),
                "pre_mapped_vrs_id": str(pre_m.get("id") or "") if isinstance(pre_m, dict) else "",
                "post_mapped_vrs_id": str(post_m.get("id") or "") if isinstance(post_m, dict) else "",
            }
        )
    return pd.DataFrame(rows, columns=cols)


def _split_semi(val: Any) -> set[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return set()
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return set()
    return {tok.strip() for tok in s.split(";") if tok.strip()}


def compare_local_vs_mavedb_mappings(
    layout: ProjectLayout,
    annotations_dir: Path | None = None,
) -> dict[str, Any]:
    """Pressure-test local MANE Select GRCh38 SNV, ClinVar, and gnomAD mappings against MaveDB.

    Writes `mapping_comparison_summary.json` and `mapping_discrepancies.tsv` inside `annotations_dir`.
    """
    ann_dir = (annotations_dir or (layout.root / "mavedb" / "annotations")).expanduser().resolve()
    vd_path = ann_dir / "variant_details.ndjson"
    summary_tsv = ann_dir / "mavedb_variant_summary.tsv"
    if vd_path.exists():
        mdb_df = parse_variant_details_ndjson(vd_path.read_text(encoding="utf-8"))
        mdb_df.to_csv(summary_tsv, sep="\t", index=False)
    elif summary_tsv.exists():
        mdb_df = pd.read_csv(summary_tsv, sep="\t")
    else:
        raise FileNotFoundError(
            f"Missing MaveDB variant details in {ann_dir}. Run `dms-analysis mavedb fetch-annotations` first."
        )

    local_ann_path = layout.data_processed / "variant_scores_annotated.tsv"
    if not local_ann_path.exists():
        raise FileNotFoundError(
            f"Missing local annotated scores table ({local_ann_path}). Run `dms-analysis annotate` first."
        )
    local_df = pd.read_csv(local_ann_path, sep="\t")

    # Also build variant_urn -> short variant map for clinical_controls.json / gnomad_variants.json fallback
    urn_to_var = dict(zip(mdb_df["mavedb_variant_urn"].astype(str), mdb_df["variant"].astype(str)))
    cc_vars: dict[str, set[str]] = {}
    cc_path = ann_dir / "clinical_controls.json"
    if cc_path.exists():
        cc_raw = json.loads(cc_path.read_text(encoding="utf-8"))
        if isinstance(cc_raw, list):
            for rec in cc_raw:
                sig = str(rec.get("clinicalSignificance") or "").strip()
                for lnk in rec.get("clinvarLinks") or []:
                    vshort = urn_to_var.get(str(lnk.get("variantUrn") or ""))
                    if vshort:
                        cc_vars.setdefault(vshort, set()).add(sig or str(rec.get("dbIdentifier") or ""))

    gn_vars: dict[str, set[str]] = {}
    gn_path = ann_dir / "gnomad_variants.json"
    if gn_path.exists():
        gn_raw = json.loads(gn_path.read_text(encoding="utf-8"))
        if isinstance(gn_raw, list):
            for rec in gn_raw:
                gid = str(rec.get("dbIdentifier") or "").strip()
                for lnk in rec.get("variantLinks") or []:
                    vshort = urn_to_var.get(str(lnk.get("variantUrn") or ""))
                    if vshort and gid:
                        gn_vars.setdefault(vshort, set()).add(gid)

    # Deduplicate MaveDB rows by short variant
    mdb_by_var = mdb_df.drop_duplicates(subset=["variant"], keep="first").set_index("variant")

    # Compute expected exportable variants from local_df
    local_exportable: dict[str, dict[str, Any]] = {}
    for rec in local_df.to_dict(orient="records"):
        v_short = str(rec.get("variant") or "").strip()
        mhgvs = to_mavehgvs_pro(
            v_short,
            variant_category=str(rec.get("variant_category") or ""),
            hgvs_p=str(rec.get("hgvs_p") or ""),
        )
        if mhgvs is not None and pd.notna(rec.get("score_clean")):
            local_exportable[v_short] = rec

    discrepancies: list[dict[str, Any]] = []

    # 1. Coverage check
    unmapped_by_mavedb: list[str] = []
    for v_short, rec in local_exportable.items():
        if v_short not in mdb_by_var.index:
            unmapped_by_mavedb.append(v_short)
            if v_short != "WT":
                discrepancies.append(
                    {
                        "variant": v_short,
                        "category": str(rec.get("variant_category") or ""),
                        "check": "coverage_unmapped_in_mavedb",
                        "local_value": str(rec.get("grch38_snv_ids") or ""),
                        "mavedb_value": "",
                    }
                )

    # 2. Genomic SNV & cDNA SNV & ClinVar & gnomAD comparison on overlapping variants
    n_overlap = 0
    n_both_snv_exact = 0
    n_local_subset_mavedb = 0
    n_mavedb_subset_local = 0
    n_snv_mismatch = 0
    n_local_snv_mavedb_none = 0
    n_mavedb_snv_local_none = 0
    n_both_mnv_only = 0

    n_cdna_both_exact = 0
    n_cdna_mismatch = 0

    n_cv_both = 0
    n_cv_local_only = 0
    n_cv_mavedb_only = 0

    n_gn_both = 0
    n_gn_local_only = 0
    n_gn_mavedb_only = 0
    n_gn_vid_exact = 0

    for v_short, rec in local_exportable.items():
        if v_short not in mdb_by_var.index:
            continue
        n_overlap += 1
        cat = str(rec.get("variant_category") or "")
        mrow = mdb_by_var.loc[v_short]

        # Genomic GRCh38 SNV set comparison (missense / synonymous / nonsense)
        if cat in {"missense", "synonymous", "nonsense"}:
            loc_snvs = _split_semi(rec.get("grch38_snv_ids"))
            mdb_snvs = _split_semi(mrow.get("mavedb_grch38_snv_ids"))
            if loc_snvs and mdb_snvs:
                if loc_snvs == mdb_snvs:
                    n_both_snv_exact += 1
                elif loc_snvs < mdb_snvs:
                    n_local_subset_mavedb += 1
                    discrepancies.append(
                        {
                            "variant": v_short,
                            "category": cat,
                            "check": "grch38_snv_local_subset",
                            "local_value": ";".join(sorted(loc_snvs)),
                            "mavedb_value": ";".join(sorted(mdb_snvs)),
                        }
                    )
                elif mdb_snvs < loc_snvs:
                    n_mavedb_subset_local += 1
                    discrepancies.append(
                        {
                            "variant": v_short,
                            "category": cat,
                            "check": "grch38_snv_mavedb_subset",
                            "local_value": ";".join(sorted(loc_snvs)),
                            "mavedb_value": ";".join(sorted(mdb_snvs)),
                        }
                    )
                else:
                    n_snv_mismatch += 1
                    discrepancies.append(
                        {
                            "variant": v_short,
                            "category": cat,
                            "check": "grch38_snv_mismatch",
                            "local_value": ";".join(sorted(loc_snvs)),
                            "mavedb_value": ";".join(sorted(mdb_snvs)),
                        }
                    )
            elif loc_snvs and not mdb_snvs:
                n_local_snv_mavedb_none += 1
                discrepancies.append(
                    {
                        "variant": v_short,
                        "category": cat,
                        "check": "grch38_snv_local_only",
                        "local_value": ";".join(sorted(loc_snvs)),
                        "mavedb_value": str(mrow.get("mavedb_genomic_hgvs_all") or ""),
                    }
                )
            elif mdb_snvs and not loc_snvs:
                n_mavedb_snv_local_none += 1
                discrepancies.append(
                    {
                        "variant": v_short,
                        "category": cat,
                        "check": "grch38_snv_mavedb_only",
                        "local_value": "",
                        "mavedb_value": ";".join(sorted(mdb_snvs)),
                    }
                )
            else:
                n_both_mnv_only += 1

            # cDNA SNV comparison (when both have c. SNVs)
            loc_c = _split_semi(rec.get("hgvs_c_snvs"))
            mdb_c = _split_semi(mrow.get("mavedb_hgvs_c_snvs"))
            if loc_c and mdb_c:
                if loc_c == mdb_c:
                    n_cdna_both_exact += 1
                else:
                    n_cdna_mismatch += 1
                    discrepancies.append(
                        {
                            "variant": v_short,
                            "category": cat,
                            "check": "cdna_snv_mismatch",
                            "local_value": ";".join(sorted(loc_c)),
                            "mavedb_value": ";".join(sorted(mdb_c)),
                        }
                    )

        # ClinVar presence check (missense)
        if cat == "missense":
            loc_cv = str(rec.get("clinvar_class") or "").strip()
            has_loc_cv = bool(loc_cv and loc_cv.lower() != "nan")
            mdb_cv_set = _split_semi(mrow.get("mavedb_clinvar_sigs")) | cc_vars.get(v_short, set())
            has_mdb_cv = bool(mdb_cv_set)
            if has_loc_cv and has_mdb_cv:
                n_cv_both += 1
            elif has_loc_cv and not has_mdb_cv:
                n_cv_local_only += 1
                discrepancies.append(
                    {
                        "variant": v_short,
                        "category": cat,
                        "check": "clinvar_local_only",
                        "local_value": f"{loc_cv} ({rec.get('clinvar_stars', '')}*)",
                        "mavedb_value": "",
                    }
                )
            elif has_mdb_cv and not has_loc_cv:
                n_cv_mavedb_only += 1
                discrepancies.append(
                    {
                        "variant": v_short,
                        "category": cat,
                        "check": "clinvar_mavedb_only",
                        "local_value": "",
                        "mavedb_value": ";".join(sorted(mdb_cv_set)),
                    }
                )

            # gnomAD presence check (missense)
            loc_af = pd.to_numeric(rec.get("gnomad_af"), errors="coerce")
            has_loc_gn = bool(pd.notna(loc_af) and float(loc_af) > 0)
            mdb_gn_ids = _split_semi(mrow.get("mavedb_gnomad_ids")) | gn_vars.get(v_short, set())
            has_mdb_gn = bool(mdb_gn_ids)
            if has_loc_gn and has_mdb_gn:
                n_gn_both += 1
                loc_gid = str(rec.get("gnomad_variant_id") or "").strip()
                if loc_gid and loc_gid in mdb_gn_ids:
                    n_gn_vid_exact += 1
            elif has_loc_gn and not has_mdb_gn:
                n_gn_local_only += 1
                discrepancies.append(
                    {
                        "variant": v_short,
                        "category": cat,
                        "check": "gnomad_local_only",
                        "local_value": f"{rec.get('gnomad_variant_id', '')} (AF={float(loc_af):.2e})",
                        "mavedb_value": "",
                    }
                )
            elif has_mdb_gn and not has_loc_gn:
                n_gn_mavedb_only += 1
                discrepancies.append(
                    {
                        "variant": v_short,
                        "category": cat,
                        "check": "gnomad_mavedb_only",
                        "local_value": "",
                        "mavedb_value": ";".join(sorted(mdb_gn_ids)),
                    }
                )

    n_both_had_snv = n_both_snv_exact + n_local_subset_mavedb + n_mavedb_subset_local + n_snv_mismatch
    snv_exact_rate = (n_both_snv_exact / n_both_had_snv) if n_both_had_snv else None
    mavedb_has_genomic_layer = (n_both_had_snv + n_mavedb_snv_local_none) > 0

    if n_snv_mismatch > 0 or n_cdna_mismatch > 0:
        verdict = "FAIL"
    elif (
        n_local_subset_mavedb > 0
        or n_mavedb_subset_local > 0
        or n_mavedb_snv_local_none > 0
        or (mavedb_has_genomic_layer and n_local_snv_mavedb_none > 0)
    ):
        verdict = "WARN"
    else:
        verdict = "PASS"

    disc_df = pd.DataFrame(
        discrepancies,
        columns=["variant", "category", "check", "local_value", "mavedb_value"],
    )
    disc_tsv = ann_dir / "mapping_discrepancies.tsv"
    disc_df.to_csv(disc_tsv, sep="\t", index=False)

    summary = {
        "verdict": verdict,
        "coverage": {
            "n_local_exportable": len(local_exportable),
            "n_mavedb_mapped": int(len(mdb_by_var)),
            "n_overlap": n_overlap,
            "n_unmapped_by_mavedb": len(unmapped_by_mavedb),
            "unmapped_sample": unmapped_by_mavedb[:20],
        },
        "genomic_grch38_snv": {
            "mavedb_populated_genomic_layer": mavedb_has_genomic_layer,
            "n_both_snv_exact_match": n_both_snv_exact,
            "n_local_subset_of_mavedb": n_local_subset_mavedb,
            "n_mavedb_subset_of_local": n_mavedb_subset_local,
            "n_snv_coordinate_mismatch": n_snv_mismatch,
            "n_local_snv_mavedb_none": n_local_snv_mavedb_none,
            "n_mavedb_snv_local_none": n_mavedb_snv_local_none,
            "n_both_mnv_only": n_both_mnv_only,
            "snv_exact_agreement_rate": round(snv_exact_rate, 6) if snv_exact_rate is not None else None,
        },
        "cdna_snv": {
            "n_both_exact_match": n_cdna_both_exact,
            "n_mismatch": n_cdna_mismatch,
        },
        "clinvar_missense": {
            "n_both": n_cv_both,
            "n_local_only": n_cv_local_only,
            "n_mavedb_only": n_cv_mavedb_only,
        },
        "gnomad_missense": {
            "n_both": n_gn_both,
            "n_vid_exact_match": n_gn_vid_exact,
            "n_local_only": n_gn_local_only,
            "n_mavedb_only": n_gn_mavedb_only,
        },
        "n_total_discrepancy_rows": int(len(disc_df)),
        "discrepancies_tsv": str(disc_tsv),
        "summary_json": str(ann_dir / "mapping_comparison_summary.json"),
    }
    (ann_dir / "mapping_comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def fetch_mavedb_annotations(
    score_set_urn: str,
    out_dir: Path,
    *,
    api_key: str | None = None,
    base_url: str = DEFAULT_MAVEDB_API,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Download MaveDB mapped variant details (VRS + annotations), clinical controls, and gnomAD links.

    No API key is required for public score sets; set `MAVEDB_API_KEY` (or pass `api_key`) for private drafts.
    """
    key = _resolve_mavedb_api_key(api_key) or None
    sess = session or requests.Session()
    headers = _mavedb_headers(key)
    api = base_url.rstrip("/")
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Score set status / metadata
    r_meta = sess.get(f"{api}/score-sets/{score_set_urn}", headers=headers, timeout=45)
    r_meta.raise_for_status()
    meta_obj = r_meta.json()
    meta_path = out_dir / "score_set_status.json"
    meta_path.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")

    # Variant details (streaming NDJSON: VRS + Cat-VRS + VEP/gnomAD/ClinVar annotations)
    r_vd = sess.get(f"{api}/score-sets/{score_set_urn}/variant-details", headers=headers, timeout=180)
    r_vd.raise_for_status()
    vd_text = r_vd.text
    vd_path = out_dir / "variant_details.ndjson"
    vd_path.write_text(vd_text, encoding="utf-8")
    summary_df = parse_variant_details_ndjson(vd_text)
    summary_tsv = out_dir / "mavedb_variant_summary.tsv"
    summary_df.to_csv(summary_tsv, sep="\t", index=False)

    # Clinical controls & gnomAD variants (best-effort; available once mapped)
    controls_path: Path | None = None
    r_cc = sess.get(f"{api}/score-sets/{score_set_urn}/clinical-controls", headers=headers, timeout=60)
    if r_cc.ok:
        controls_path = out_dir / "clinical_controls.json"
        controls_path.write_text(json.dumps(r_cc.json(), indent=2), encoding="utf-8")

    gnomad_path: Path | None = None
    r_gn = sess.get(f"{api}/score-sets/{score_set_urn}/gnomad-variants", headers=headers, timeout=60)
    if r_gn.ok:
        gnomad_path = out_dir / "gnomad_variants.json"
        gnomad_path.write_text(json.dumps(r_gn.json(), indent=2), encoding="utf-8")

    return {
        "score_set_urn": score_set_urn,
        "processingState": meta_obj.get("processingState"),
        "mappingState": meta_obj.get("mappingState"),
        "n_mapped_variants": int(len(summary_df)),
        "score_set_status": str(meta_path),
        "variant_details_ndjson": str(vd_path),
        "mavedb_variant_summary_tsv": str(summary_tsv),
        "clinical_controls_json": str(controls_path) if controls_path else None,
        "gnomad_variants_json": str(gnomad_path) if gnomad_path else None,
    }
