"""Cluster publication (ASSEMBLED_DATASETS/), catalog indexing, and QC feedback back to seqtoscore."""

from __future__ import annotations

import csv
import getpass
import hashlib
import html
import io
import json
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dms_basic_analysis import __version__

if TYPE_CHECKING:
    from dms_basic_analysis.config import AnalysisConfig, ProjectLayout

PROVENANCE_FILENAME = "analysis_provenance.json"
VALID_PUBLISH_STATUSES = ("active", "canonical", "superseded", "test")

CATALOG_COLUMNS = [
    "dataset_id",
    "dataset_track",
    "version",
    "supersedes",
    "status",
    "freshness",
    "owner",
    "analysis_date",
    "gene",
    "uniprot_id",
    "ensembl_transcript_id",
    "mane_select_status",
    "assay_type",
    "condition",
    "construct_tag",
    "n_tiles",
    "tile_ids",
    "assayed_range",
    "n_variants_clean",
    "n_missense",
    "aa_cov_pct",
    "kept_rep_r_mean",
    "clinvar_n_plp",
    "clinvar_n_blb",
    "clinvar_auroc",
    "odds_path_ps3",
    "odds_path_bs3",
    "am_spearman_rho",
    "revel_spearman_rho",
    "optimal_k",
    "mavedb_status",
    "mavedb_score_set_urn",
    "mavedb_experiment_urn",
    "mavedb_url",
    "upstream_experiment_ids",
    "upstream_cells",
    "dms_analysis_version",
    "updated_at",
    "dataset_dir",
    "latest_symlink",
    "report_html",
    "scores_tsv",
    "changelog",
    "warnings",
    "tags",
]


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s or "").strip()).strip("_") or "default"


def compute_dataset_track(
    gene: str,
    assay_type: str,
    condition: str,
    override: str = "",
) -> tuple[str, str]:
    """Return (dataset_track, track_slug) for versioning & `latest_<track_slug>` symlinks."""
    g = _slug(gene).upper()
    if override.strip():
        ts = _slug(override)
        return (ts if ts.upper().startswith(f"{g}__") else f"{g}__{ts}"), ts
    a_slug = _slug(assay_type)
    c_slug = _slug(condition)
    a_norm = re.sub(r"[^a-z0-9]", "", a_slug.lower())
    c_norm = re.sub(r"[^a-z0-9]", "", c_slug.lower())
    if not c_norm or c_norm in a_norm:
        ts = a_slug
    else:
        ts = f"{a_slug}_{c_slug}"
    return f"{g}__{ts}", ts


def _atomic_symlink(link_path: Path, target_rel: str) -> None:
    """Atomically replace a relative symlink (`latest_<track>`) on NFS/local POSIX filesystems."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.parent / f".{link_path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
    try:
        os.symlink(target_rel, tmp_link)
        os.replace(tmp_link, link_path)
    finally:
        if tmp_link.is_symlink():
            try:
                tmp_link.unlink()
            except OSError:
                pass


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_prefix(path: Path, n_chars: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def _git_commit_short() -> str | None:
    try:
        pkg_dir = Path(__file__).resolve().parent
        out = subprocess.check_output(
            ["git", "-C", str(pkg_dir), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        return out or None
    except Exception:
        return None


def _sanitize_tsv_field(val: Any) -> str:
    if val is None:
        return ""
    return re.sub(r"[\t\r\n]+", " ", str(val)).strip()


def _atomic_write_shared(path: Path, text: str) -> None:
    """Atomically write a shared NFS catalog/provenance file with host+PID+nonce temp file and 0o664 mode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    user = re.sub(r"[^A-Za-z0-9._-]+", "_", getpass.getuser() or "user")
    host = re.sub(r"[^A-Za-z0-9._-]+", "_", socket.gethostname().split(".")[0] or "host")
    tmp = path.parent / f".{path.name}.tmp.{user}.{host}.{os.getpid()}.{secrets.token_hex(4)}"
    try:
        tmp.write_text(text, encoding="utf-8")
        try:
            os.chmod(tmp, 0o664)
        except OSError:
            pass
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _infer_date_iso(name: str) -> str:
    m = re.match(r"^(\d{4})(\d{2})(\d{2})[_-]", name)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def build_analysis_provenance(cfg: AnalysisConfig, layout: ProjectLayout) -> dict[str, Any]:
    """Assemble machine-readable analysis_provenance.json linking upstream seqtoscore tiles, QC, & MaveDB."""
    from dms_basic_analysis.fetch import tile_raw_dir

    audit = _load_json_safe(layout.data_processed / "filter_audit.json")
    ann = _load_json_safe(layout.data_processed / "annotation_summary.json")
    cl = _load_json_safe(layout.data_processed / "position_clusters_summary.json")
    mave_rec = _load_json_safe(layout.root / "mavedb" / "upload_receipt.json")
    if not mave_rec.get("score_set_urn"):
        ss_stat = _load_json_safe(layout.root / "mavedb" / "annotations" / "score_set_status.json")
        if ss_stat.get("urn"):
            urn = str(ss_stat["urn"])
            exp_obj = ss_stat.get("experiment") or {}
            mave_rec = {
                "score_set_urn": urn,
                "experiment_urn": str(exp_obj.get("urn", "")) if isinstance(exp_obj, dict) else "",
                "web_url": f"https://www.mavedb.org/score-sets/{urn}",
                "private": bool(ss_stat.get("private", True)),
                "processingState": str(ss_stat.get("processingState", "")),
                "mappingState": str(ss_stat.get("mappingState", "")),
            }

    tiles_cfg = cfg.effective_tiles()
    multi = len(tiles_cfg) > 1 or bool(cfg.sources)
    tile_audit_map = {str(t.get("tile_id")): t for t in (audit.get("tiles") or []) if isinstance(t, dict)}

    upstream_tiles: list[dict[str, Any]] = []
    for t in tiles_cfg:
        tdir = tile_raw_dir(layout, t, multi_tile=multi)
        t_prov = _load_json_safe(tdir / "provenance.json")
        t_exp = t_prov.get("experiment") or {}
        t_scores = tdir / "variant_scores.tsv"
        exp_id = str(t_exp.get("id") or Path(t.cluster_experiment_dir).name or t.tile_id)
        ta = tile_audit_map.get(t.tile_id) or {}
        upstream_tiles.append(
            {
                "tile_id": t.tile_id,
                "upstream_experiment_id": exp_id,
                "upstream_experiment_dir": t.cluster_experiment_dir or t.local_scores_file,
                "upstream_cell_name": t.cell_name,
                "position_offset": ta.get("position_offset", t.position_offset or cfg.protein.position_offset),
                "position_offset_min_pos": ta.get(
                    "position_offset_min_pos", t.position_offset_min_pos or cfg.protein.position_offset_min_pos
                ),
                "pos_min": ta.get("pos_min"),
                "pos_max": ta.get("pos_max"),
                "n_missense": ta.get("n_missense"),
                "kept_replicates": ta.get("kept_replicates", audit.get("kept_replicates") or []),
                "excluded_replicates": ta.get("excluded_replicates", audit.get("excluded_replicates") or []),
                "kept_pairwise_pearson_mean": ta.get("kept_pairwise_pearson_mean"),
                "scores_sha256": _sha256_prefix(t_scores) if t_scores.exists() else "",
            }
        )

    up = ann.get("uniprot") or {}
    mane = ann.get("mane_select_check") or {}
    cv = ann.get("clinvar") or {}
    vep = ann.get("vep") or {}
    am = vep.get("alphamissense") or {}
    rev = vep.get("revel") or {}

    gene = (cfg.protein.gene or up.get("gene") or "TARGET").upper()
    dataset_id = cfg.publish.dataset_id.strip() or f"{layout.root.parent.name}_{layout.root.name}"
    if dataset_id.lower().startswith(f"{gene.lower()}_"):
        # e.g. avoid F8_20261217... duplicating gene in subdir <GENE>/<dataset_id>
        dataset_id = layout.root.name
    dataset_track, track_slug = compute_dataset_track(
        gene, cfg.assay.assay_type, cfg.assay.condition, override=cfg.publish.track
    )
    owner = cfg.publish.owner.strip() or getpass.getuser() or "unknown"
    status = (cfg.publish.status or "active").strip().lower()
    if status not in VALID_PUBLISH_STATUSES:
        status = "active"
    existing_prov = _load_json_safe(layout.root / PROVENANCE_FILENAME)
    existing_ds = existing_prov.get("dataset") or {}
    version = int(existing_ds.get("version") or 1)
    supersedes = str(existing_ds.get("supersedes") or "")
    changelog = cfg.publish.changelog.strip() or str(existing_ds.get("changelog") or "")

    # Compute assayed span & missense coverage from position_summary.tsv if available
    assayed_lo: int | None = None
    assayed_hi: int | None = None
    aa_cov_pct: float | None = None
    n_missense = int((audit.get("class_counts_after") or {}).get("missense", 0))
    pos_path = layout.data_processed / "position_summary.tsv"
    if pos_path.exists():
        try:
            import pandas as pd

            pos_df = pd.read_csv(pos_path, sep="\t")
            scored = pos_df.loc[pd.to_numeric(pos_df["n_missense"], errors="coerce").fillna(0) > 0, "position"]
            if len(scored):
                assayed_lo, assayed_hi = int(scored.min()), int(scored.max())
                n_pos_scored = int(scored.nunique())
                span = assayed_hi - assayed_lo + 1
                # Use assayed position count when there is a large internal construct gap (e.g. BDD-F8 B-domain)
                denom_pos = n_pos_scored if (n_pos_scored > 0 and span > int(1.25 * n_pos_scored)) else span
                aa_cov_pct = round(100.0 * n_missense / max(denom_pos * 19, 1), 1)
        except Exception:
            pass

    mave_status = "none"
    if mave_rec.get("score_set_urn"):
        mave_status = "draft" if mave_rec.get("private", True) else "published"
    elif (layout.root / "mavedb" / "scores.csv").exists():
        mave_status = "exported"

    warnings: list[str] = []
    if mane.get("status") == "MISMATCH":
        warnings.append(f"MANE mismatch ({mane.get('n_mismatches', 0)} pos)")
    if audit.get("excluded_replicates"):
        warnings.append(f"excluded rep(s) {audit['excluded_replicates']}")
    for ov in audit.get("tile_overlaps") or []:
        r_ov = ov.get("overlap_pearson_r")
        if r_ov is not None and r_ov < 0.70:
            warnings.append(f"low overlap r ({ov['tile_a']}/{ov['tile_b']}={r_ov:.2f})")

    report_html_rel = f"report/{gene}_variant_effect_map_report.html"
    report_md_rel = f"report/{gene}_variant_effect_map_report.md"
    ann_scores_rel = "data/processed/variant_scores_annotated.tsv"
    mave_scores_rel = "mavedb/scores.csv" if (layout.root / "mavedb" / "scores.csv").exists() else ""

    now = _utc_now_iso()
    prov = {
        "schema_version": 1,
        "software": {
            "name": "dms_basic_analysis",
            "version": __version__,
            "git_commit": _git_commit_short(),
        },
        "dataset": {
            "id": dataset_id,
            "track": dataset_track,
            "track_slug": track_slug,
            "version": version,
            "supersedes": supersedes,
            "superseded_by": str(existing_ds.get("superseded_by") or ""),
            "changelog": changelog,
            "gene": gene,
            "uniprot_id": cfg.protein.uniprot_id or up.get("uniprot_id", ""),
            "ensembl_gene_id": cfg.protein.ensembl_gene_id or up.get("ensembl_gene_id", ""),
            "ensembl_transcript_id": mane.get("ensembl_transcript_id") or up.get("ensembl_transcript_id", ""),
            "refseq_transcript_id": mane.get("refseq_transcript_id") or up.get("refseq_transcript_id", ""),
            "mane_select_status": mane.get("status", "UNKNOWN"),
            "assay_type": cfg.assay.assay_type,
            "condition": cfg.assay.condition,
            "construct_tag": cfg.assay.construct_tag,
            "cell_line": cfg.assay.cell_line,
            "owner": owner,
            "status": status,
            "analysis_date": _infer_date_iso(dataset_id),
            "updated_at": now,
            "hostname": socket.gethostname(),
            "tags": list(cfg.publish.tags),
        },
        "assembly": {
            "n_tiles": len(upstream_tiles),
            "overlap_policy": cfg.assembly.overlap_policy,
            "tile_scale_mode": cfg.assembly.tile_scale_mode,
            "assayed_min_pos": assayed_lo,
            "assayed_max_pos": assayed_hi,
            "tiles": upstream_tiles,
            "tile_overlaps": audit.get("tile_overlaps") or [],
        },
        "metrics": {
            "n_variants_clean": int(audit.get("n_output_variants") or 0),
            "n_missense": n_missense,
            "aa_cov_pct": aa_cov_pct,
            "kept_rep_r_mean": audit.get("kept_pairwise_pearson_mean"),
            "clinvar_n_plp": cv.get("n_plp") if cv.get("n_plp") is not None else cv.get("n_plp_scored"),
            "clinvar_n_blb": cv.get("n_blb") if cv.get("n_blb") is not None else cv.get("n_blb_scored"),
            "clinvar_auroc": cv.get("auroc_plp_vs_blb") if cv.get("auroc_plp_vs_blb") is not None else cv.get("auroc_plp_vs_syn"),
            "clinvar_auroc_basis": "plp_vs_blb" if cv.get("auroc_plp_vs_blb") is not None else "plp_vs_syn",
            "odds_path_ps3": cv.get("oddspath_pathogenic") if cv.get("oddspath_pathogenic") is not None else cv.get("odds_path_ps3"),
            "odds_path_bs3": cv.get("oddspath_benign") if cv.get("oddspath_benign") is not None else cv.get("odds_path_bs3"),
            "am_spearman_rho": am.get("spearman_rho"),
            "revel_spearman_rho": rev.get("spearman_rho"),
            "optimal_k": cl.get("optimal_k"),
        },
        "mavedb": {
            "status": mave_status,
            "score_set_urn": mave_rec.get("score_set_urn", ""),
            "experiment_urn": mave_rec.get("experiment_urn", ""),
            "web_url": mave_rec.get("web_url", ""),
            "processing_state": mave_rec.get("processingState", ""),
            "mapping_state": mave_rec.get("mappingState", ""),
        },
        "artifacts": {
            "report_html": report_html_rel if (layout.root / report_html_rel).exists() else "",
            "report_md": report_md_rel if (layout.root / report_md_rel).exists() else "",
            "annotated_scores_tsv": ann_scores_rel if (layout.root / ann_scores_rel).exists() else "",
            "mavedb_scores_csv": mave_scores_rel,
        },
        "warnings": warnings,
    }
    _atomic_write_shared(layout.root / PROVENANCE_FILENAME, json.dumps(prov, indent=2))
    return prov


def sync_qc_to_seqtoscore(
    cfg: AnalysisConfig,
    layout: ProjectLayout,
    *,
    apply: bool = False,
    seqtoscore_bin: str = "$HOME/antigravity/seqtoscore/.venv/bin/seqtoscore",
) -> dict[str, Any]:
    """Compare QC decisions (excluded reps, offsets) against upstream seqtoscore configs.

    Dry-run by default: returns exact config.yaml patches and 5-second `seqtoscore score` commands.
    With `apply=True`, patches local seqtoscore workspaces directly (remote cluster workspaces emit
    exact copy-pasteable commands unless run directly on the cluster).
    """
    audit = _load_json_safe(layout.data_processed / "filter_audit.json")
    import yaml

    from dms_basic_analysis.fetch import tile_raw_dir

    tile_audit_map = {str(t.get("tile_id")): t for t in (audit.get("tiles") or []) if isinstance(t, dict)}
    tiles = cfg.effective_tiles()
    multi = len(tiles) > 1 or bool(cfg.sources)

    actions: list[dict[str, Any]] = []
    for t in tiles:
        tdir = tile_raw_dir(layout, t, multi_tile=multi)
        s2s_cfg_p = tdir / "seqtoscore_config.yaml"
        s2s_cfg = yaml.safe_load(s2s_cfg_p.read_text(encoding="utf-8")) if s2s_cfg_p.exists() else {}
        if not isinstance(s2s_cfg, dict):
            s2s_cfg = {}

        ta = tile_audit_map.get(t.tile_id) or {}
        eff_excl = sorted(
            set(ta.get("excluded_replicates") or [])
            | set(t.exclude_replicates)
            | (set(audit.get("excluded_replicates") or []) if not multi else set())
        )
        eff_offset = (
            t.position_offset if t.position_offset is not None else cfg.protein.position_offset
        )
        eff_min_pos = (
            t.position_offset_min_pos
            if t.position_offset_min_pos is not None
            else cfg.protein.position_offset_min_pos
        )

        # Infer library name from cell_name (<library>__<assay>__<condition>)
        lib_name = t.cell_name.split("__")[0] if "__" in t.cell_name else cfg.protein.gene
        patch: dict[str, Any] = {}

        cur_excl = s2s_cfg.get("exclude_replicates") or {}
        cur_cell_excl = cur_excl.get(t.cell_name, []) if isinstance(cur_excl, dict) else cur_excl
        if eff_excl and sorted(int(x) for x in cur_cell_excl) != eff_excl:
            patch["exclude_replicates"] = {t.cell_name or lib_name: eff_excl}

        cur_offs = s2s_cfg.get("position_offsets") or {}
        if eff_offset and int(cur_offs.get(lib_name, 0)) != int(eff_offset):
            patch["position_offsets"] = {lib_name: int(eff_offset)}

        cur_mins = s2s_cfg.get("position_offset_min_pos") or {}
        if eff_offset and eff_min_pos > 1 and int(cur_mins.get(lib_name, 1)) != int(eff_min_pos):
            patch["position_offset_min_pos"] = {lib_name: int(eff_min_pos)}

        if not patch:
            actions.append({"tile_id": t.tile_id, "status": "in_sync", "patch": {}})
            continue

        ws_str = t.cluster_experiment_dir or t.local_scores_file
        is_local = bool(t.local_scores_file and Path(t.local_scores_file).is_dir())
        rec: dict[str, Any] = {
            "tile_id": t.tile_id,
            "workspace": ws_str,
            "cell_name": t.cell_name,
            "status": "pending_patch",
            "patch": patch,
            "rescore_command": (
                f"{seqtoscore_bin} score {ws_str}/manifest.csv -c {ws_str}/config.yaml -o {ws_str}"
                if ws_str
                else ""
            ),
        }

        if apply and is_local:
            local_ws = Path(t.local_scores_file).expanduser().resolve()
            cfg_file = local_ws / "config.yaml"
            raw_c = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
            if not isinstance(raw_c, dict):
                raw_c = {}
            for k, v in patch.items():
                existing = raw_c.get(k)
                if isinstance(existing, dict) and isinstance(v, dict):
                    existing.update(v)
                else:
                    raw_c[k] = v
            cfg_file.write_text(yaml.safe_dump(raw_c, sort_keys=False), encoding="utf-8")
            rec["status"] = "patched_local_config"
            rec["patched_config_path"] = str(cfg_file)
        actions.append(rec)

    return {
        "project_dir": str(layout.root),
        "apply": apply,
        "actions": actions,
    }


def _stage_publish_bundle(layout: ProjectLayout, stage_dir: Path) -> list[str]:
    """Copy curated shareable artifacts (excluding heavy data/reference/ caches) into stage_dir."""
    copied: list[str] = []
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    for rel in (
        "analysis_config.yaml",
        PROVENANCE_FILENAME,
        "data/processed/variant_scores_annotated.tsv",
        "data/processed/variant_scores_clean.tsv",
        "data/processed/position_summary.tsv",
        "data/processed/filter_audit.json",
        "data/processed/annotation_summary.json",
        "data/processed/position_clusters.tsv",
        "data/processed/position_clusters_summary.json",
        "data/processed/figure_manifest.json",
    ):
        src = layout.root / rel
        if src.is_file():
            dst = stage_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel)

    for sub_dir in ("figures", "report", "mavedb"):
        src_d = layout.root / sub_dir
        if src_d.is_dir():
            dst_d = stage_dir / sub_dir
            shutil.copytree(
                src_d,
                dst_d,
                ignore=shutil.ignore_patterns("*.ndjson", ".DS_Store", "*_backup*"),
            )
            for f in sorted(dst_d.rglob("*")):
                if f.is_file():
                    copied.append(str(f.relative_to(stage_dir)))
    return copied


def _scan_local_track_history(
    gene_dir: Path,
    dataset_track: str,
    current_dataset_id: str,
) -> tuple[int, list[tuple[Path, dict[str, Any]]]]:
    """Return (next_version, prior_current_snapshots) for a logical dataset_track under gene_dir."""
    max_ver = 0
    prior_current: list[tuple[Path, dict[str, Any]]] = []
    if not gene_dir.is_dir():
        return 1, []
    for pfile in sorted(gene_dir.glob(f"*/{PROVENANCE_FILENAME}")):
        if pfile.parent.is_symlink():
            continue
        rec = _load_json_safe(pfile)
        ds = rec.get("dataset") or {}
        if ds.get("id") == current_dataset_id:
            continue
        p_track = str(ds.get("track") or "")
        if not p_track:
            p_track, _ = compute_dataset_track(
                str(ds.get("gene") or gene_dir.name),
                str(ds.get("assay_type") or ""),
                str(ds.get("condition") or ""),
            )
        if p_track != dataset_track:
            continue
        max_ver = max(max_ver, int(ds.get("version") or 1))
        if str(ds.get("status") or "active").lower() in {"active", "canonical"}:
            prior_current.append((pfile, rec))
    return max_ver + 1, prior_current


def publish_assembled_dataset(
    cfg: AnalysisConfig,
    layout: ProjectLayout,
    *,
    dest_root: str | None = None,
    cluster_host: str | None = None,
    note: str = "",
    replace_canonical: bool = False,
    force: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Publish an immutable curated bundle into ASSEMBLED_DATASETS/<GENE>/<dataset_id>/,
    auto-superseding prior active snapshots on the same track, updating `latest_<track>` symlink,
    and refreshing the catalog. Safe dry-run by default (`dry_run=True`); pass `--confirm` to write.
    """
    if note.strip():
        cfg.publish.changelog = note.strip()
    prov = build_analysis_provenance(cfg, layout)
    ds = prov["dataset"]
    gene = ds["gene"]
    dataset_id = ds["id"]
    dataset_track = ds["track"]
    track_slug = ds["track_slug"]
    is_test_run = ds.get("status") == "test"

    target_root = (dest_root or cfg.publish.cluster_assembled_root).rstrip("/")
    is_remote = (
        ":" in target_root
        or bool(cluster_host)
        or (dest_root is None and bool(cfg.publish.cluster_host) and not Path(target_root).exists())
    )

    host = cluster_host or ""
    remote_root = target_root
    if ":" in target_root and not Path(target_root).drive:
        host, remote_root = target_root.split(":", 1)
        is_remote = True
    elif is_remote and not host:
        host = cfg.publish.cluster_host or "gs"

    rel_target = f"{gene}/{dataset_id}"
    latest_name = f"latest_{track_slug}"

    # Inspect prior snapshots on this track to determine version & auto-supersede targets
    next_version = int(ds.get("version") or 1)
    prior_current_local: list[tuple[Path, dict[str, Any]]] = []
    will_supersede_ids: list[str] = []
    blocked_canonical: list[str] = []

    if not is_remote and not is_test_run:
        root_p = Path(remote_root).expanduser().resolve()
        next_version, prior_current_local = _scan_local_track_history(
            root_p / gene, dataset_track, dataset_id
        )
        for _pf, prec in prior_current_local:
            pds = prec.get("dataset") or {}
            pid = str(pds.get("id") or _pf.parent.name)
            will_supersede_ids.append(pid)
            if str(pds.get("status") or "").lower() == "canonical":
                blocked_canonical.append(pid)

    if will_supersede_ids and not is_test_run:
        prov["dataset"]["version"] = next_version
        prov["dataset"]["supersedes"] = will_supersede_ids[-1]
        _atomic_write_shared(layout.root / PROVENANCE_FILENAME, json.dumps(prov, indent=2))

    stage_dir = layout.root / ".publish_stage"
    try:
        files = _stage_publish_bundle(layout, stage_dir)
        total_bytes = sum((stage_dir / f).stat().st_size for f in files if (stage_dir / f).is_file())
        plan: dict[str, Any] = {
            "dry_run": dry_run,
            "dataset_id": dataset_id,
            "dataset_track": dataset_track,
            "version": prov["dataset"]["version"],
            "supersedes": prov["dataset"]["supersedes"],
            "will_supersede": will_supersede_ids,
            "latest_symlink": "" if is_test_run else f"{gene}/{latest_name} -> {dataset_id}",
            "changelog": prov["dataset"]["changelog"],
            "status": prov["dataset"]["status"],
            "gene": gene,
            "destination": f"{host}:{remote_root}/{rel_target}" if is_remote else f"{remote_root}/{rel_target}",
            "n_files": len(files),
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "provenance_path": str(layout.root / PROVENANCE_FILENAME),
            "files_sample": files[:15],
        }
        if dry_run:
            return plan

        if blocked_canonical and not replace_canonical:
            raise RuntimeError(
                f"Track '{dataset_track}' already has frozen canonical snapshot(s) {blocked_canonical}. "
                "Re-run with --replace-canonical to explicitly supersede a canonical release."
            )

        if not is_remote:
            root_p = Path(remote_root).expanduser().resolve()
            dst_path = root_p / rel_target
            if dst_path.exists():
                if not force:
                    raise FileExistsError(
                        f"Published snapshot already exists: {dst_path}. "
                        "Use a new dated/versioned dataset_id (immutable snapshots) or pass --force."
                    )
                shutil.rmtree(dst_path)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(stage_dir, dst_path)

            # Flip prior active/canonical snapshots on this track to superseded (never deleting files!)
            if not is_test_run:
                now = _utc_now_iso()
                for pf, prec in prior_current_local:
                    prec.setdefault("dataset", {})["status"] = "superseded"
                    prec["dataset"]["superseded_by"] = dataset_id
                    prec["dataset"]["updated_at"] = now
                    _atomic_write_shared(pf, json.dumps(prec, indent=2))
                _atomic_symlink(root_p / gene / latest_name, dataset_id)

            cat = build_assembled_catalog(root_p)
            plan["published"] = True
            plan["catalog"] = cat
            return plan

        # Remote cluster publish over SSH + rsync with immutable snapshot guard, auto-supersede & latest symlink
        remote_ds = f"{remote_root}/{rel_target}"
        if not force:
            chk = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", host, f"test ! -e {remote_ds}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if chk.returncode != 0:
                raise FileExistsError(
                    f"Remote published snapshot already exists: {host}:{remote_ds}. "
                    "Use a new dated/versioned dataset_id or pass --force."
                )

        # Query remote track history before rsync so version/supersedes/canonical checks are enforced remotely too
        if not is_test_run:
            py_scan = "\n".join(
                [
                    "import json, pathlib",
                    f"gd = pathlib.Path({remote_root!r}) / {gene!r}",
                    "out = []",
                    "for p in (sorted(gd.glob('*/analysis_provenance.json')) if gd.is_dir() else []):",
                    "    if p.parent.is_symlink(): continue",
                    "    d = json.loads(p.read_text(encoding='utf-8')).get('dataset') or {}",
                    f"    if d.get('track') == {dataset_track!r} and d.get('id') != {dataset_id!r}:",
                    "        out.append({'path': str(p), 'id': d.get('id', p.parent.name), 'version': int(d.get('version') or 1), 'status': d.get('status', 'active')})",
                    "print(json.dumps(out))",
                ]
            )
            scan_p = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", host, f"python3 -c {shlex.quote(py_scan)}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if scan_p.returncode != 0:
                raise RuntimeError(f"Remote track history scan failed: {scan_p.stderr.strip()}")
            remote_priors = json.loads(scan_p.stdout) if scan_p.stdout.strip() else []
            rem_active = [r for r in remote_priors if str(r.get("status", "")).lower() in {"active", "canonical"}]
            rem_canon = [r["id"] for r in rem_active if str(r.get("status", "")).lower() == "canonical"]
            if rem_canon and not replace_canonical:
                raise RuntimeError(
                    f"Remote track '{dataset_track}' already has canonical snapshot(s) {rem_canon}. "
                    "Pass --replace-canonical to supersede."
                )
            if remote_priors:
                prov["dataset"]["version"] = max(int(r["version"]) for r in remote_priors) + 1
                if rem_active:
                    prov["dataset"]["supersedes"] = rem_active[-1]["id"]
                _atomic_write_shared(layout.root / PROVENANCE_FILENAME, json.dumps(prov, indent=2))
                shutil.copy2(layout.root / PROVENANCE_FILENAME, stage_dir / PROVENANCE_FILENAME)
                plan["version"] = prov["dataset"]["version"]
                plan["supersedes"] = prov["dataset"]["supersedes"]
                plan["will_supersede"] = [r["id"] for r in rem_active]
        else:
            rem_active = []

        mkdir_cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            host,
            f"mkdir -p {remote_ds} && chmod g+rws {remote_root} {remote_root}/{gene} {remote_ds} 2>/dev/null || true",
        ]
        proc = subprocess.run(mkdir_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed creating remote dir {host}:{remote_ds}: {proc.stderr.strip()}")

        rsync_cmd = [
            "rsync",
            "-az",
            "--chmod=Dg+rwxs,Fg+rw,o+r",
            "-e",
            "ssh -o BatchMode=yes",
            f"{stage_dir}/",
            f"{host}:{remote_ds}/",
        ]
        proc2 = subprocess.run(rsync_cmd, capture_output=True, text=True, check=False)
        if proc2.returncode != 0:
            raise RuntimeError(f"rsync publish failed: {proc2.stderr.strip()}")

        if not is_test_run:
            # Flip prior remote active snapshots to superseded + atomically update latest_<track_slug> symlink
            prior_paths = [r["path"] for r in rem_active]
            py_fin = "\n".join(
                [
                    "import json, os, pathlib, secrets",
                    f"for sp in {prior_paths!r}:",
                    "    p = pathlib.Path(sp)",
                    "    d = json.loads(p.read_text(encoding='utf-8'))",
                    f"    d.setdefault('dataset', {{}})['status'] = 'superseded'",
                    f"    d['dataset']['superseded_by'] = {dataset_id!r}",
                    "    t = p.parent / f'.prov.tmp.{os.getpid()}.{secrets.token_hex(3)}'",
                    "    t.write_text(json.dumps(d, indent=2), encoding='utf-8')",
                    "    os.chmod(t, 0o664)",
                    "    os.replace(t, p)",
                    f"ln = pathlib.Path({remote_root!r}) / {gene!r} / {latest_name!r}",
                    "tl = ln.parent / f'.latest.tmp.{os.getpid()}.{secrets.token_hex(3)}'",
                    f"os.symlink({dataset_id!r}, tl)",
                    "os.replace(tl, ln)",
                ]
            )
            fin_p = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", host, f"python3 -c {shlex.quote(py_fin)}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if fin_p.returncode != 0:
                raise RuntimeError(f"Remote post-publish finalize failed: {fin_p.stderr.strip()}")

        # Opportunistically rebuild remote assembled_datasets.tsv if dms_basic_analysis is synced on cluster
        py_cat = "\n".join(
            [
                "import pathlib, sys",
                "src = pathlib.Path.home() / 'antigravity' / 'dms_basic_analysis' / 'src'",
                "if src.is_dir():",
                "    sys.path.insert(0, str(src))",
                "    from dms_basic_analysis.publish import build_assembled_catalog",
                f"    build_assembled_catalog(pathlib.Path({remote_root!r}))",
            ]
        )
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", host, f"python3 -c {shlex.quote(py_cat)}"],
            capture_output=True,
            text=True,
            check=False,
        )

        plan["published"] = True
        plan["remote_path"] = remote_ds
        return plan
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def _render_assembled_catalog_html(rows: list[dict[str, Any]], root: Path, built_at: str) -> str:
    n_ds = len(rows)
    n_genes = len({r["gene"] for r in rows if r["gene"]})
    n_mavedb = sum(1 for r in rows if r["mavedb_score_set_urn"])
    n_multi = sum(1 for r in rows if int(r["n_tiles"] or 1) > 1)

    tr_html = []
    for r in rows:
        rep_link = f'<a href="{html.escape(r["report_html"])}">Report</a>' if r["report_html"] else "—"
        tsv_link = f'<a href="{html.escape(r["scores_tsv"])}">TSV</a>' if r["scores_tsv"] else "—"
        mave_cell = (
            f'<a href="{html.escape(r["mavedb_url"])}" target="_blank">{html.escape(r["mavedb_score_set_urn"])}</a>'
            if r["mavedb_url"] and r["mavedb_score_set_urn"]
            else html.escape(r["mavedb_status"] or "none")
        )
        tr_html.append(
            "<tr>"
            f"<td><strong>{html.escape(r['gene'])}</strong></td>"
            f"<td><code>{html.escape(r['dataset_id'])}</code></td>"
            f"<td>{html.escape(r['status'])}</td>"
            f"<td>{html.escape(r['assay_type'])} / {html.escape(r['condition'])}</td>"
            f"<td>{html.escape(str(r['n_tiles']))} ({html.escape(r['assayed_range'])})</td>"
            f"<td>{html.escape(str(r['n_missense']))} ({html.escape(str(r['aa_cov_pct']))}%)</td>"
            f"<td>{html.escape(str(r['clinvar_auroc']))}</td>"
            f"<td>{html.escape(str(r['am_spearman_rho']))}</td>"
            f"<td>{mave_cell}</td>"
            f"<td>{rep_link} · {tsv_link}</td>"
            "</tr>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Fowler Lab Assembled Datasets Catalog</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         max-width: 1320px; margin: 24px auto; padding: 0 20px; color: #1a202c; }}
  h1 {{ border-bottom: 2px solid #1D7AAB; padding-bottom: 8px; }}
  .kpis {{ display: flex; gap: 14px; margin: 14px 0 20px; flex-wrap: wrap; }}
  .kpi {{ background: #f7fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 16px; min-width: 140px; }}
  .kpi .k {{ font-size: 0.75rem; color: #64748b; text-transform: uppercase; }}
  .kpi .v {{ font-size: 1.4rem; font-weight: 700; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 0.88rem; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 7px 9px; text-align: left; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <h1>Fowler Lab Assembled Datasets (<code>ASSEMBLED_DATASETS</code>)</h1>
  <p>Root: <code>{html.escape(str(root))}</code> · Built: <code>{html.escape(built_at)}</code> · <a href="assembled_datasets.tsv">Download TSV</a></p>
  <div class="kpis">
    <div class="kpi"><div class="k">Datasets</div><div class="v">{n_ds}</div></div>
    <div class="kpi"><div class="k">Genes</div><div class="v">{n_genes}</div></div>
    <div class="kpi"><div class="k">Multi-Tile</div><div class="v">{n_multi}</div></div>
    <div class="kpi"><div class="k">MaveDB Draft/Pub</div><div class="v">{n_mavedb}</div></div>
  </div>
  <table>
    <thead><tr>
      <th>Gene</th><th>Dataset ID</th><th>Status</th><th>Assay / Condition</th>
      <th>Tiles (Range)</th><th>Missense (Cov)</th><th>ClinVar AUROC</th>
      <th>AM ρ</th><th>MaveDB</th><th>Links</th>
    </tr></thead>
    <tbody>{''.join(tr_html) or '<tr><td colspan="10">No assembled datasets yet.</td></tr>'}</tbody>
  </table>
</body>
</html>"""


def _check_upstream_freshness(
    tiles: list[dict[str, Any]],
    *,
    pipeline_outputs_root: Path | None = None,
) -> tuple[str, list[str]]:
    """Compare stored tile scores_sha256 against mounted upstream seqtoscore outputs if accessible."""
    if not tiles:
        return "unknown", []
    checked = 0
    stale_notes: list[str] = []
    for t in tiles:
        exp_dir_s = str(t.get("upstream_experiment_dir") or "").strip()
        cell = str(t.get("upstream_cell_name") or "").strip()
        want_sha = str(t.get("scores_sha256") or "").strip()
        if not exp_dir_s or not want_sha:
            continue
        cand = Path(exp_dir_s)
        if not cand.exists() and pipeline_outputs_root is not None:
            # Try resolving relative to pipeline_outputs_root (e.g. SORTSEQ/<exp_id>)
            parts = cand.parts
            for idx, part in enumerate(parts):
                if part.upper() in {"LABELSEQ", "SORTSEQ", "GROWTH", "LIBRARYBUILD"}:
                    cand = pipeline_outputs_root.joinpath(*parts[idx:])
                    break
        scores_p = (cand / "scores" / cell / "variant_scores.tsv") if cell else (cand / "variant_scores.tsv")
        if not scores_p.is_file() and not cell and (cand / "scores").is_dir():
            cands = sorted((cand / "scores").glob("*/variant_scores.tsv"))
            if len(cands) == 1:
                scores_p = cands[0]
        if not scores_p.is_file():
            continue
        checked += 1
        live_sha = _sha256_prefix(scores_p)
        if live_sha != want_sha:
            stale_notes.append(f"upstream changed ({t.get('tile_id') or cell})")
    if checked == 0:
        return "unknown", []
    if stale_notes:
        return "stale_upstream", stale_notes
    return "current", []


def build_assembled_catalog(
    assembled_root: Path,
    *,
    output_dir: Path | None = None,
    pipeline_outputs_root: Path | None = None,
) -> dict[str, Any]:
    """Scan `ASSEMBLED_DATASETS/` for analysis_provenance.json and emit assembled_datasets.{tsv,html}."""
    root = Path(assembled_root).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else root
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_pipe_root = (
        Path(pipeline_outputs_root).expanduser().resolve()
        if pipeline_outputs_root is not None
        else (root.parent if root.name == "ASSEMBLED_DATASETS" else None)
    )

    cand_files: set[Path] = set()
    for pat in (PROVENANCE_FILENAME, f"*/{PROVENANCE_FILENAME}", f"*/*/{PROVENANCE_FILENAME}"):
        for p in root.glob(pat):
            if p.parent.is_symlink():
                continue
            rel = p.relative_to(root).parts
            if any(part.startswith(".") for part in rel):
                continue
            cand_files.add(p)

    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for pfile in sorted(cand_files):
        try:
            prov = json.loads(pfile.read_text(encoding="utf-8"))
        except Exception as exc:
            skipped.append(f"{pfile}: {exc}")
            continue
        sw = prov.get("software") or {}
        if str(sw.get("name") or "") != "dms_basic_analysis":
            continue

        ds = prov.get("dataset") or {}
        asm = prov.get("assembly") or {}
        met = prov.get("metrics") or {}
        mave = prov.get("mavedb") or {}
        art = prov.get("artifacts") or {}
        tiles = asm.get("tiles") or []

        ds_dir = pfile.parent
        try:
            rel_ds = os.path.relpath(ds_dir, out_dir)
        except ValueError:
            rel_ds = str(ds_dir)

        gene_s = str(ds.get("gene") or "")
        ds_track = str(ds.get("track") or "")
        track_slug = str(ds.get("track_slug") or "")
        if not ds_track or not track_slug:
            ds_track, track_slug = compute_dataset_track(
                gene_s, str(ds.get("assay_type") or ""), str(ds.get("condition") or "")
            )
        status_s = str(ds.get("status") or "active")
        freshness, stale_warns = (
            _check_upstream_freshness(tiles, pipeline_outputs_root=eff_pipe_root)
            if status_s in {"active", "canonical"}
            else ("superseded" if status_s == "superseded" else "unknown", [])
        )
        all_warns = list(prov.get("warnings") or []) + stale_warns
        latest_link = ds_dir.parent / f"latest_{track_slug}"
        latest_rel = ""
        if latest_link.is_symlink():
            try:
                if os.readlink(latest_link) == ds_dir.name:
                    latest_rel = os.path.relpath(latest_link, out_dir)
            except OSError:
                pass

        lo, hi = asm.get("assayed_min_pos"), asm.get("assayed_max_pos")
        rng_str = f"{lo}-{hi}" if (lo is not None and hi is not None) else ""
        ver_str = str(sw.get("version") or "")
        if sw.get("git_commit"):
            ver_str = f"{ver_str} ({sw['git_commit']})"

        row = {
            "dataset_id": ds.get("id", ds_dir.name),
            "dataset_track": ds_track,
            "version": int(ds.get("version") or 1),
            "supersedes": ds.get("supersedes", ""),
            "status": status_s,
            "freshness": freshness,
            "owner": ds.get("owner", ""),
            "analysis_date": ds.get("analysis_date", ""),
            "gene": gene_s,
            "uniprot_id": ds.get("uniprot_id", ""),
            "ensembl_transcript_id": ds.get("ensembl_transcript_id", ""),
            "mane_select_status": ds.get("mane_select_status", ""),
            "assay_type": ds.get("assay_type", ""),
            "condition": ds.get("condition", ""),
            "construct_tag": ds.get("construct_tag", ""),
            "n_tiles": asm.get("n_tiles", len(tiles) or 1),
            "tile_ids": ";".join(str(t.get("tile_id", "")) for t in tiles if t.get("tile_id")),
            "assayed_range": rng_str,
            "n_variants_clean": met.get("n_variants_clean", ""),
            "n_missense": met.get("n_missense", ""),
            "aa_cov_pct": "" if met.get("aa_cov_pct") is None else met["aa_cov_pct"],
            "kept_rep_r_mean": "" if met.get("kept_rep_r_mean") is None else met["kept_rep_r_mean"],
            "clinvar_n_plp": "" if met.get("clinvar_n_plp") is None else met["clinvar_n_plp"],
            "clinvar_n_blb": "" if met.get("clinvar_n_blb") is None else met["clinvar_n_blb"],
            "clinvar_auroc": "" if met.get("clinvar_auroc") is None else met["clinvar_auroc"],
            "odds_path_ps3": "" if met.get("odds_path_ps3") is None else met["odds_path_ps3"],
            "odds_path_bs3": "" if met.get("odds_path_bs3") is None else met["odds_path_bs3"],
            "am_spearman_rho": "" if met.get("am_spearman_rho") is None else met["am_spearman_rho"],
            "revel_spearman_rho": "" if met.get("revel_spearman_rho") is None else met["revel_spearman_rho"],
            "optimal_k": "" if met.get("optimal_k") is None else met["optimal_k"],
            "mavedb_status": mave.get("status", "none"),
            "mavedb_score_set_urn": mave.get("score_set_urn", ""),
            "mavedb_experiment_urn": mave.get("experiment_urn", ""),
            "mavedb_url": mave.get("web_url", ""),
            "upstream_experiment_ids": ";".join(
                dict.fromkeys(str(t.get("upstream_experiment_id", "")) for t in tiles if t.get("upstream_experiment_id"))
            ),
            "upstream_cells": ";".join(
                dict.fromkeys(str(t.get("upstream_cell_name", "")) for t in tiles if t.get("upstream_cell_name"))
            ),
            "dms_analysis_version": ver_str,
            "updated_at": ds.get("updated_at", ""),
            "dataset_dir": rel_ds,
            "latest_symlink": latest_rel,
            "report_html": str(Path(rel_ds) / art["report_html"]) if art.get("report_html") else "",
            "scores_tsv": str(Path(rel_ds) / art["annotated_scores_tsv"]) if art.get("annotated_scores_tsv") else "",
            "changelog": ds.get("changelog", ""),
            "warnings": "; ".join(all_warns),
            "tags": ";".join(ds.get("tags") or []),
        }
        rows.append({k: _sanitize_tsv_field(v) for k, v in row.items()})

    rows.sort(
        key=lambda r: (r["analysis_date"], r["updated_at"], r["gene"], r["dataset_id"]),
        reverse=True,
    )

    built_at = _utc_now_iso()
    tsv_path = out_dir / "assembled_datasets.tsv"
    html_path = out_dir / "assembled_datasets.html"

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CATALOG_COLUMNS, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_shared(tsv_path, buf.getvalue())
    _atomic_write_shared(html_path, _render_assembled_catalog_html(rows, root, built_at))

    return {
        "assembled_root": str(root),
        "tsv_path": str(tsv_path),
        "html_path": str(html_path),
        "n_datasets": len(rows),
        "skipped": skipped,
    }
