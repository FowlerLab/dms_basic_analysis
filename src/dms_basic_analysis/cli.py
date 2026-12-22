"""Click CLI for dms_basic_analysis (`dms-analysis`)."""

from __future__ import annotations

import json
from pathlib import Path

import click

from dms_basic_analysis import __version__
from dms_basic_analysis.config import AnalysisConfig, ProjectLayout
from dms_basic_analysis.mavedb import (
    DEFAULT_MAVEDB_API,
    compare_local_vs_mavedb_mappings,
    delete_mavedb_draft,
    export_mavedb_bundle,
    fetch_mavedb_annotations,
    upload_mavedb_draft,
)
from dms_basic_analysis.pipeline import (
    inspect_raw_scores,
    run_annotate_step,
    run_cluster_step,
    run_fetch_step,
    run_filter_step,
    run_full_pipeline,
    run_plot_step,
    run_report_step,
)
from dms_basic_analysis.publish import (
    build_analysis_provenance,
    build_assembled_catalog,
    publish_assembled_dataset,
    sync_qc_to_seqtoscore,
)


def _load_project(project_dir: str) -> tuple[AnalysisConfig, ProjectLayout]:
    layout = ProjectLayout.from_root(project_dir)
    if not layout.config_path.exists():
        raise click.ClickException(
            f"Missing {layout.config_path}. Run `dms-analysis init {project_dir}` first."
        )
    cfg = AnalysisConfig.load(layout.config_path)
    cfg.project_dir = str(layout.root)
    return cfg, layout


@click.group()
@click.version_option(__version__)
def main() -> None:
    """Standardized downstream DMS analysis & Variant Effect Map reporting pipeline."""


@main.command()
@click.argument("project_dir")
@click.option("--gene", required=True, help="Official HGNC gene symbol (e.g., SUFU, ETV6).")
@click.option("--uniprot", default="", help="Canonical UniProt accession (auto-resolved if omitted).")
@click.option("--cluster-dir", default="", help="Remote cluster seqtoscore experiment directory.")
@click.option("--cluster-host", default="gs", show_default=True, help="SSH host alias for cluster.")
@click.option("--local-source", default="", help="Local seqtoscore workspace or score TSV/CSV.")
@click.option("--cell", default="", help="Specific seqtoscore cell name (auto if only one).")
@click.option("--assay", default="labelseq_abundance", show_default=True)
@click.option("--construct-tag", default="", help="Construct tag note (e.g. 'N-term 3xFlag-MCP').")
@click.option("--exclude-rep", "exclude_reps", multiple=True, type=int, help="Replicate ID(s) to exclude.")
def init(
    project_dir: str,
    gene: str,
    uniprot: str,
    cluster_dir: str,
    cluster_host: str,
    local_source: str,
    cell: str,
    assay: str,
    construct_tag: str,
    exclude_reps: tuple[int, ...],
) -> None:
    """Scaffold a project directory and write analysis_config.yaml."""
    layout = ProjectLayout.from_root(project_dir)
    layout.ensure_dirs()
    cfg = AnalysisConfig(project_dir=str(layout.root))
    cfg.protein.gene = gene.upper()
    cfg.protein.uniprot_id = uniprot
    cfg.source.cluster_host = cluster_host
    cfg.source.cluster_experiment_dir = cluster_dir
    cfg.source.local_scores_file = local_source
    cfg.source.cell_name = cell
    cfg.assay.assay_type = assay
    cfg.assay.construct_tag = construct_tag
    if exclude_reps:
        cfg.filtering.exclude_replicates = sorted(set(exclude_reps))
    cfg.save(layout.config_path)
    click.echo(f"Initialized project at {layout.root}")
    click.echo(f"Config written to {layout.config_path}")


@main.command()
@click.argument("project_dir")
@click.option("--include-barcodes", is_flag=True, help="Also pull barcode_scores.tsv.gz.")
def fetch(project_dir: str, include_barcodes: bool) -> None:
    """Pull raw score files, provenance, and QC metadata into data/raw/."""
    cfg, layout = _load_project(project_dir)
    scores_path = run_fetch_step(cfg, layout, include_barcode_scores=include_barcodes)
    click.echo(f"Fetched scores to {scores_path}")
    info = inspect_raw_scores(layout, score_prefix=cfg.assay.score_column_prefix)
    click.echo(json.dumps(info, indent=2))


@main.command()
@click.argument("project_dir")
def inspect(project_dir: str) -> None:
    """Inspect pulled raw scores and replicate correlations (read-only interview aid)."""
    cfg, layout = _load_project(project_dir)
    info = inspect_raw_scores(layout, score_prefix=cfg.assay.score_column_prefix)
    click.echo(json.dumps(info, indent=2))


@main.command("filter")
@click.argument("project_dir")
def filter_cmd(project_dir: str) -> None:
    """Audit replicates, drop bad/excluded replicates, and re-aggregate clean scores."""
    cfg, layout = _load_project(project_dir)
    clean_df, audit = run_filter_step(cfg, layout)
    click.echo(
        f"Filtered {audit.n_input_variants:,} -> {len(clean_df):,} variants | "
        f"kept reps={audit.kept_replicates}, excluded={audit.excluded_replicates} | "
        f"kept mean r={audit.kept_pairwise_pearson_mean}"
    )


@main.command()
@click.argument("project_dir")
@click.option("--clinvar-json", default="", help="Optional pre-fetched ClinVar summary JSON.")
def annotate(project_dir: str, clinvar_json: str) -> None:
    """Annotate variants with UniProt/InterPro domains, AlphaFold RSA/SS, ClinVar, gnomAD, AM & REVEL."""
    cfg, layout = _load_project(project_dir)
    cv_p = Path(clinvar_json) if clinvar_json else None
    ann_df, pos_df, summary = run_annotate_step(cfg, layout, clinvar_skill_json=cv_p)
    click.echo(
        f"Annotated {len(ann_df):,} variants across {len(pos_df)} positions "
        f"(UniProt {summary['uniprot']['uniprot_id']})."
    )


@main.command()
@click.argument("project_dir")
def cluster(project_dir: str) -> None:
    """Cluster protein positions by substitution profiles and interpret archetypes."""
    cfg, layout = _load_project(project_dir)
    cl_sum = run_cluster_step(cfg, layout)
    click.echo(
        f"Clustered positions into k={cl_sum['optimal_k']} archetypes "
        f"(silhouette={cl_sum['silhouette_by_k'].get(str(cl_sum['optimal_k']), cl_sum['silhouette_by_k'].get(cl_sum['optimal_k']))})."
    )


@main.command()
@click.argument("project_dir")
def plot(project_dir: str) -> None:
    """Generate all publication-grade figures (PNG + SVG) in figures/."""
    cfg, layout = _load_project(project_dir)
    figs = run_plot_step(cfg, layout)
    click.echo(f"Generated {len(figs)} figures in {layout.figures}")


@main.command()
@click.argument("project_dir")
@click.option("--narrative", default="", help="Optional YAML/JSON narrative & literature file.")
def report(project_dir: str, narrative: str) -> None:
    """Build the Variant Effect Map Report (Markdown + self-contained HTML)."""
    cfg, layout = _load_project(project_dir)
    if narrative:
        cfg.report.narrative_file = narrative
        cfg.save(layout.config_path)
    md_path, html_path = run_report_step(cfg, layout)
    click.echo(f"Report written:\n  Markdown: {md_path}\n  HTML:     {html_path}")


@main.command()
@click.argument("project_dir")
@click.option("--refetch", is_flag=True, help="Force re-pulling raw files from cluster.")
@click.option("--clinvar-json", default="", help="Optional pre-fetched ClinVar summary JSON.")
@click.option("--narrative", default="", help="Optional YAML/JSON narrative & literature file.")
def run(project_dir: str, refetch: bool, clinvar_json: str, narrative: str) -> None:
    """Run the full end-to-end analysis pipeline."""
    cfg, layout = _load_project(project_dir)
    if narrative:
        cfg.report.narrative_file = narrative
        cfg.save(layout.config_path)
    cv_p = Path(clinvar_json) if clinvar_json else None
    out = run_full_pipeline(
        cfg,
        layout,
        skip_fetch_if_present=not refetch,
        clinvar_skill_json=cv_p,
    )
    click.echo(f"Completed full DMS basic analysis for {cfg.protein.gene}!")
    click.echo(f"  Markdown report: {out['report_md']}")
    click.echo(f"  HTML report:     {out['report_html']}")


@main.group()
def mavedb() -> None:
    """Export MaveDB CSV bundles, deposit private drafts, and fetch MaveDB variant details."""


@mavedb.command("export")
@click.argument("project_dir")
@click.option("--out-dir", default="", help="Output directory (defaults to <project_dir>/mavedb).")
@click.option("--no-counts", is_flag=True, help="Omit raw channel counts.csv from export.")
@click.option("--orcid", "orcids", multiple=True, help="Contributor ORCID iD (repeatable).")
@click.option("--license-id", type=int, default=None, help="Optional MaveDB numeric licenseId.")
def mavedb_export(
    project_dir: str,
    out_dir: str,
    no_counts: bool,
    orcids: tuple[str, ...],
    license_id: int | None,
) -> None:
    """Export MaveDB-compliant scores.csv, counts.csv, metadata JSONs, and draft API payloads."""
    cfg, layout = _load_project(project_dir)
    res = export_mavedb_bundle(
        cfg,
        layout,
        out_dir=Path(out_dir) if out_dir else None,
        include_counts=not no_counts,
        orcid_ids=list(orcids) if orcids else None,
        license_id=license_id,
    )
    click.echo(json.dumps(res, indent=2))


@mavedb.command("upload")
@click.argument("project_dir")
@click.option("--api-key", default="", help="MaveDB API key (defaults to MAVEDB_API_KEY env var).")
@click.option("--experiment-urn", default="", help="Attach to an existing MaveDB experiment URN.")
@click.option(
    "--score-set-urn",
    default="",
    help="Replace an existing PRIVATE draft score set (tmp:...) in place via PUT + re-upload.",
)
@click.option("--license-id", type=int, default=None, help="MaveDB licenseId (auto-resolves CC0/CC-BY if omitted).")
@click.option("--orcid", "orcids", multiple=True, help="Contributor ORCID iD (repeatable).")
@click.option("--no-counts", is_flag=True, help="Upload scores.csv only (skip counts.csv).")
@click.option("--poll-seconds", type=int, default=30, show_default=True, help="Seconds to poll processing/mapping state (0 = no poll).")
@click.option("--base-url", default=DEFAULT_MAVEDB_API, show_default=True, help="MaveDB API base URL.")
def mavedb_upload(
    project_dir: str,
    api_key: str,
    experiment_urn: str,
    score_set_urn: str,
    license_id: int | None,
    orcids: tuple[str, ...],
    no_counts: bool,
    poll_seconds: int,
    base_url: str,
) -> None:
    """Deposit or replace a PRIVATE DRAFT Score Set on MaveDB (never publishes automatically)."""
    cfg, layout = _load_project(project_dir)
    try:
        receipt = upload_mavedb_draft(
            cfg,
            layout,
            api_key=api_key or None,
            base_url=base_url,
            experiment_urn=experiment_urn,
            score_set_urn=score_set_urn,
            license_id=license_id,
            orcid_ids=list(orcids) if orcids else None,
            include_counts=not no_counts,
            poll_seconds=poll_seconds,
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(receipt, indent=2))


@mavedb.command("delete")
@click.argument("urn", required=False, default="")
@click.option(
    "--project-dir",
    default="",
    help="Optional project dir to read score_set_urn from <project_dir>/mavedb/upload_receipt.json.",
)
@click.option(
    "--resource",
    type=click.Choice(["score-set", "experiment"], case_sensitive=False),
    default="score-set",
    show_default=True,
    help="MaveDB resource type to delete (strictly private drafts only).",
)
@click.option(
    "--delete-experiment",
    is_flag=True,
    help="When deleting a draft score set, also delete its parent draft experiment.",
)
@click.option("--api-key", default="", help="MaveDB API key (defaults to MAVEDB_API_KEY env var).")
@click.option("--base-url", default=DEFAULT_MAVEDB_API, show_default=True, help="MaveDB API base URL.")
def mavedb_delete(
    urn: str,
    project_dir: str,
    resource: str,
    delete_experiment: bool,
    api_key: str,
    base_url: str,
) -> None:
    """Delete a PRIVATE DRAFT score set or experiment on MaveDB (refuses published records)."""
    target_urn = urn.strip()
    receipt_p: Path | None = None
    if project_dir:
        _cfg, layout = _load_project(project_dir)
        receipt_p = layout.root / "mavedb" / "upload_receipt.json"
        if not target_urn and receipt_p.exists():
            rec = json.loads(receipt_p.read_text(encoding="utf-8"))
            key = "experiment_urn" if resource.lower() == "experiment" else "score_set_urn"
            target_urn = str(rec.get(key) or "")
    if not target_urn:
        raise click.ClickException("Specify a private draft URN (tmp:...) or pass `--project-dir`.")
    try:
        res = delete_mavedb_draft(
            target_urn,
            resource=resource,
            delete_experiment=delete_experiment,
            api_key=api_key or None,
            base_url=base_url,
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    if receipt_p and receipt_p.exists():
        receipt_p.unlink()
    click.echo(json.dumps(res, indent=2))


@mavedb.command("fetch-annotations")
@click.argument("project_dir")
@click.option("--urn", default="", help="Score set URN (defaults to upload_receipt.json in <project_dir>/mavedb/).")
@click.option("--api-key", default="", help="MaveDB API key (optional for public score sets; defaults to MAVEDB_API_KEY).")
@click.option("--no-compare", is_flag=True, help="Skip automatic comparison against local MANE/ClinVar/gnomAD mappings.")
@click.option("--base-url", default=DEFAULT_MAVEDB_API, show_default=True, help="MaveDB API base URL.")
def mavedb_fetch_annotations(
    project_dir: str,
    urn: str,
    api_key: str,
    no_compare: bool,
    base_url: str,
) -> None:
    """Download MaveDB /variant-details (VRS + annotations) and cross-check against local mappings."""
    _cfg, layout = _load_project(project_dir)
    mave_dir = layout.root / "mavedb"
    ss_urn = urn.strip()
    if not ss_urn:
        receipt_p = mave_dir / "upload_receipt.json"
        if receipt_p.exists():
            ss_urn = str(json.loads(receipt_p.read_text(encoding="utf-8")).get("score_set_urn") or "")
    if not ss_urn:
        raise click.ClickException("Specify `--urn tmp:...` / `--urn urn:mavedb:...` or run `dms-analysis mavedb upload` first.")
    res = fetch_mavedb_annotations(
        ss_urn,
        mave_dir / "annotations",
        api_key=api_key or None,
        base_url=base_url,
    )
    if not no_compare and (layout.data_processed / "variant_scores_annotated.tsv").exists():
        res["mapping_comparison"] = compare_local_vs_mavedb_mappings(layout, mave_dir / "annotations")
    click.echo(json.dumps(res, indent=2))


@mavedb.command("compare")
@click.argument("project_dir")
@click.option(
    "--annotations-dir",
    default="",
    help="Directory containing MaveDB variant_details.ndjson (defaults to <project_dir>/mavedb/annotations/).",
)
def mavedb_compare(project_dir: str, annotations_dir: str) -> None:
    """Pressure-test local MANE GRCh38 SNV, ClinVar, and gnomAD mappings against MaveDB annotations."""
    _cfg, layout = _load_project(project_dir)
    ann_dir = Path(annotations_dir) if annotations_dir else (layout.root / "mavedb" / "annotations")
    try:
        res = compare_local_vs_mavedb_mappings(layout, ann_dir)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(res, indent=2))


@main.command("sync-to-seqtoscore")
@click.argument("project_dir")
@click.option("--apply", is_flag=True, help="Patch local seqtoscore config.yaml files (default is dry-run preview).")
@click.option(
    "--seqtoscore-bin",
    default="$HOME/antigravity/seqtoscore/.venv/bin/seqtoscore",
    show_default=True,
    help="Cluster seqtoscore binary path for generated re-score commands.",
)
def sync_to_seqtoscore_cmd(project_dir: str, apply: bool, seqtoscore_bin: str) -> None:
    """Preview or apply QC learnings (excluded reps, coordinate offsets) back to upstream seqtoscore configs."""
    cfg, layout = _load_project(project_dir)
    res = sync_qc_to_seqtoscore(cfg, layout, apply=apply, seqtoscore_bin=seqtoscore_bin)
    click.echo(json.dumps(res, indent=2))


@main.command("publish")
@click.argument("project_dir")
@click.option(
    "--dest",
    default="",
    help="Destination ASSEMBLED_DATASETS root (local path or host:/path; defaults to publish.cluster_assembled_root).",
)
@click.option("--cluster-host", default="", help="Optional SSH host override (e.g., gs).")
@click.option("--status", default="", help="Override dataset status (active|canonical|superseded|test).")
@click.option("--note", default="", help="Short changelog note recorded in analysis_provenance.json.")
@click.option("--replace-canonical", is_flag=True, help="Allow superseding an existing frozen canonical release on this track.")
@click.option("--force", is_flag=True, help="Allow overwriting an existing snapshot directory with the same dataset_id.")
@click.option("--confirm", is_flag=True, help="Actually copy/rsync bundle, update latest symlink, and refresh catalog (default is dry-run).")
def publish_cmd(
    project_dir: str,
    dest: str,
    cluster_host: str,
    status: str,
    note: str,
    replace_canonical: bool,
    force: bool,
    confirm: bool,
) -> None:
    """Publish an immutable curated bundle to ASSEMBLED_DATASETS/ with auto-supersede and latest symlink."""
    cfg, layout = _load_project(project_dir)
    if status:
        cfg.publish.status = status
        cfg.save(layout.config_path)
    try:
        res = publish_assembled_dataset(
            cfg,
            layout,
            dest_root=dest or None,
            cluster_host=cluster_host or None,
            note=note,
            replace_canonical=replace_canonical,
            force=force,
            dry_run=not confirm,
        )
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(res, indent=2))


@main.command("catalog")
@click.argument("assembled_root")
@click.option("-o", "--output-dir", default="", help="Optional output dir for assembled_datasets.{tsv,html}.")
@click.option(
    "--pipeline-outputs-root",
    default="",
    help="Optional pipeline_outputs root for checking upstream seqtoscore SHA-256 freshness.",
)
def catalog_cmd(assembled_root: str, output_dir: str, pipeline_outputs_root: str) -> None:
    """Rebuild assembled_datasets.tsv and assembled_datasets.html under ASSEMBLED_DATASETS/."""
    res = build_assembled_catalog(
        Path(assembled_root),
        output_dir=Path(output_dir) if output_dir else None,
        pipeline_outputs_root=Path(pipeline_outputs_root) if pipeline_outputs_root else None,
    )
    click.echo(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
