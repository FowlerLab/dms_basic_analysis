"""Click CLI for dms_basic_analysis (`dms-analysis`)."""

from __future__ import annotations

import json
from pathlib import Path

import click

from dms_basic_analysis import __version__
from dms_basic_analysis.config import AnalysisConfig, ProjectLayout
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


if __name__ == "__main__":
    main()
