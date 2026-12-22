"""Configuration schema and project directory scaffolding for dms_basic_analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SourceConfig:
    """Where raw variant score files come from (single-tile shorthand)."""

    cluster_host: str = "gs"
    cluster_experiment_dir: str = ""
    cell_name: str = ""
    local_scores_file: str = ""


@dataclass
class TileSourceConfig:
    """Single tile / seqtoscore cell input for multi-tile dataset assembly."""

    tile_id: str = ""
    cluster_host: str = "gs"
    cluster_experiment_dir: str = ""
    cell_name: str = ""
    local_scores_file: str = ""
    position_offset: int | None = None  # Falls back to protein.position_offset when None
    position_offset_min_pos: int | None = None  # Falls back to protein.position_offset_min_pos when None
    exclude_replicates: list[int] = field(default_factory=list)
    tile_range: list[int] = field(default_factory=list)  # Optional post-offset [start, end] filter


@dataclass
class AssemblyConfig:
    """How multiple tiles are combined into a single assembled variant effect map."""

    overlap_policy: str = "higher_barcodes"  # "higher_barcodes" | "inverse_variance" | "first"
    tile_scale_mode: str = "none"  # "none" | "synonymous_median" | "wt_nonsense"


@dataclass
class PublishConfig:
    """Shared cluster publication metadata for ASSEMBLED_DATASETS/ and fowler-dashboard."""

    dataset_id: str = ""  # Defaults to project directory name
    track: str = ""  # Logical version track (defaults to <GENE>__<assay>[_<condition>])
    changelog: str = ""  # Optional release note recorded in analysis_provenance.json
    owner: str = ""  # Defaults to current OS username
    status: str = "active"  # active | canonical | superseded | test
    tags: list[str] = field(default_factory=list)
    cluster_host: str = "gs"
    cluster_assembled_root: str = "/net/fowler/vol1/shared/pipeline_outputs/ASSEMBLED_DATASETS"


@dataclass
class ProteinConfig:
    """Target protein metadata and reference IDs."""

    gene: str = ""
    uniprot_id: str = ""
    ensembl_gene_id: str = ""
    ensembl_transcript_id: str = ""
    protein_length: int | None = None
    position_offset: int = 0  # Add to construct residue position -> canonical UniProt position (e.g. +681 for BDD-F8 light chain)
    position_offset_min_pos: int = 1  # Apply position_offset only to construct positions >= this value
    pdb_id: str = ""
    pdb_chain: str = "A"
    preferred_structure: str = "alphafold"  # "alphafold" or "pdb"
    canonical_pdbs: list[dict[str, Any]] = field(default_factory=list)  # e.g. [{"pdb_id": "4MHG", "label": "ETS + DNA (4MHG)", "chain": "A"}]
    focus_structure_range: list[int] = field(default_factory=list)  # optional [start, end] for zoomed ribbon plots
    custom_domains: list[dict[str, Any]] = field(default_factory=list)
    functional_sites: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AssayConfig:
    """Experimental assay metadata captured during the agentic interview."""

    assay_type: str = "labelseq_abundance"
    condition: str = "No_treatment"
    construct_tag: str = ""  # e.g. "N-term 3xFlag-MCP" or "C-term MCP-3xFlag"
    cell_line: str = "HEK293T"
    description: str = ""
    score_direction: str = "higher_is_more_abundant"
    wt_expected: float = 1.0
    score_column_prefix: str = "score"  # "score" or "std_score"


@dataclass
class FilterConfig:
    """Filtering and replicate-QC rules."""

    auto_detect_outlier_reps: bool = True
    exclude_replicates: list[int] = field(default_factory=list)
    outlier_rep_r_threshold: float = 0.45
    outlier_rep_r_margin: float = 0.20
    min_reps: int = 2
    min_mean_barcodes: float | None = None
    reclassify_against_synonymous: bool = True
    synonymous_lower_pct: float = 2.5
    synonymous_upper_pct: float = 97.5
    rescued_from_excluded: bool = False


@dataclass
class AnnotationConfig:
    """External annotation parameters (ClinVar, gnomAD, VEP, structure)."""

    clinvar_min_stars: int = 1
    clinvar_max_spliceai: float = 0.20
    include_clinvar_2star_summary: bool = True
    fetch_gnomad: bool = True
    fetch_genomic_coords: bool = True
    fetch_alphamissense: bool = True
    fetch_revel: bool = True
    fetch_structure: bool = True
    fetch_domains: bool = True
    buried_rsa_threshold: float = 0.20
    ordered_plddt_threshold: float = 70.0


@dataclass
class ClusteringConfig:
    """Position-level substitution profile clustering parameters."""

    min_missense_per_position: int = 5
    k_min: int = 3
    k_max: int = 8
    fixed_k: int | None = None
    linkage_method: str = "ward"


@dataclass
class ReportConfig:
    """Variant Effect Map Report narrative and literature context."""

    title: str = ""
    author: str = ""
    narrative_file: str = ""  # Optional YAML/JSON with agent-curated prose & citations
    include_html: bool = True
    include_markdown: bool = True


@dataclass
class AnalysisConfig:
    """Top-level configuration for a DMS basic analysis project."""

    project_dir: str = "."
    source: SourceConfig = field(default_factory=SourceConfig)
    sources: list[TileSourceConfig] = field(default_factory=list)
    assembly: AssemblyConfig = field(default_factory=AssemblyConfig)
    publish: PublishConfig = field(default_factory=PublishConfig)
    protein: ProteinConfig = field(default_factory=ProteinConfig)
    assay: AssayConfig = field(default_factory=AssayConfig)
    filtering: FilterConfig = field(default_factory=FilterConfig)
    annotations: AnnotationConfig = field(default_factory=AnnotationConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    @property
    def is_multi_tile(self) -> bool:
        return len(self.sources) > 1

    def effective_tiles(self) -> list[TileSourceConfig]:
        """Return normalized list of TileSourceConfig inputs (backward-compatible with `source:`)."""
        if self.sources:
            out: list[TileSourceConfig] = []
            for idx, t in enumerate(self.sources, start=1):
                if not t.tile_id:
                    t = TileSourceConfig(
                        tile_id=f"tile_{idx}",
                        cluster_host=t.cluster_host,
                        cluster_experiment_dir=t.cluster_experiment_dir,
                        cell_name=t.cell_name,
                        local_scores_file=t.local_scores_file,
                        position_offset=t.position_offset,
                        position_offset_min_pos=t.position_offset_min_pos,
                        exclude_replicates=list(t.exclude_replicates),
                        tile_range=list(t.tile_range),
                    )
                out.append(t)
            return out
        return [
            TileSourceConfig(
                tile_id="primary",
                cluster_host=self.source.cluster_host,
                cluster_experiment_dir=self.source.cluster_experiment_dir,
                cell_name=self.source.cell_name,
                local_scores_file=self.source.local_scores_file,
            )
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, default_flow_style=False)

    @classmethod
    def load(cls, path: Path) -> AnalysisConfig:
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        def _build(dc_cls: type, section: dict[str, Any] | None) -> Any:
            if not section:
                return dc_cls()
            valid = {f.name for f in fields(dc_cls)}
            return dc_cls(**{k: v for k, v in section.items() if k in valid})

        raw_sources = raw.get("sources") or []
        sources_list = [_build(TileSourceConfig, s) for s in raw_sources if isinstance(s, dict)]

        return cls(
            project_dir=str(raw.get("project_dir", path.parent)),
            source=_build(SourceConfig, raw.get("source")),
            sources=sources_list,
            assembly=_build(AssemblyConfig, raw.get("assembly")),
            publish=_build(PublishConfig, raw.get("publish")),
            protein=_build(ProteinConfig, raw.get("protein")),
            assay=_build(AssayConfig, raw.get("assay")),
            filtering=_build(FilterConfig, raw.get("filtering")),
            annotations=_build(AnnotationConfig, raw.get("annotations")),
            clustering=_build(ClusteringConfig, raw.get("clustering")),
            report=_build(ReportConfig, raw.get("report")),
        )


@dataclass(frozen=True)
class ProjectLayout:
    """Canonical project directory layout under ~/projects/<GENE>/."""

    root: Path
    data_raw: Path
    data_reference: Path
    data_processed: Path
    figures: Path
    report: Path
    config_path: Path

    @classmethod
    def from_root(cls, root: Path | str) -> ProjectLayout:
        r = Path(root).expanduser().resolve()
        return cls(
            root=r,
            data_raw=r / "data" / "raw",
            data_reference=r / "data" / "reference",
            data_processed=r / "data" / "processed",
            figures=r / "figures",
            report=r / "report",
            config_path=r / "analysis_config.yaml",
        )

    def ensure_dirs(self) -> None:
        for d in (
            self.root,
            self.data_raw,
            self.data_reference,
            self.data_processed,
            self.figures,
            self.report,
        ):
            d.mkdir(parents=True, exist_ok=True)
