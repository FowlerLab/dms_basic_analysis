# dms_basic_analysis

Standardized, agent-friendly downstream analysis and **Variant Effect Map Report** pipeline for Fowler Lab deep mutational scanning (DMS) datasets — the downstream sibling of [`bclconvert`](https://github.com/FowlerLab/bclconvert), [`subassembly_lite`](https://github.com/FowlerLab/subassembly_lite), and [`seqtoscore`](https://github.com/FowlerLab/seqtoscore).

## Features

- **Cluster-to-project ingestion (`fetch`):** Pulls `seqtoscore` outputs (`variant_scores.tsv`, `excluded_variants.tsv`, `provenance.json`, `qc/summary.json`, `config.yaml`) read-only from the UW GS cluster (`gs`) or local directories into an organized `~/projects/<GENE>/` layout.
- **Automated replicate QC & re-aggregation (`filter`):** Audits pairwise replicate correlations and barcode support, flags outlier replicates (e.g., failed replicates with collapsed correlation), recomputes clean variant mean/SD/SE/95% CI on kept replicates, and reclassifies against synonymous 2.5–97.5% bounds.
- **Comprehensive annotations (`annotate`):**
  - **Domains & sequence:** UniProt + InterPro/Pfam domain boundaries (plus custom overrides & linear domain cartoon `00_domain_architecture`).
  - **3D structure:** Pure-Python AlphaFold/PDB mmCIF parsing, vectorized Shrake-Rupley Relative Solvent Accessibility (RSA / burial), DSSP-lite secondary structure, pLDDT order/disorder, canonical experimental PDB downloading, shaded 3D ribbon rendering (`ribbon3d.py`), and score-projected `.cif` / `.pdb` output.
  - **Clinical & human variation:** Strictly missense ClinVar classifications filtered by `SpliceAI DS_max <= 0.20` (via gnomAD v4 + Ensembl VEP `?SpliceAI=1`) with consistent `≥2★` filtering across all plots (plus `≥1★` context, AUROC, Mann-Whitney *p*, Brnich OddsPath) and gnomAD v4 allele frequencies & gene constraint (`pLI`, `LOEUF`, `mis_z`).
  - **Variant effect predictors:** Full 19×*L* **AlphaMissense** (AlphaFold DB) and SNV-accessible **REVEL** (MyVariant.info / dbNSFP hg38).
- **Hierarchical position clustering (`cluster`):** Agglomerative hierarchical clustering (Ward linkage) of positions across their 20-AA substitution profiles, optimal-*k* silhouette selection, unique-color cluster annotation bar on top of the clustered heatmap, automated biochemical/structural interpretation, and *n*-many individual per-cluster 3D ribbon structures.
- **Publication figures & Variant Effect Map Report (`plot`, `report`):** 8 multi-panel figures (PNG + SVG; Fowler Lab color convention: **Blue = LoF / reduced**, **White = WT**, **Red = GoF / increased**), separate non-overlapping class histograms with ClinVar P/LP & B/LB dashed lines, per-replicate summary table & histograms, clickable PubMed/PDB/ClinVar/gnomAD citations, and a self-contained HTML report featuring a unified **interactive multi-layer 3D structure viewer** (Domains / Mean Score / ClinVar / Position Clusters / AlphaMissense + experimental PDB switcher).

## Quickstart

```bash
uv sync --extra dev
MPLCONFIGDIR=/tmp/mpl_cache uv run pytest -v

# Initialize, pull from gs, and run end-to-end
uv run dms-analysis init ~/projects/ETV6 \
  --gene ETV6 \
  --cluster-dir /net/fowler/vol1/shared/pipeline_outputs/LABELSEQ/20261218_dfowler_ETV6_abundance_basal \
  --assay labelseq_abundance \
  --construct-tag "N-term 3xFlag-MCP"

uv run dms-analysis fetch ~/projects/ETV6
MPLCONFIGDIR=/tmp/mpl_cache uv run dms-analysis run ~/projects/ETV6
```

For AI agent operation (interview protocol, `narrative.yaml` synthesis, and cluster safety rules), see [AGENTS.md](AGENTS.md) and [docs/agentic_interview_workflow.md](docs/agentic_interview_workflow.md).
