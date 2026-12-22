# dms_basic_analysis

Standardized, agent-friendly downstream analysis and **Variant Effect Map Report** pipeline for Fowler Lab deep mutational scanning (DMS) datasets — the downstream Tier-3 sibling of [`bclconvert`](https://github.com/FowlerLab/bclconvert), [`subassembly_lite`](https://github.com/FowlerLab/subassembly_lite), and [`seqtoscore`](https://github.com/FowlerLab/seqtoscore).

## Pipeline Overview

For full methodological details (formulas, API endpoints, GRCh38 genomic-to-protein coordinate resolution, structural SASA/RSA math, and clinical OddsPath calibration), see **[Methods, External Annotations & Statistical Procedures](docs/methods_and_annotations.md)**.

- **Read-only single- or multi-tile cluster ingestion (`fetch`):** Pulls one or more `seqtoscore` tile/experiment score tables and provenance (`variant_scores.tsv`, `excluded_variants.tsv`, `provenance.json`, `qc/summary.json`, `config.yaml`) read-only from the UW GS cluster (`gs`) or local directories into an organized project directory (`data/raw/` or `data/raw/tiles/<tile_id>/`).
- **Automated replicate QC, multi-tile assembly & re-aggregation (`filter`):** Audits per-replicate read depth, quantified barcode support, and pairwise *r*/*ρ*; auto-flags outlier replicates; applies construct/gapped position offsets (`position_offset` + `position_offset_min_pos`, e.g. BDD-F8 `pos >= 986 → +681`) and optional `tile_range` clipping; stitches overlapping tiles with non-frameshift junction overlap QC (`overlap_policy`: `higher_barcodes`, `inv_var`, or `mean`, plus optional `tile_scale_mode`); and recomputes clean means, SD/SE, 95% Student's *t* CIs, and synonymous 2.5–97.5% classifications strictly on kept replicates.
- **Cached multi-source annotation (`annotate`):**
  - **Sequence & domains:** UniProtKB canonical isoform + InterPro/Pfam domain boundaries (plus custom config overrides and linear domain cartoon `00_domain_architecture`).
  - **All-variant GRCh38 SNV coordinate mapping:** Fetches the canonical/MANE Select Ensembl transcript CDS + exon coordinates and deterministically enumerates every 1-bp GRCh38 SNV (`chrom-pos-ref-alt` + `hgvs_c`) encoding each missense, synonymous, and nonsense variant in the library (strand-aware, flagging `snv_accessible` vs. 2–3 bp MNV-only substitutions).
  - **3D structure:** Pure-Python AlphaFold/PDB mmCIF parsing, vectorized Shrake–Rupley RSA/burial, secondary structure, pLDDT, canonical experimental PDB downloads, shaded 3D ribbons (`ribbon3d.py`), and score-projected `.cif`/`.pdb` outputs.
  - **Clinical & population variation (GRCh38):** Dual-source ClinVar merge (NCBI E-utilities GRCh38 SPDI + gnomAD v4 ClinVar) strictly restricted to canonical single-AA missense variants, reporting the full gene-wide ClinVar inventory across `≥1★` review status and `SpliceAI DS_max ≤ 0.20` (gnomAD v4 + Ensembl VEP `?SpliceAI=1`), paired with `P/LP` vs. `B/LB` ROC curves, bidirectional Brnich OddsPath (`BS3` & `PS3` across low & high cutoffs), AUROC, Mann–Whitney *p*, and gnomAD v4 allele frequencies & constraint (`pLI`, `LOEUF`, `mis_z`).
  - **Variant effect predictors:** Full 19×*L* **AlphaMissense** (AlphaFold DB) and SNV-accessible **REVEL** (MyVariant.info / dbNSFP hg38).
- **MaveDB export, private-draft upload & mapped-annotation retrieval (`mavedb`):** Exports MaveHGVS-compliant `scores.csv`, `counts.csv`, and column metadata JSONs (`dms-analysis mavedb export`), uploads **private drafts** to `api.mavedb.org` using `MAVEDB_API_KEY` (from environment or `~/.env`, never committed; `dms-analysis mavedb upload` — never publishes automatically), and downloads MaveDB `/variant-details` (VRS/Cat-VRS), `/clinical-controls`, and `/gnomad-variants` (`dms-analysis mavedb fetch-annotations`).
- **QC sync-back & versioned cluster publication (`sync-to-seqtoscore`, `publish`, `catalog`):**
  - `dms-analysis sync-to-seqtoscore` compares excluded replicates and `position_offset` / `position_offset_min_pos` choices against upstream `seqtoscore` configs (dry-run by default) and emits exact patches + 5-second Stage 2 re-score commands.
  - `dms-analysis publish` packages a lean reproducible snapshot (`analysis_provenance.json`, processed tables, figures, reports, MaveDB export) into `/net/fowler/vol1/shared/pipeline_outputs/ASSEMBLED_DATASETS/<GENE>/<dataset_id>/` (dry-run by default; requires `--confirm`). Snapshots are **immutable** and versioned along a logical `dataset_track` (`<GENE>__<assay>[_<condition>]`) with auto-incrementing `version`, `supersedes` lineage, `--note` changelogs, automatic superseding of prior `active` snapshots, a `canonical` freeze guard (`--replace-canonical`), atomic `latest_<track_slug>` symlinks, and upstream SHA-256 `freshness` detection (`current` | `stale_upstream` | `unknown`).
  - `dms-analysis catalog` (stdlib-safe at import for cluster cron) rebuilds `ASSEMBLED_DATASETS/assembled_datasets.{tsv,html}` for the **Assembled Datasets** tab of [`fowler-dashboard`](https://github.com/FowlerLab/fowler-dashboard).
- **Hierarchical position clustering (`cluster`):** Ward's minimum-variance hierarchical clustering across 20-AA substitution profiles, silhouette-optimal *k*, orthogonal categorical cluster colors, biochemical archetype interpretation, and individual per-cluster 3D ribbon maps.
- **Manuscript-style Variant Effect Map Report (`plot`, `report`):** 8 publication figures (PNG + SVG) using the official Fowler Lab 25-stop diverging palette (**Blue = reduced / LoF**, **White = WT**, **Rose/Wine = increased / GoF**), flowing scientific prose (`narrative.yaml`), numbered main tables (`Table 1`–`Table 7`), Supplementary `Table S1` of all scored ClinVar controls at the bottom, clickable PubMed/PDB/ClinVar/gnomAD citations, and a self-contained HTML report with a unified **interactive multi-layer 3Dmol.js structure viewer**.

## Quickstart

Zero external binaries required (no PyMOL, DSSP, FreeSASA, or R) — runs purely via `uv` + Python wheels:

```bash
uv sync --extra dev
MPLCONFIGDIR=/tmp/mpl_cache uv run pytest -v

# Initialize a dated project directory, pull from gs, and run end-to-end
uv run dms-analysis init ~/projects/ETV6/20261218_basal \
  --gene ETV6 \
  --cluster-dir /net/fowler/vol1/shared/pipeline_outputs/LABELSEQ/20261218_dfowler_ETV6_abundance_basal \
  --assay labelseq_abundance \
  --construct-tag "N-term 3xFlag-MCP"

uv run dms-analysis fetch ~/projects/ETV6/20261218_basal
MPLCONFIGDIR=/tmp/mpl_cache uv run dms-analysis run ~/projects/ETV6/20261218_basal

# Optional: export MaveDB bundle, upload/replace/delete a private draft, or fetch mapped variant details
uv run dms-analysis mavedb export ~/projects/ETV6/20261218_basal
export MAVEDB_API_KEY="<your-mavedb-api-key>"
uv run dms-analysis mavedb upload ~/projects/ETV6/20261218_basal
uv run dms-analysis mavedb upload ~/projects/ETV6/20261218_basal --score-set-urn tmp:...  # replace private draft in place
uv run dms-analysis mavedb fetch-annotations ~/projects/ETV6/20261218_basal
uv run dms-analysis mavedb delete --project-dir ~/projects/ETV6/20261218_basal --delete-experiment
# Optional: sync QC decisions back to seqtoscore, or publish an immutable snapshot to ASSEMBLED_DATASETS/
uv run dms-analysis sync-to-seqtoscore ~/projects/ETV6/20261218_basal
uv run dms-analysis publish ~/projects/ETV6/20261218_basal              # dry-run preview
uv run dms-analysis publish ~/projects/ETV6/20261218_basal --confirm \
  --note "Initial ETV6 basal abundance map (Rep 3 excluded)"
uv run dms-analysis catalog /net/fowler/vol1/shared/pipeline_outputs/ASSEMBLED_DATASETS
```

## Documentation

- **[Visual Lab Guide (2-page Quick Reference + Printable PDF)](https://fowler-web.gs.washington.edu/#guides/dms_basic_analysis)** — Live guide hosted in the Fowler Lab Dashboard ([Architecture Overview](https://fowler-web.gs.washington.edu/#guides/overview))
- **[Methods, External Annotations & Statistical Procedures](docs/methods_and_annotations.md)** — Detailed methods covering QC math, every external database/API, GRCh38 genomic coordinate handling, SpliceAI filtering, structural RSA, clustering, OddsPath calibration, and dated project versioning.
- **[Agentic Interview Workflow & Report Rubric](docs/agentic_interview_workflow.md)** — Scientist interview protocol, `narrative.yaml` manuscript-prose schema, and report compilation workflow.
- **[AGENTS.md](AGENTS.md)** — Operational guide, CLI reference, cluster safety rules, and critical invariants for AI coding/research agents.
