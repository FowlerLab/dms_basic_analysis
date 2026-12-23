# AGENTS.md — Guide for AI Coding & Research Agents

This file provides practical instructions for AI agents (Antigravity, Claude Code, Codex, Cursor, etc.) running or extending **`dms_basic_analysis`** on behalf of Fowler Lab users.

## 1. What This Repo Does

`dms_basic_analysis` is the downstream Tier-3 sibling of [`bclconvert`](https://github.com/FowlerLab/bclconvert), [`subassembly_lite`](https://github.com/FowlerLab/subassembly_lite), [`seqtoscore`](https://github.com/FowlerLab/seqtoscore), and [`fowler-dashboard`](https://github.com/FowlerLab/fowler-dashboard). It takes single- or multi-tile scored deep mutational scanning (DMS) outputs from `seqtoscore` (or any generic variant score table) and produces an organized project directory (`~/projects/<GENE>/<YYYYMMDD_label>/`), stitched multi-tile datasets, publication-style DMS figures, score-projected 3D structures, position-clustering & variant-effect-predictor analyses, MaveDB private drafts, concise **Variant Effect Map Reports** (Markdown + self-contained interactive HTML), and versioned cluster snapshots in `/net/fowler/vol1/shared/pipeline_outputs/ASSEMBLED_DATASETS/`.

- **Scope:** Downstream variant-level QC/filtering (e.g., excluding bad replicates), biological & structural annotation (UniProt/InterPro domains, AlphaFold RSA/burial/secondary structure/pLDDT), position substitution-profile clustering, clinical & population variant analysis (ClinVar ≥1★ + SpliceAI ≤ 0.20 + gnomAD v4), variant effect predictor comparison (AlphaMissense + REVEL), publication figures, and Variant Effect Map reporting.
- **Zero external binary dependencies:** Do **not** introduce shell calls to PyMOL, DSSP, FreeSASA, Rscript, Conda, or Docker. Everything runs cleanly inside `uv` via pure Python + PyPI wheels (`click`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `pyyaml`, `requests`).

## 2. Repository Map

```text
dms_basic_analysis/
├── pyproject.toml                        # uv package metadata, deps, CLI entrypoint (`dms-analysis`)
├── AGENTS.md                             # This file — agentic interview protocol, commands & invariants
├── CLAUDE.md                             # Pointer to AGENTS.md
├── README.md                             # User-facing quickstart & feature summary
├── src/dms_basic_analysis/
│   ├── cli.py                            # Click CLI: init, fetch, inspect, filter, annotate, cluster, plot, report, run, mavedb, sync-to-seqtoscore, publish, catalog
│   ├── config.py                         # AnalysisConfig, TileSourceConfig, AssemblyConfig, PublishConfig + ProjectLayout (`~/projects/<GENE>/<YYYYMMDD_label>`)
│   ├── fetch.py                          # Read-only single/multi-tile pull from UW GS cluster (`ssh -o BatchMode=yes` / `rsync`) or local dir
│   ├── qc_filter.py                      # Replicate correlations, auto outlier-rep detection, gapped position offsets, multi-tile assembly & overlap QC
│   ├── annotate.py                       # UniProt/InterPro domains, MANE GRCh38 SNV map, AlphaFold DB + AlphaMissense, REVEL, gnomAD v4, ClinVar + SpliceAI
│   ├── mavedb.py                         # MaveDB MaveHGVS export, private-draft API upload (X-API-key), and /variant-details fetch
│   ├── publish.py                        # Pure-Python stdlib-safe ASSEMBLED_DATASETS/ publisher, track versioning, latest_<track> symlinks, upstream freshness & catalog + sync-to-seqtoscore
│   ├── structure.py                      # Pure-Python mmCIF parser, vectorized Shrake-Rupley RSA, DSSP-lite 2° structure, B-factor .cif/.pdb writer
│   ├── clustering.py                     # Position 20-AA profile matrix, Ward hierarchical clustering, silhouette k, biochemical archetype interpretation
│   ├── palette.py                        # Official Fowler Lab clinical & 25-stop diverging score color palette
│   ├── ribbon3d.py                       # Pure-Python shaded 3D ribbon renderer for Matplotlib structure panels
│   ├── plotting.py                       # Lazy Matplotlib publication figures (PNG + SVG, 8 panels)
│   ├── report.py                         # Variant Effect Map Report builder (Markdown + self-contained HTML w/ 3Dmol.js viewer)
│   └── pipeline.py                       # End-to-end orchestration
├── tests/
│   └── test_dms_basic_analysis.py        # Fast deterministic offline unit + end-to-end tests
└── docs/
    ├── methods_and_annotations.md        # Publication-grade methods: QC math, APIs, GRCh38 coordinate handling, RSA, clustering & OddsPath
    └── agentic_interview_workflow.md     # Detailed interview questions, manuscript-prose narrative.yaml schema & report rubric
```

## 3. Standard Project Directory Layout (`~/projects/<GENE>/<YYYYMMDD_label>/`)

For new sequencing runs or updated score tables on the same gene, create a new `YYYYMMDD_<label>` subdirectory under `~/projects/<GENE>/` (optionally maintaining a `latest` symlink) so every analysis snapshot remains immutable and reproducible:

```text
~/projects/<GENE>/<YYYYMMDD_label>/
├── analysis_config.yaml                  # Reproducible config captured from agent interview
├── data/
│   ├── raw/                              # Read-only pulled seqtoscore files (variant_scores.tsv, excluded_variants.tsv, provenance.json, qc_summary.json)
│   ├── reference/                        # Cached UniProt/InterPro, AlphaFold .cif, AlphaMissense CSV, REVEL TSV, gnomAD JSON, ClinVar TSV, SpliceAI TSV, PDBs
│   └── processed/                        # variant_scores_clean.tsv, filter_audit.json, variant_scores_annotated.tsv, position_summary.tsv,
│                                         # position_clusters.tsv, position_clusters_summary.json, annotation_summary.json,
│                                         # <GENE>_structure_scores.cif, <GENE>_structure_scores.pdb
├── figures/                              # 00_domain_architecture through 07_position_clustering (.png + .svg)
└── report/
    ├── narrative.yaml                    # Agent-curated manuscript-style prose & verified literature cites
    ├── <GENE>_variant_effect_map_report.md
    └── <GENE>_variant_effect_map_report.html
```

## 4. Essential Commands

Always run through `uv` (set `MPLCONFIGDIR=/tmp/mpl_cache` in sandboxed environments):

```bash
uv sync --extra dev
MPLCONFIGDIR=/tmp/mpl_cache uv run pytest -v

# 1. Initialize project directory & draft config (pointing at a unified Tier-1B seqtoscore workspace)
uv run dms-analysis init ~/projects/ETV6 \
  --gene ETV6 \
  --cluster-dir /net/fowler/vol1/shared/pipeline_outputs/LABELSEQ/ETV6_abundance \
  --assay labelseq_abundance \
  --construct-tag "N-term 3xFlag-MCP"

# 2. Pull raw score files & provenance from gs (requires active `ssh -MNf gs` ControlMaster)
uv run dms-analysis fetch ~/projects/ETV6

# 3. Inspect raw replicate correlations & auto-flagged outlier replicates (read-only)
uv run dms-analysis inspect ~/projects/ETV6

# 4. Run full analysis pipeline (filter -> annotate -> cluster -> plot -> report)
MPLCONFIGDIR=/tmp/mpl_cache uv run dms-analysis run ~/projects/ETV6

# 5. Re-compile report after updating agent-curated narrative.yaml (zero refetch/recompute)
uv run dms-analysis report ~/projects/ETV6/20261218_basal --narrative ~/projects/ETV6/20261218_basal/report/narrative.yaml

# 6. Sync QC decisions (excluded reps / offsets) back to seqtoscore (dry-run by default)
uv run dms-analysis sync-to-seqtoscore ~/projects/ETV6/20261218_basal

# 7. Publish immutable versioned snapshot to gs:/net/fowler/vol1/shared/pipeline_outputs/ASSEMBLED_DATASETS/
uv run dms-analysis publish ~/projects/ETV6/20261218_basal               # dry-run preview
uv run dms-analysis publish ~/projects/ETV6/20261218_basal --confirm --note "Initial ETV6 basal map"
uv run dms-analysis catalog /net/fowler/vol1/shared/pipeline_outputs/ASSEMBLED_DATASETS
```

## 5. Strict Cluster & Data Safety Rules

- **Read-only on `raw_data/`, `reference_data/`, and upstream `seqtoscore` runs:** `fetch` and `inspect` are strictly read-only on `gs`. `sync-to-seqtoscore` defaults to dry-run and only emits config patches / Stage 2 commands for remote cluster workspaces.
- **Guarded publication to `ASSEMBLED_DATASETS/` only:** `dms-analysis publish` is the sole command that writes to the cluster, targeting ONLY `/net/fowler/vol1/shared/pipeline_outputs/ASSEMBLED_DATASETS/<GENE>/<dataset_id>/` and its `assembled_datasets.{tsv,html}` catalog. It defaults to dry-run (`--confirm` required), enforces immutable snapshots (never overwriting existing snapshots without `--force`), auto-supersedes prior `active` snapshots on the same `dataset_track`, refuses to replace a `canonical` snapshot without `--replace-canonical`, and atomically updates relative `latest_<track_slug>` symlinks.
- **Never ask the user for passwords or Duo codes:** Always rely on an existing `ssh -MNf gs` ControlMaster session. If `ssh -o BatchMode=yes gs` fails, politely ask the user to run `ssh -MNf gs` in their terminal.
- **Never fabricate literature citations or database metrics:** All PMIDs/DOIs placed in `narrative.yaml` MUST be verified via PubMed / literature search tools during the session, and all numbers in prose MUST match `filter_audit.json`, `annotation_summary.json`, and `position_clusters_summary.json`.

## 6. Agentic Interview & Variant Effect Map Workflow

When a user asks you to analyze a new DMS dataset, **do not dump a long questionnaire upfront**. Inspect the data first, then run a short, high-signal interview covering only genuine decisions and biological context (see [docs/agentic_interview_workflow.md](docs/agentic_interview_workflow.md)):

1. **Pull & inspect first (zero redundant questions):**
   - Locate the `seqtoscore` experiment directory (from the user's prompt, `/net/fowler/vol1/shared/pipeline_outputs/experiments.tsv`, or `#ngs_sequencing`).
   - Run `dms-analysis init` and `dms-analysis fetch` (or `inspect` if already pulled).
   - Read `provenance.json`, `qc_summary.json`, and `inspect` JSON output to see variant classes, replicate pairwise *r* / *ρ*, median barcodes per replicate, and any `auto_flagged_outlier_replicates`.
2. **Conduct a concise targeted interview (3–5 short questions max):**
   - **Assay, construct & canonical naming:** Confirm what the assay measures, N- vs C-terminal tag (e.g., C-term tags exclude nonsense variants), cell line, standardized `condition` label (**`Untreated`** for unperturbed baseline, **`DMSO`** for vehicle, `HSP90i`, `SerumStarve`, etc. — so tracks like `EGFR__labelseq_abundance_Untreated` stay uniform across tiles and runs), and any known control variants or biological questions the user cares about most. Note that per-tile `seqtoscore` cells (`scores/<Library>__<assay>__<Condition>/`) stitch seamlessly whether drawn from individual-tile or pooled-tube Tier-1B workspaces.
   - **Filtering choices:** Present any auto-flagged outlier replicates (e.g., ETV6 Rep 3 with *r* ≈ 0.25 vs Rep 1–2 *r* = 0.75), barcode support, or under-sequencing caveats, and confirm which replicates/filters to apply (`exclude_replicates`, `min_reps`, `min_mean_barcodes`, primary `score` vs standardized `std_score`).
   - **Protein, domains & structure:** Confirm canonical UniProt isoform, whether to use AlphaFold or a specific experimental PDB structure, and any custom functional domains/motifs/binding interfaces (e.g., DNA-binding surface, ligand pocket, partner-binding cleft) to annotate.
   - **Human/clinical context & report focus:** Confirm ClinVar star threshold (default `>= 1★`, SpliceAI `DS_max <= 0.20`, with gene-wide ClinVar inventory and `>= 2★` subset for context), primary disease/inheritance mode, and any specific sections or emphasis requested for the Variant Effect Map Report.
3. **Run the quantitative pipeline (`filter` → `annotate` → `cluster` → `plot`):**
   - Execute `dms-analysis run <project_dir>`.
   - Visually inspect generated figures (`01_qc_replicates.png` through `07_position_clustering.png`) to catch axis clipping, sparse ClinVar/domain edge cases, or unexpected biological patterns before writing the narrative.
4. **Synthesize the biological narrative (`report/narrative.yaml`):**
   - Query PubMed / UniProt for verified primary literature on the target protein's structure, function, disease mechanism, and prior functional studies.
   - Populate `narrative.yaml` with concise, grounded prose for:
     - `executive_summary`
     - `protein_background` & `assay_interpretation` (what is known + what this specific assay can and cannot tell us)
     - `data_quality_notes` (honest assessment of coverage, replicate agreement, filtering impact, resequencing potential)
     - `structure_function_notes` & `clustering_notes` (connecting burial/domains/3D hotspots and position clusters to real structural biology)
     - `clinical_variants_notes` (gene-wide ClinVar inventory, ClinVar ≥1★ SpliceAI-filtered separation, discordant pathogenic variants, VUS burden, gnomAD constraint & AF trends)
     - `vep_notes` (AlphaMissense & REVEL correlation + mechanistic interpretation of high-VEP / WT-abundance discordant sites!)
     - `caveats_and_next_steps` & verified `references` (with PMID/DOI links)
5. **Compile final report & surface 3D view:**
   - Re-run `dms-analysis report <project_dir> --narrative <project_dir>/report/narrative.yaml`.
   - Deliver clickable links to the Markdown report, self-contained HTML report, figures, and score-projected `.cif`/`.pdb` files (and load the score-projected `.cif` into an interactive 3D structure viewer if available).

## 7. Critical Invariants

- **Re-aggregation math (`qc_filter.py`):** Dropping an outlier replicate recomputes `score_clean`, `score_clean_sd`, `score_clean_se`, 95% Student's *t* CI, `score_clean_n_reps`, `mean_quant_barcodes_clean`, and synonymous 2.5–97.5% classification strictly from the kept replicates.
- **Canonical sequence verification & early MANE Select WT audit (`annotate.py`, `report.py`):** At the start of `annotate_dataset()`, `check_construct_vs_mane_select()` MUST compare every assayed library `(position, wt_aa)` against the Ensembl **MANE Select** protein translation (`ENST…` / `NM_…`), flag any plasmid background mutations (e.g., ETV6 `D311E`) or systemic offsets loudly in stderr, `annotation_summary.json["mane_select_check"]`, Section 1 (Summary warning banner + Table 1), and Section 3 (QC table). Every ClinVar, gnomAD, and MyVariant/dbNSFP REVEL missense mapping MUST also verify `canonical_seq[pos - 1] == wt_aa` before joining.
- **Fowler Lab color convention (`palette.py`, `plotting.py`, `report.py`):** Always use the official Fowler Lab palette: 25-stop diverging ramp (`#176082` deep steel blue for reduced/LoF → `#FAF9FA`/`#E0E0E0` neutral WT → `#3A060D` deep wine red for increased/GoF), exact clinical colors (`Pathogenic` / grouped `P/LP` = `#CA7682`, `Likely pathogenic` = `#E6B1B8`, `Benign` / grouped `B/LB` = `#1D7AAB`, `Likely benign` = `#63A1C4`, `VUS` = `#A0A0A0`, `Conflicting` = `#808080`), and orthogonal categorical cluster colors (`#1A936F`, `#739E2B`, `#E08E1B`, `#7353BA`, `#C23B8A`).
- **Strict clinical variant filtering & GRCh38 coordinates (`annotate.py`):** ClinVar benchmarking MUST restrict strictly to single-amino-acid missense variants (rejecting frameshifts/indels/nonsense), preserve GRCh38 `chrom-pos-ref-alt` coordinates from both gnomAD v4 and NCBI ClinVar `canonical_spdi`, map `"no assertion criteria provided"` strictly to `0★`, report the full gene-wide ClinVar missense inventory (`P`, `P/LP`, `LP`, `VUS`, `Conflicting`, `LB`, `B/LB`, `B`), enforce `clinvar_stars >= min_stars` (default `1★`) consistently across ALL figures (including gnomAD overlays!), and exclude likely splice-altering variants (`SpliceAI DS_max > 0.20`) since transgenic cDNA assays do not measure splicing.
- **Manuscript prose report style (`report.py`):** Write `narrative.yaml` in cohesive scientific paragraphs (zero bullet lists in body prose), integrate numbered main tables (`Table 1`–`Table 7`) and figures (`Figure 1`–`Figure 8`), include a `P/LP` vs. `B/LB` ROC curve in Figure 6, and place the complete scored ClinVar control table at the bottom as Supplementary `Table S1` (`#table-s1`).
- **Lazy Matplotlib imports (`plotting.py`):** Keep `matplotlib` imported inside plotting helpers with `matplotlib.use("Agg")` so CLI startup and non-plotting commands remain instant and headless-safe.
- **Mandatory MaveDB mapping cross-check (`mavedb.py`):** Whenever MaveDB annotations are fetched (`dms-analysis mavedb fetch-annotations` or `dms-analysis mavedb compare`), ALWAYS run `compare_local_vs_mavedb_mappings()` to pressure-test our local MANE Select GRCh38 SNV coordinates, cDNA (`c.`) mappings, ClinVar hits, and gnomAD hits against MaveDB's `/variant-details` reverse-translation output, inspect `mapping_comparison_summary.json` and `mapping_discrepancies.tsv`, and report any discrepancies explicitly to the user.
- **Stdlib-safe catalog module (`publish.py`):** Keep top-level imports in `publish.py` strictly Python stdlib (lazy-importing `yaml`, `pandas`, and internal modules inside non-catalog functions) so the cluster cron (`~/antigravity/bin/refresh_catalogs.sh`) can execute `build_assembled_catalog()` directly with `/usr/bin/python3` and `PYTHONPATH` with zero cluster `.venv`.
- **Offline deterministic tests (`tests/test_dms_basic_analysis.py`):** Every new analysis feature or bug fix must add a deterministic offline test (zero live HTTP calls) and pass `MPLCONFIGDIR=/tmp/mpl_cache uv run pytest -v`.
