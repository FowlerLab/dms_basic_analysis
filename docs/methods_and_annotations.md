# Methods, External Annotations & Statistical Procedures

This document provides publication-grade methodological detail for **`dms_basic_analysis`**, covering replicate quality control, external database acquisition, genomic-to-protein coordinate resolution, structural calculations, hierarchical clustering, clinical benchmarking, and visualization standards.

---

## 1. Input Ingestion & Provenance (`fetch`)

`dms-analysis fetch` pulls scored outputs from a `seqtoscore` experiment directory (either locally or read-only from the UW GS cluster via `ssh -o BatchMode=yes gs` / `rsync`) into `data/raw/`:

- `variant_scores.tsv` — variant-level replicate scores, quantified barcode counts (`quant_barcodes_rep_*`), and per-channel read counts (`counts_*`).
- `excluded_variants.tsv` — variants filtered upstream by `seqtoscore`.
- `provenance.json`, `qc_summary.json`, and `seqtoscore_config.yaml` — upstream run metadata, mapping rates, read depth, and construct/condition details.

All cluster operations are strictly read-only; no files are modified on `gs`.

---

## 2. Replicate Quality Control, Filtering & Re-Aggregation (`filter`)

1. **Per-replicate diagnostics:** Across all available replicate score columns (`score_1`, `score_2`, ..., or `std_score_*`), the pipeline computes:
   - All pairwise Pearson *r* and Spearman *ρ* correlations on shared scored variants.
   - Per-replicate variant count, median quantified barcodes per variant (`quant_barcodes_rep_k`), and median per-channel read counts (`Flag`, `HT`, etc.).
2. **Automated outlier-replicate flagging:** When ≥3 replicates are present and `auto_detect_outlier_reps: true`, a replicate *k* is automatically flagged if its mean pairwise Pearson *r* with all other replicates is below `outlier_rep_r_threshold` (default `0.45`) **and** at least `outlier_rep_r_margin` (default `0.20`) lower than the mean pairwise *r* among the remaining replicates. Users may also explicitly exclude replicates via `filtering.exclude_replicates`.
3. **Clean score re-aggregation:** Dropping excluded replicate(s), the pipeline retains variants scored in at least `min_reps` (default `2`) kept replicates (optionally enforcing `min_mean_barcodes`) and recomputes strictly from kept replicates:
   - `score_clean`: arithmetic mean across kept replicates
   - `score_clean_sd`: sample standard deviation (`ddof=1`)
   - `score_clean_se`: `score_clean_sd / sqrt(n_reps)`
   - `score_clean_ci_low` / `score_clean_ci_high`: two-sided 95% Student's *t* confidence interval (`df = n_reps - 1`)
   - `mean_quant_barcodes_clean`: mean quantified barcodes per variant across kept replicates
4. **Empirical synonymous classification:** Using the 2.5th (`lower_cutoff`) and 97.5th (`upper_cutoff`) percentiles of `score_clean` among synonymous variants, every variant is assigned `classification_clean` ∈ `{low, wt-like, high}`. All audit counts and thresholds are saved to `data/processed/filter_audit.json`.

---

## 3. External Annotations & Genomic Coordinate Handling (`annotate`)

Every external query is cached locally under `data/reference/` so subsequent runs are deterministic, auditable, and work completely offline.

### Summary of External Data Sources

| Annotation | Source & Endpoint | Build / Reference | Local Cache |
| :--- | :--- | :--- | :--- |
| Canonical protein sequence & curated domains | [UniProtKB REST API](https://rest.uniprot.org/uniprotkb/) | Canonical UniProt isoform | `uniprot.json` |
| All-variant GRCh38 SNV coordinate map | [Ensembl REST API](https://rest.ensembl.org/) (`lookup/id` + `sequence/id?type=cds`) | **GRCh38** / MANE Select `ENST` | `<GENE>_mane_snv_map.tsv`, `<GENE>_ensembl_transcript.json` |
| Predicted protein domains | [EMBL-EBI InterPro REST API](https://www.ebi.ac.uk/interpro/api/) (Pfam / InterPro) | UniProt accession | `interpro_domains.json` |
| 3D structure (monomer) | [AlphaFold Protein Structure Database API](https://alphafold.ebi.ac.uk/api/prediction/) | AlphaFold DB v6/v4 mmCIF | `AF-<ACC>-F1-model_v*.cif` |
| Canonical experimental 3D structures | [RCSB PDB](https://files.rcsb.org/download/) | User-specified PDB IDs | `<PDB_ID>.pdb` |
| AlphaMissense (all 19×*L* substitutions) | AlphaFold DB per-protein `amAnnotationsUrl` CSV | Canonical UniProt residue index | `AF-<ACC>-alphamissense.csv` |
| REVEL (SNV-accessible missense) | [MyVariant.info](https://myvariant.info/v1/query) (`dbnsfp`, `assembly=hg38`) | GRCh38 / Ensembl `ENST` | `<GENE>_revel_dbnsfp.tsv` |
| Population variants, AFs & gene constraint | [gnomAD v4 GraphQL API](https://gnomad.broadinstitute.org/api) (`gnomad_r4`) | **GRCh38** / MANE Select | `<GENE>_gnomad_v4.json` |
| Clinical variant classifications | [NCBI ClinVar E-utilities](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/) + gnomAD v4 `clinvar_variants` | **GRCh38** (`canonical_spdi` + `variant_id`) | `<GENE>_clinvar_ncbi.tsv` |
| Splicing impact (`SpliceAI DS_max`) | gnomAD v4 `in_silico_predictors` + [Ensembl VEP REST](https://rest.ensembl.org/vep/human/region?SpliceAI=1) | **GRCh38** (1-based VCF) | `<GENE>_spliceai.tsv` |

### Genomic-to-Protein Coordinate Resolution & Validation

Because deep mutational scanning libraries are scored at the **amino-acid substitution level** (`WT{pos}MUT`, e.g., `R369W`), while population, clinical, and splicing databases are indexed at the **genomic nucleotide level** (GRCh38 `chrom-pos-ref-alt`), `annotate.py` enforces strict coordinate normalization and canonical-sequence checks at every join:

1. **Unified GRCh38 genomic coordinates (`chrom-pos-ref-alt`, 1-based VCF):**
   - **All-variant MANE Select SNV enumeration (`fetch_mane_snv_map`):** Fetches the gene's MANE Select / canonical Ensembl transcript exon boundaries and spliced CDS sequence on GRCh38, verifies exact translation against `canonical_seq`, and deterministically enumerates all 9 single-nucleotide mutations at every codon (`1..L`). Exons are walked in 5'→3' transcription order and reverse-strand (`strand == -1`) alleles are complemented so `grch38_snv_ids` (`chrom-pos-ref-alt`) are always emitted on the GRCh38 forward (`+`) strand alongside `hgvs_c_snvs`, `n_snv_alleles` (`1`–`6`), and `snv_accessible` (`True` vs. `False` for 2–3 bp MNV-only substitutions).
   - **gnomAD v4:** Queried explicitly with `dataset: gnomad_r4` and `reference_genome: GRCh38`. Both population variants (`variants`) and gnomAD-hosted ClinVar records (`clinvar_variants`) carry native 1-based GRCh38 `variant_id` strings (`chrom-pos-ref-alt`) and MANE Select / canonical Ensembl transcript `hgvsp` annotations.
   - **NCBI ClinVar E-utilities:** Queried with `<GENE>[gene] AND "missense variant"[molecular_consequence]` to capture recent ClinVar submissions that have not yet propagated into gnomAD's periodic ClinVar mirror. Each record's GRCh38 `canonical_spdi` (`NC_0000XX.Y:pos0:ref:alt`, 0-based) is converted to 1-based GRCh38 VCF `chrom-pos-ref-alt` and cross-checked against the `variation_loc` entry where `assembly_name == "GRCh38"`.
   - **SpliceAI via Ensembl VEP:** Any ClinVar GRCh38 coordinate lacking a precomputed `spliceai_ds_max` from gnomAD v4 is batch-queried against Ensembl VEP GRCh38 (`POST /vep/human/region?SpliceAI=1`, 120 variants/batch). Returned `transcript_consequences` are restricted to `SYMBOL == <GENE>`, and `SpliceAI DS_max` is computed as `max(DS_AG, DS_AL, DS_DG, DS_DL)` across acceptor/donor gain and loss scores ([Jaganathan et al., 2019](https://pubmed.ncbi.nlm.nih.gov/30661751/)).
   - **REVEL via MyVariant.info / dbNSFP:** Queried with `assembly=hg38`. Transcript-specific amino-acid positions are matched first to the canonical Ensembl transcript ID (`ENST...`); if unavailable, positions are matched only when `canonical_seq[pos - 1] == ref_aa`.
2. **Strict single-AA missense parsing & canonical sequence verification:**
   - `parse_hgvsp_to_short()` accepts strictly single-amino-acid missense strings (`p.Arg369Trp` or `p.(Arg369Trp)`) and explicitly rejects frameshifts (`fs`), nonsense (`Ter`, `*`), deletions/insertions/duplications (`del`, `ins`, `dup`, `ext`), and synonymous (`=`, `wt == mut`) variants.
   - Every gnomAD, ClinVar, AlphaMissense, and REVEL variant is verified against the canonical UniProt sequence (`1 <= pos <= len(canonical_seq)` and `canonical_seq[pos - 1] == wt_aa`) before merging, preventing off-by-one or alternative-isoform mismatches.
3. **Handling codon degeneracy (multiple nucleotide changes → one AA substitution):**
   - **gnomAD v4:** Joint allele frequency per SNV is computed across exomes + genomes as `(AC_exome + AC_genome) / (AN_exome + AN_genome)`. When multiple SNVs encode the same missense AA change, `gnomad_ac` and `gnomad_hom` are summed, `gnomad_an` and `gnomad_af` take the maximum across alleles, and `gnomad_n_alleles` records the number of distinct genomic alleles.
   - **ClinVar:** NCBI ClinVar and gnomAD-hosted ClinVar records are merged and deduplicated to one representative record per missense AA substitution, prioritized by: (1) highest review-status gold stars (`0–4★`, with `"no assertion criteria provided"` strictly mapped to `0★`), (2) classification tier (`P/LP > B/LB > VUS > Conflicting > Other`), (3) presence of a GRCh38 genomic coordinate, and (4) presence of a `SpliceAI` score, while preserving fallback GRCh38 coordinates and SpliceAI scores across duplicate rows.
   - **REVEL:** When multiple SNVs encode the same AA substitution, `revel_score` takes the conservative maximum across SNVs and records `n_snvs_revel`.

### Clinical Variant Filtering Funnel & Calibration

ClinVar missense benchmarking applies a transparent four-step funnel reported gene-wide in **Table 5**:
1. **Consequence filter:** Canonical single-AA missense substitutions matching the UniProt reference sequence.
2. **Review-status filter (`≥1★` default, configurable via `annotations.clinvar_min_stars`):** Retains variants with assertion criteria provided (`≥1★`), excluding `0★` records. (A secondary `≥2★` high-confidence summary is always computed alongside.)
3. **Splicing filter (`SpliceAI DS_max ≤ 0.20` default, configurable via `annotations.clinvar_max_spliceai`):** Excludes predicted splice-altering missense variants, because transgenic cDNA assays do not measure pre-mRNA splicing. All excluded scored variants are explicitly logged in `annotation_summary.json` and cited in Section 5.
4. **Assay overlap:** Intersects passing ClinVar variants with quality-filtered variants in the DMS dataset.

On the resulting `P/LP` vs. `B/LB` truth set, the pipeline determines the dominant effect direction (`low` vs. `high` relative to synonymous median), computes ROC curves and **AUROC** for the assay alongside **AlphaMissense** and **REVEL** on the identical controls, runs a two-sided Mann–Whitney U test, and calculates bidirectional **OddsPath** ([Brnich et al., 2019](https://pubmed.ncbi.nlm.nih.gov/31892348/)) for **both** abnormal (`PS3`) and normal (`BS3`) assay calls across **both** the low-score (`< syn 2.5%`) and high-score (`> syn 97.5%`) cutoffs (`PS3_Supporting > 2.08`, `PS3_Moderate > 4.3`, `PS3_Strong > 18.7`; `BS3_Supporting < 0.48`, `BS3_Moderate < 0.23`, `BS3_Strong < 0.053`; rendered in **Figure 6**, bottom right).

---

## 4. 3D Structural Analysis & Ribbon Visualization (`structure.py`, `ribbon3d.py`)

All structural computations run in pure Python + NumPy (zero external binaries such as DSSP, FreeSASA, or PyMOL):

- **mmCIF parsing:** Extracts heavy-atom coordinates, pLDDT confidence scores (stored in `B_iso_or_equiv`), and secondary structure records (`_struct_conf` α-helices and AlphaFold v6 `STRN` β-strands, excluding polyproline II `HELX_LH_PP_P`, plus `_struct_sheet_range` where present).
- **Relative Solvent Accessibility (RSA):** Vectorized Shrake–Rupley algorithm using a 92-point Fibonacci sphere per heavy atom, a `1.4 Å` water probe radius, element-specific van der Waals radii, and normalization against theoretical maximum residue ASA values (Tien et al., 2013). Residues with `RSA < 0.20` are classified as **buried** (`buried_rsa_threshold`), and residues with `pLDDT ≥ 70` as **ordered** (`ordered_plddt_threshold`).
- **Score-projected structures:** Writes positional mean scores directly into the B-factor column of `<GENE>_structure_scores.cif` and `<GENE>_structure_scores.pdb` for external 3D viewers (Mol\*, ChimeraX, PyMOL).
- **Static & interactive 3D ribbons:** `ribbon3d.py` renders shaded, depth-sorted 3D protein ribbons directly in Matplotlib for static figures (`06_structure_function`, `07_position_clustering`), while the self-contained HTML report embeds an interactive **3Dmol.js** viewer with clickable color layers (Mean Score, Domains, ClinVar `≥1★`, Position Clusters, AlphaMissense) and an experimental PDB structure switcher.

---

## 5. Hierarchical Position Clustering (`clustering.py`)

To capture amino-acid-specific biochemical patterns across positions:
1. Build the `N_pos × 20` matrix of missense scores for all positions with at least `min_missense_per_position` (default `5`) scored missense variants, in canonical biochemical amino-acid order (`A, V, I, L, M, F, Y, W, S, T, N, Q, K, R, H, D, E, C, G, P`).
2. Impute missing individual substitutions using additive row + column effect imputation (`position_mean + aa_column_effect`, falling back to the global matrix mean) so missing substitutions do not bias Ward distances.
3. Perform agglomerative **hierarchical clustering with Ward's minimum-variance linkage** (`scipy.cluster.hierarchy.linkage(method="ward")`) on Euclidean distances.
4. Select optimal cluster count *k* ∈ `[3, 8]` by maximizing mean silhouette width (unless overridden via `clustering.fixed_k`), and order clusters monotonically by mean score (`C1` lowest/tolerant → `Ck` strongest effect).
5. Automatically summarize each cluster's biochemical substitution profile (hydrophobic, polar/charged, proline, glycine means), structural burial (`% buried`), mean pLDDT, mean AlphaMissense, domain enrichment, and representative positions.

---

## 6. Color Standards & Report Style (`palette.py`, `plotting.py`, `report.py`)

- **Diverging variant-effect scale:** Official Fowler Lab 25-stop palette ranging from deep steel blue (`#176082`, reduced / LoF) through neutral near-white (`#FAF9FA`, WT `1.0`; missing data `#E0E0E0`) to dark wine red (`#3A060D`, increased / GoF).
- **Clinical classifications:** `Pathogenic` / grouped `P/LP` = `#CA7682` (muted rose), `Likely pathogenic` = `#E6B1B8` (blush pink), `Benign` / grouped `B/LB` = `#1D7AAB` (deep steel blue), `Likely benign` = `#63A1C4` (sky blue), `VUS` = `#A0A0A0` (silver gray), `Conflicting` = `#808080`.
- **Position clusters:** Orthogonal colorblind-friendly categorical palette (`#1A936F` emerald teal, `#739E2B` olive green, `#E08E1B` warm amber, `#7353BA` royal violet, `#C23B8A` orchid magenta, plus terracotta/cyan/espresso for `k = 6–8`) so cluster identity never visually collides with the blue-to-wine score ramp.
- **Manuscript-style report:** Compiles clean scientific prose (`narrative.yaml`) integrated with numbered tables (`Table 1`–`Table 7`), 8 publication figures (PNG + SVG), an interactive 3D structure panel, a numbered bibliography with clickable PubMed/PDB links, and a complete **Supplementary Table S1** of all scored ClinVar controls at the end of the document.

---

## 7. MaveDB Deposition & Mapped Annotation Retrieval (`mavedb.py`)

`dms-analysis mavedb` integrates directly with the [MaveDB v1 REST API](https://api.mavedb.org/docs):

- **`dms-analysis mavedb export <project_dir>`:** Normalizes clean variant IDs to strict MaveHGVS (`_wt`, `p.Ser2=`, `p.Arg369Trp`, `p.Ser2del`, `p.Gln50Ter`; skipping frameshifts lacking nucleotide coordinates), writes MaveDB-compliant `scores.csv`, `counts.csv` (kept replicates only), `score_columns_metadata.json`, `count_columns_metadata.json`, and pre-populated `deposition_payload.json` (`ExperimentCreate` + `ScoreSetCreate`).
- **`dms-analysis mavedb upload <project_dir>`:** Authenticates via `X-API-key` read from the `MAVEDB_API_KEY` environment variable (or `~/.env`; never committed or logged), resolves an active CC0/CC-BY license via `GET /api/v1/licenses/active`, creates an Experiment (`POST /api/v1/experiments/`) and **private draft** Score Set (`POST /api/v1/score-sets/`), and uploads the CSV/JSON bundle via multipart `POST /api/v1/score-sets/{urn}/variants/data`. It **never** calls `/publish` automatically, writing `mavedb/upload_receipt.json` with the private draft URL for manual review.
- **`dms-analysis mavedb fetch-annotations <project_dir> [--urn URN]`:** Downloads MaveDB's `/variant-details` (NDJSON containing GA4GH VRS/Cat-VRS IDs and annotations, parsed into `mavedb_variant_summary.tsv`), `/clinical-controls`, and `/gnomad-variants`. Note that per MaveDB's `MappedTriple` specification, protein-only (`hgvs_pro`) deposits populate VRS/protein/ClinVar/gnomAD annotations without fabricating ambiguous `c.`/`g.` fan-outs; for pre-upload genomic coordinates of all SNV-accessible variants, use the local MANE Select SNV columns (`grch38_snv_ids`, `hgvs_c_snvs`, `snv_accessible`) in `variant_scores_annotated.tsv`.

---

## 8. Project Directory Organization & Run Versioning

When additional sequencing runs or updated `seqtoscore` score tables arrive for an existing gene, keep runs lightweight, immutable, and easy to compare by prefixing each analysis directory with `YYYYMMDD_` under `~/projects/<GENE>/`:

```text
~/projects/ETV6/
├── 20261218_basal/               # Initial run (frozen snapshot)
│   ├── analysis_config.yaml
│   ├── data/{raw,reference,processed}/
│   ├── figures/
│   └── report/
├── 20261222_basal_reseq/         # Updated run after resequencing (copies or symlinks data/reference/)
│   ├── analysis_config.yaml
│   ├── data/{raw,reference,processed}/
│   ├── figures/
│   └── report/
└── latest -> 20261222_basal_reseq   # Optional symlink to current active analysis
```

Each dated subdirectory is completely self-contained and reproducible from its own `analysis_config.yaml` and `data/raw/provenance.json`, without requiring external versioning databases or overwriting earlier reports.

---

## 9. Multi-Tile Assembly, QC Sync-Back & Versioned `ASSEMBLED_DATASETS/` Publication (`qc_filter.py`, `publish.py`)

- **Multi-tile assembly (`sources:` + `assembly:`):** When a gene spans multiple sublibraries (e.g., `F8 MAVE1 + MAVE2`, `RET SB1 + SB2`), declare each tile under `sources:` with optional per-tile `exclude_replicates`, `tile_range: [lo, hi]` (clipping off-tile library bleed), and gapped-construct `position_offset` + `position_offset_min_pos` (e.g., BDD-F8 shifts positions `>= 986` by `+681` to match full-length MANE Select `P00451`). Each tile undergoes independent replicate QC before stitching; overlapping variants are audited on non-frameshift classes (`missense`, `synonymous`, `nonsense`, `3nt deletion`) and resolved via `overlap_policy` (`higher_barcodes` default, `inv_var`, or `mean`) with optional `tile_scale_mode` (`none` default, `syn_non_anchor`, `median_shift`).
- **QC sync-back (`dms-analysis sync-to-seqtoscore`):** Audits downstream `exclude_replicates` and `position_offset`/`position_offset_min_pos` choices against upstream `seqtoscore` configs (dry-run by default) and emits exact config patches plus 5-second Stage 2 `seqtoscore score` re-score commands.
- **Versioned cluster publication (`dms-analysis publish`):** Stages a lean reproducible snapshot (`analysis_provenance.json`, processed score/cluster tables, figures, HTML/MD reports, MaveDB export) into `/net/fowler/vol1/shared/pipeline_outputs/ASSEMBLED_DATASETS/<GENE>/<dataset_id>/` (dry-run by default; requires `--confirm`). Snapshots are immutable and tracked along a logical `dataset_track` (`<GENE>__<assay>[_<condition>]`) with auto-incrementing `version`, `supersedes` lineage, `--note` changelogs, automatic superseding of prior `active` snapshots, a `canonical` freeze guard (`--replace-canonical`), atomic relative `latest_<track_slug>` symlinks, and upstream SHA-256 `freshness` detection (`current` | `stale_upstream` | `unknown`) displayed in the **Assembled Datasets** tab of `fowler-dashboard`.
