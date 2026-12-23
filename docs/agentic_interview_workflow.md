# Agentic Interview Workflow & Variant Effect Map Report Rubric

`dms_basic_analysis` pairs deterministic Python/CLI computation with an AI research agent that interviews the scientist, makes transparent QC choices, verifies external literature, and compiles a publication-style **Variant Effect Map Report**. For underlying statistical and annotation methodology, see [Methods & Annotations](methods_and_annotations.md).

## Step-by-Step Interview Guide

### Phase 1 — Inspect Before Asking
Before asking any questions, run:
```bash
uv run dms-analysis fetch ~/projects/<GENE>/<YYYYMMDD_label>
uv run dms-analysis inspect ~/projects/<GENE>/<YYYYMMDD_label>
```
Extract automatically:
- Experiment description, assay type, condition, and tag orientation (`provenance.json`, `seqtoscore_config.yaml`)
- Scored variant counts by class (missense, synonymous, 3-nt deletion, nonsense, frameshift)
- Pairwise replicate Pearson *r* / Spearman *ρ*, median barcodes per replicate, per-channel read counts, and any `auto_flagged_outlier_replicates`

### Phase 2 — Concise Scientist Interview (3–5 Targeted Questions)
Only ask about genuinely ambiguous or interpretive choices:
1. **Assay, canonical naming & biological context:** Confirm what the construct/assay measures (e.g., steady-state abundance via N- or C-terminal LABEL-seq, activity, interaction), cell line, standardized `condition` label (**`Untreated`** for unperturbed baseline, **`DMSO`** for vehicle, or standardized perturbation like `HSP90i`, `SerumStarve`, `anti-A2` so `ASSEMBLED_DATASETS/` track names stay consistent across tiles), and key biological questions or known benchmark variants.
2. **QC & filtering confirmation:** Show the per-replicate correlation/barcode summary and any auto-flagged outlier replicate(s). Confirm `exclude_replicates`, `min_reps`, `min_mean_barcodes`, and score track (`score` vs `std_score`).
3. **Protein isoform, domains & structure:** Confirm canonical UniProt accession, AlphaFold vs. canonical experimental PDB structures (`canonical_pdbs`, `focus_structure_range`), and any specialized domains/motifs/binding interfaces to highlight.
4. **Clinical & population focus:** Confirm ClinVar primary star threshold (default `>= 1★`, `SpliceAI DS_max <= 0.20`, with gene-wide inventory and `>= 2★` context), associated human disease/inheritance mode, and any specific clinical or gnomAD variants to highlight.
5. **Report emphasis:** Confirm whether the Variant Effect Map Report is for internal lab QC/resequencing decisions or manuscript drafting, and whether additional sections are desired.

### Phase 3 — `narrative.yaml` Schema (Manuscript Prose Style)
Write `report/narrative.yaml` in crisp, active scientific prose modeled on Fowler Lab DMS manuscripts — **flowing paragraphs rather than bullet lists**, integrating statistics, biological interpretation, and inline references to numbered **Tables 1–7**, **Supplementary Table S1** (`[Table S1](#table-s1)`), and **Figures 1–8**:

```yaml
executive_summary: |
  1–2 tight abstract-style paragraphs summarizing clinical motivation (VUS burden), dataset scope and QC filtering, the central biological/structural finding, clinical & VEP performance, and the main implication (citing Table 1).
protein_background: |
  1–2 paragraphs reviewing domain architecture, cellular function, and human disease genetics with clickable PubMed and PDB links (citing Figure 1).
assay_interpretation: |
  2–3 paragraphs explaining what the assay measures, construct-tag implications (e.g., N- vs C-terminal truncations), mechanistic interpretation of the score readout, and what the assay resolves versus its blind spots.
data_quality_notes: |
  2 paragraphs covering sequencing depth, replicate agreement, filtering rationale (e.g., excluded outlier replicate), post-filter coverage, barcode support, and localized dropout regions (citing Table 2 and Figure 2).
structure_function_notes: |
  2 paragraphs reading the substitution heatmap (Figure 3) and 3D structure projection (Figure 4, Table 3): domain tolerance hierarchy, RSA/burial and pLDDT relationships, structural hotspots, and domain boundaries.
clustering_notes: |
  2 paragraphs interpreting the Ward hierarchical clustering archetypes (Table 4, Figure 5) in biochemical and structural terms, referencing the orthogonal categorical cluster colors.
clinical_variants_notes: |
  2 paragraphs walking through the gene-wide ClinVar missense inventory and 4-step filtering funnel (Table 5; missense-only, >=1*, SpliceAI <= 0.20 with named exclusions, assay overlap), P/LP vs. B/LB separation, ROC curve, OddsPath calibration, and prioritized abnormal VUS (citing Figure 6 and [Table S1](#table-s1)).
gnomad_notes: |
  1 paragraph interpreting gnomAD v4 gene constraint (pLI, LOEUF, missense Z), population overlap, allele-frequency tier trends, and ClinVar overlay (citing Table 6 and Figure 7).
vep_notes: |
  2 paragraphs comparing experimental scores with AlphaMissense and REVEL (Table 7, Figure 8), contrasting concordant domains against high-VEP / WT-like assay blind spots.
caveats_and_next_steps: |
  2–3 Discussion-style paragraphs addressing mechanistic validation, technical limitations (e.g., cDNA splicing blind spot, depth/replicates), and complementary orthogonal assays.
references:
  - "Author et al. (Year). Title. *Journal* Vol:Pages. [PMID: XXXXXXXX](https://pubmed.ncbi.nlm.nih.gov/XXXXXXXX/)"
```

Re-compile the report cleanly (zero refetch/recompute) with:
```bash
uv run dms-analysis report ~/projects/<GENE>/<YYYYMMDD_label> --narrative ~/projects/<GENE>/<YYYYMMDD_label>/report/narrative.yaml
```
