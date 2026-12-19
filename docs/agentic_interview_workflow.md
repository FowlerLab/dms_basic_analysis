# Agentic Interview Workflow & Variant Effect Map Report Rubric

`dms_basic_analysis` pairs deterministic Python/CLI computation with an AI research agent that interviews the scientist, makes transparent QC choices, verifies external literature, and compiles a concise **Variant Effect Map Report**.

## Step-by-Step Interview Guide

### Phase 1 — Inspect Before Asking
Before asking any questions, run:
```bash
uv run dms-analysis fetch ~/projects/<GENE>
uv run dms-analysis inspect ~/projects/<GENE>
```
Extract automatically:
- Experiment description, assay type, condition, and tag orientation (`provenance.json`, `seqtoscore_config.yaml`)
- Scored variant counts by class (missense, synonymous, 3-nt deletion, nonsense, frameshift)
- Pairwise replicate Pearson *r* / Spearman *ρ*, median barcodes per replicate, and any `auto_flagged_outlier_replicates`

### Phase 2 — Concise Scientist Interview (3–5 Targeted Questions)
Only ask about genuinely ambiguous or interpretive choices:
1. **Assay & biological context:** Confirm what the construct/assay measures (e.g., steady-state abundance via N- or C-terminal LABEL-seq, activity, interaction), cell line, and key biological questions or known benchmark variants.
2. **QC & filtering confirmation:** Show the replicate correlation table and any auto-flagged outlier replicate(s). Confirm `exclude_replicates`, `min_reps`, `min_mean_barcodes`, and score track (`score` vs `std_score`).
3. **Protein isoform, domains & structure:** Confirm canonical UniProt accession, AlphaFold vs experimental PDB structure, and any specialized domains/motifs/binding interfaces to highlight.
4. **Clinical & population focus:** Confirm ClinVar primary star threshold (default `>= 2★`), associated human disease/inheritance mode, and whether to highlight specific clinical or gnomAD variants.
5. **Report emphasis:** Confirm whether the Variant Effect Map Report is for internal lab QC/resequencing decisions or manuscript drafting, and whether additional sections are desired.

### Phase 3 — `narrative.yaml` Schema
After running `filter`, `annotate`, `cluster`, and `plot`, inspect the quantitative JSON summaries and figures, verify key papers in PubMed, and write `~/projects/<GENE>/report/narrative.yaml`:

```yaml
executive_summary: |
  3-4 high-signal bullet takeaways summarizing coverage, data quality, main biological findings, and top caveat/next step.
protein_background: |
  Concise review of what is known about the protein's domain architecture, cellular function, and human disease genetics (with inline citations).
assay_interpretation: |
  What the assay directly measures, construct tag implications (e.g. N-term vs C-term truncation handling), and what mechanisms it can vs. cannot resolve.
data_quality_notes: |
  Interpretation of sequencing depth, mapping rate, replicate correlations, filtering decisions (e.g. excluded bad replicate), and whether deeper sequencing will rescue missing variants.
structure_function_notes: |
  Key structural insights: burial/RSA correlation, domain tolerance hierarchy, ordered vs. disordered regions, and notable 3D destabilization hotspots.
clustering_notes: |
  Biological interpretation of the Ward position clusters (core vs. proline-sensitive vs. exposed/disordered vs. stabilizing sites).
clinical_variants_notes: |
  Interpretation of ClinVar >=2* P/LP vs B/LB separation, discordant pathogenic variants (likely non-destabilizing LoF), VUS abnormal fraction, and gnomAD constraint / AF trends.
vep_notes: |
  Comparison with AlphaMissense and REVEL, highlighting specific residues/domains where predictors indicate high pathogenicity despite WT-like abundance.
caveats_and_next_steps: |
  Actionable next steps (e.g., deeper sequencing, complementary activity/interaction assays, follow-up validation).
references:
  - "Author et al. (Year). Title. Journal. PMID: XXXXXXXX (https://pubmed.ncbi.nlm.nih.gov/XXXXXXXX/)"
```

Re-compile the report cleanly with:
```bash
uv run dms-analysis report ~/projects/<GENE> --narrative ~/projects/<GENE>/report/narrative.yaml
```
