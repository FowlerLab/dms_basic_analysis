"""External bioinformatics annotations: UniProt/InterPro, AlphaFold, ClinVar, gnomAD, AlphaMissense, REVEL."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
from sklearn.metrics import roc_auc_score

from dms_basic_analysis.config import AnalysisConfig, ProjectLayout

AA3_TO_1: dict[str, str] = {
    "Ala": "A",
    "Arg": "R",
    "Asn": "N",
    "Asp": "D",
    "Cys": "C",
    "Glu": "E",
    "Gln": "Q",
    "Gly": "G",
    "His": "H",
    "Ile": "I",
    "Leu": "L",
    "Lys": "K",
    "Met": "M",
    "Phe": "F",
    "Pro": "P",
    "Ser": "S",
    "Thr": "T",
    "Trp": "W",
    "Tyr": "Y",
    "Val": "V",
    "Ter": "*",
    "Sec": "U",
}

AA1_TO_3: dict[str, str] = {v: k for k, v in AA3_TO_1.items()}

_DNA_COMP: dict[str, str] = {"A": "T", "T": "A", "C": "G", "G": "C"}

_CODON_TABLE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

_HGVSP_MISSENSE_RE = re.compile(
    r"p\.\(?([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)?(?:$|[^A-Za-z0-9_*])"
)
_NON_MISSENSE_HGVSP_RE = re.compile(r"(fs|del|ins|dup|ext|Ter|\*|=|\?)", re.IGNORECASE)

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "FowlerLab-dms-basic-analysis/0.1"})


def _get_json(url: str, *, params: dict[str, Any] | None = None, timeout: int = 45) -> Any:
    for attempt in range(4):
        resp = _SESSION.get(url, params=params, timeout=timeout)
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(1.5 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()
    return {}


def _post_json(url: str, *, payload: dict[str, Any], timeout: int = 60) -> Any:
    for attempt in range(4):
        resp = _SESSION.post(url, json=payload, timeout=timeout)
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(2.0 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()
    return {}


def parse_hgvsp_to_short(hgvsp: str | None) -> str | None:
    """Convert 'p.Arg123Cys' or 'NP_...:p.(Arg123Cys)' to canonical 'R123C' (strictly missense)."""
    if not hgvsp or not isinstance(hgvsp, str):
        return None
    # Isolate protein-level annotation if a full ClinVar title like "NM_...(GENE):c.123del (p.Glu438SerfsTer12)" is passed
    p_idx = hgvsp.find("p.")
    if p_idx == -1:
        return None
    p_part = hgvsp[p_idx:].split()[0].rstrip(");,")
    if _NON_MISSENSE_HGVSP_RE.search(p_part):
        return None
    m = _HGVSP_MISSENSE_RE.search(p_part)
    if not m:
        return None
    wt = AA3_TO_1.get(m.group(1))
    pos = int(m.group(2))
    mut = AA3_TO_1.get(m.group(3))
    if not wt or not mut or mut == "*" or wt == mut:
        return None
    return f"{wt}{pos}{mut}"


def parse_clinvar_star_rating(review_status: Any) -> int:
    """Map ClinVar review status string to 0-4 gold stars."""
    if review_status is None or (isinstance(review_status, float) and np.isnan(review_status)):
        return 0
    s = str(review_status).strip().lower()
    if not s or s == "nan":
        return 0
    if "no assertion" in s or "no classification" in s or "no interpretation" in s:
        return 0
    if "practice guideline" in s:
        return 4
    if "reviewed by expert panel" in s:
        return 3
    if "multiple submitters, no conflicts" in s:
        return 2
    if "criteria provided" in s:
        return 1
    return 0


def parse_spdi_to_grch38_vid(
    canonical_spdi: str | None,
    variation_locs: list[dict[str, Any]] | None = None,
) -> str:
    """Convert NCBI ClinVar GRCh38 SPDI (0-based) + variation_loc into 1-based GRCh38 chrom-pos-ref-alt."""
    chrom = ""
    pos_loc = ""
    for loc in variation_locs or []:
        if str(loc.get("assembly_name") or "").upper() == "GRCH38":
            chrom = str(loc.get("chr") or "").strip().replace("chr", "")
            pos_loc = str(loc.get("start") or "").strip()
            break
    if not canonical_spdi or ":" not in str(canonical_spdi):
        return ""
    parts = str(canonical_spdi).strip().split(":")
    if len(parts) != 4:
        return ""
    seq_acc, pos0_s, ref_a, alt_a = parts
    if not ref_a or not alt_a:
        return ""
    try:
        pos1 = int(pos0_s) + 1
    except ValueError:
        return ""
    if not chrom:
        # Derive chromosome from RefSeq GRCh38 NC_ accession (NC_000001..22, 23=X, 24=Y, 12920=M)
        m_nc = re.match(r"^NC_0*(\d+)\.", seq_acc)
        if m_nc:
            num = int(m_nc.group(1))
            if 1 <= num <= 22:
                chrom = str(num)
            elif num == 23:
                chrom = "X"
            elif num == 24:
                chrom = "Y"
            elif num == 12920:
                chrom = "M"
    if not chrom:
        return ""
    # Sanity-check against GRCh38 variation_loc start when present for SNVs
    if pos_loc and len(ref_a) == 1 and len(alt_a) == 1:
        try:
            if abs(int(pos_loc) - pos1) > 1:
                pos1 = int(pos_loc)
        except ValueError:
            pass
    return f"{chrom}-{pos1}-{ref_a}-{alt_a}"


def classify_clinvar_significance(clinsig: Any) -> str:
    """Normalize ClinVar clinical significance string into P/LP, B/LB, VUS, Conflicting, Other."""
    if clinsig is None or (isinstance(clinsig, float) and np.isnan(clinsig)):
        return "Other"
    s = str(clinsig).strip().lower()
    if not s or s == "nan":
        return "Other"
    if "conflicting" in s:
        return "Conflicting"
    if "uncertain" in s:
        return "VUS"
    if "pathogenic" in s and "benign" not in s:
        return "P/LP"
    if "benign" in s and "pathogenic" not in s:
        return "B/LB"
    return "Other"


def classify_clinvar_exact(clinsig: Any) -> str:
    """Map raw ClinVar clinical significance to exact subcategory (P, P/LP, LP, VUS, Conflicting, LB, B/LB, B, Other)."""
    if clinsig is None or (isinstance(clinsig, float) and np.isnan(clinsig)):
        return "Other"
    s = str(clinsig).strip().lower()
    if not s or s == "nan":
        return "Other"
    if "conflicting" in s:
        return "Conflicting"
    if "uncertain" in s:
        return "VUS"
    if "pathogenic" in s and "benign" not in s:
        if "likely" in s and "/" in s:
            return "Pathogenic/Likely pathogenic"
        if "likely" in s:
            return "Likely pathogenic"
        return "Pathogenic"
    if "benign" in s and "pathogenic" not in s:
        if "likely" in s and "/" in s:
            return "Benign/Likely benign"
        if "likely" in s:
            return "Likely benign"
        return "Benign"
    return "Other"


# ---------------------------------------------------------------------------
# 1. UniProt + InterPro Domains
# ---------------------------------------------------------------------------


def fetch_uniprot_and_domains(
    gene: str,
    uniprot_id: str,
    ref_dir: Path,
    *,
    custom_domains: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch/cache UniProt entry and InterPro Pfam domains."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    up_cache = ref_dir / "uniprot.json"
    ip_cache = ref_dir / "interpro_domains.json"

    if up_cache.exists():
        up_data = json.loads(up_cache.read_text(encoding="utf-8"))
    else:
        acc = uniprot_id
        if not acc:
            res = _get_json(
                "https://rest.uniprot.org/uniprotkb/search",
                params={
                    "query": f"gene_exact:{gene} AND organism_id:9606 AND reviewed:true",
                    "format": "json",
                    "size": 1,
                },
            )
            results = res.get("results") or []
            if not results:
                raise ValueError(f"Could not resolve reviewed human UniProt accession for gene '{gene}'.")
            up_data = results[0]
        else:
            up_data = _get_json(f"https://rest.uniprot.org/uniprotkb/{acc}.json")
        up_cache.write_text(json.dumps(up_data, indent=2), encoding="utf-8")

    acc = up_data.get("primaryAccession", uniprot_id)
    seq = (up_data.get("sequence") or {}).get("value", "")

    # Extract Ensembl IDs from UniProt cross-references (preferring canonical isoform `-1` / MANE Select)
    ensg, enst = "", ""
    ensembl_candidates: list[tuple[int, str, str]] = []
    pdbs: list[dict[str, Any]] = []
    for xref in up_data.get("uniProtKBCrossReferences", []):
        db = xref.get("database")
        if db == "Ensembl":
            tid = str(xref.get("id") or "").split(".")[0]
            props = {p.get("key"): p.get("value") for p in xref.get("properties", [])}
            gid = str(props.get("GeneId") or "").split(".")[0]
            iso = str(xref.get("isoformId") or "")
            # Priority: 0 = canonical isoform (-1 or no isoformId), 1 = other isoform
            prio = 0 if (not iso or iso.endswith("-1")) else 1
            if tid:
                ensembl_candidates.append((prio, tid, gid))
        elif db == "PDB":
            props = {p.get("key"): p.get("value") for p in xref.get("properties", [])}
            pdbs.append(
                {
                    "pdb_id": xref.get("id"),
                    "method": props.get("Method", ""),
                    "resolution": props.get("Resolution", ""),
                    "chains": props.get("Chains", ""),
                }
            )
    if ensembl_candidates:
        ensembl_candidates.sort(key=lambda x: x[0])
        _, enst, ensg = ensembl_candidates[0]

    # Extract UniProt features (domains, DNA binding, motifs, active/binding sites)
    up_domains: list[dict[str, Any]] = []
    functional_sites: list[dict[str, Any]] = []
    for feat in up_data.get("features", []):
        ftype = feat.get("type", "")
        loc = feat.get("location") or {}
        start = (loc.get("start") or {}).get("value")
        end = (loc.get("end") or {}).get("value")
        desc = feat.get("description", "")
        if start is None or end is None:
            continue
        start_i, end_i = int(start), int(end)
        if ftype in {"Domain", "DNA binding", "Zinc finger"}:
            up_domains.append({"name": desc or ftype, "start": start_i, "end": end_i, "source": "UniProt"})
        elif ftype in {"Active site", "Binding site", "Site", "Motif", "Region"}:
            if ftype == "Region" and "Disordered" in desc:
                continue
            functional_sites.append(
                {"type": ftype, "name": desc or ftype, "start": start_i, "end": end_i}
            )

    # Fetch InterPro Pfam domains for reliable domain boundaries
    pfam_domains: list[dict[str, Any]] = []
    if ip_cache.exists():
        ip_raw = json.loads(ip_cache.read_text(encoding="utf-8"))
    else:
        ip_raw = {"results": []}
        try:
            ip_raw = _get_json(
                f"https://www.ebi.ac.uk/interpro/api/entry/pfam/protein/uniprot/{acc}",
                params={"format": "json"},
            )
            ip_cache.write_text(json.dumps(ip_raw, indent=2), encoding="utf-8")
        except Exception:
            # Never permanently cache empty error payloads from transient network failures
            ip_raw = {"results": []}

    for entry in ip_raw.get("results", []):
        meta = entry.get("metadata") or {}
        dname = meta.get("name") or meta.get("accession") or "Pfam domain"
        for prot in entry.get("proteins", []):
            for loc in prot.get("entry_protein_locations", []):
                for frag in loc.get("fragments", []):
                    pfam_domains.append(
                        {
                            "name": dname,
                            "start": int(frag["start"]),
                            "end": int(frag["end"]),
                            "source": "Pfam/InterPro",
                            "accession": meta.get("accession", ""),
                        }
                    )

    # Priority: user custom_domains > UniProt domains + non-overlapping Pfam domains
    if custom_domains:
        domains = list(custom_domains)
    else:
        domains = list(up_domains)
        for pd_item in pfam_domains:
            overlaps = any(
                min(d["end"], pd_item["end"]) - max(d["start"], pd_item["start"]) > 15
                for d in domains
            )
            if not overlaps:
                domains.append(pd_item)
        domains.sort(key=lambda d: (int(d["start"]), int(d["end"])))

    # Function comment
    func_texts = []
    for c in up_data.get("comments", []):
        if c.get("commentType") == "FUNCTION":
            for t in c.get("texts", []):
                if t.get("value"):
                    func_texts.append(t["value"])

    return {
        "uniprot_id": acc,
        "gene": gene,
        "sequence": seq,
        "length": len(seq),
        "ensembl_gene_id": ensg,
        "ensembl_transcript_id": enst,
        "domains": domains,
        "pfam_domains": pfam_domains,
        "uniprot_domains": up_domains,
        "functional_sites": functional_sites,
        "pdbs": pdbs,
        "function_summary": " ".join(func_texts),
    }


def assign_domain_for_position(pos: int, domains: list[dict[str, Any]]) -> str:
    for d in domains:
        if int(d["start"]) <= pos <= int(d["end"]):
            return str(d["name"])
    return "Unannotated / Linker"


# ---------------------------------------------------------------------------
# 2. AlphaFold Structure & AlphaMissense
# ---------------------------------------------------------------------------


def fetch_alphafold_and_alphamissense(
    uniprot_id: str,
    ref_dir: Path,
    *,
    fetch_structure: bool = True,
    fetch_am: bool = True,
) -> tuple[Path | None, pd.DataFrame]:
    """Download/cache AlphaFold v6 mmCIF and full 19xL AlphaMissense CSV from AlphaFold DB."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    meta_cache = ref_dir / f"AF-{uniprot_id}-metadata.json"
    if meta_cache.exists():
        entry = json.loads(meta_cache.read_text(encoding="utf-8"))
        if isinstance(entry, list):
            entry = entry[0]
    else:
        data = _get_json(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}")
        entry = data[0] if isinstance(data, list) else data
        meta_cache.write_text(json.dumps(entry, indent=2), encoding="utf-8")

    cif_path: Path | None = None
    if fetch_structure:
        # Prefer any pre-existing AF .cif in ref_dir
        existing = sorted(ref_dir.glob(f"AF-{uniprot_id}*.cif"))
        if existing:
            cif_path = existing[0]
        else:
            cif_url = entry.get("cifUrl")
            if cif_url:
                cif_path = ref_dir / Path(cif_url).name
                resp = _SESSION.get(cif_url, timeout=60)
                resp.raise_for_status()
                cif_path.write_bytes(resp.content)

    am_df = pd.DataFrame(columns=["variant", "am_pathogenicity", "am_class"])
    if fetch_am:
        am_cache = ref_dir / f"AF-{uniprot_id}-alphamissense.csv"
        if not am_cache.exists():
            am_url = entry.get("amAnnotationsUrl")
            if am_url:
                resp = _SESSION.get(am_url, timeout=60)
                resp.raise_for_status()
                am_cache.write_bytes(resp.content)
        if am_cache.exists():
            raw_am = pd.read_csv(am_cache)
            # Standard AFDB AlphaMissense CSV columns: protein_variant, am_pathogenicity, am_class
            vcol = "protein_variant" if "protein_variant" in raw_am.columns else raw_am.columns[0]
            pcol = "am_pathogenicity" if "am_pathogenicity" in raw_am.columns else raw_am.columns[1]
            ccol = "am_class" if "am_class" in raw_am.columns else raw_am.columns[2]
            am_df = pd.DataFrame(
                {
                    "variant": raw_am[vcol].astype(str).str.strip(),
                    "am_pathogenicity": pd.to_numeric(raw_am[pcol], errors="coerce"),
                    "am_class": raw_am[ccol].astype(str).str.strip(),
                }
            ).drop_duplicates(subset=["variant"])

    return cif_path, am_df


# ---------------------------------------------------------------------------
# 3. REVEL via MyVariant.info (dbNSFP hg38)
# ---------------------------------------------------------------------------


def fetch_revel_myvariant(
    gene: str,
    canonical_seq: str,
    ref_dir: Path,
    *,
    ensembl_transcript_id: str = "",
) -> pd.DataFrame:
    """Fetch/cache all SNV-accessible REVEL missense scores for a gene via MyVariant.info."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    cache_tsv = ref_dir / f"{gene}_revel_dbnsfp.tsv"
    if cache_tsv.exists():
        return pd.read_csv(cache_tsv, sep="\t")

    rows: list[dict[str, Any]] = []
    scroll_id: str | None = None
    base_url = "https://myvariant.info/v1/query"
    params: dict[str, Any] = {
        "q": f"dbnsfp.genename:{gene}",
        "fields": "dbnsfp.aa,dbnsfp.revel,dbnsfp.ensembl,dbnsfp.hgvsp",
        "size": 1000,
        "fetch_all": "true",
        "assembly": "hg38",
    }

    while True:
        if scroll_id:
            data = _get_json(base_url, params={"scroll_id": scroll_id})
        else:
            data = _get_json(base_url, params=params)
        hits = data.get("hits") or []
        if not hits:
            break
        for h in hits:
            dbn_raw = h.get("dbnsfp")
            dbn_list = dbn_raw if isinstance(dbn_raw, list) else ([dbn_raw] if isinstance(dbn_raw, dict) else [])
            for dbn in dbn_list:
                if not isinstance(dbn, dict):
                    continue
                revel_obj = dbn.get("revel")
                if isinstance(revel_obj, list):
                    revel_obj = revel_obj[0] if revel_obj and isinstance(revel_obj[0], dict) else {}
                rev_raw = revel_obj.get("score") if isinstance(revel_obj, dict) else None
                if rev_raw is None:
                    continue
                if isinstance(rev_raw, list):
                    vals = []
                    for x in rev_raw:
                        if x is not None and str(x) != ".":
                            try:
                                vals.append(float(x))
                            except (ValueError, TypeError):
                                pass
                    revel_score = float(np.max(vals)) if vals else float("nan")
                else:
                    try:
                        revel_score = float(rev_raw)
                    except (ValueError, TypeError):
                        continue
                if not np.isfinite(revel_score):
                    continue

                aa_raw = dbn.get("aa")
                aa_objs = aa_raw if isinstance(aa_raw, list) else ([aa_raw] if isinstance(aa_raw, dict) else [])
                ens_raw = dbn.get("ensembl")
                ens_obj = ens_raw[0] if (isinstance(ens_raw, list) and ens_raw and isinstance(ens_raw[0], dict)) else (ens_raw if isinstance(ens_raw, dict) else {})
                ens_tids = ens_obj.get("transcriptid")
                tid_list = ens_tids if isinstance(ens_tids, list) else [ens_tids]

                for aa_obj in aa_objs:
                    if not isinstance(aa_obj, dict):
                        continue
                    ref_aa = aa_obj.get("ref")
                    alt_aa = aa_obj.get("alt")
                    if isinstance(ref_aa, list):
                        ref_aa = ref_aa[0] if ref_aa else None
                    if isinstance(alt_aa, list):
                        alt_aa = alt_aa[0] if alt_aa else None
                    pos_raw = aa_obj.get("pos")
                    if not ref_aa or not alt_aa or ref_aa == alt_aa or alt_aa == "*":
                        continue

                    pos_list = pos_raw if isinstance(pos_raw, list) else [pos_raw]
                    chosen_pos: int | None = None
                    if ensembl_transcript_id and len(tid_list) == len(pos_list):
                        for tid, pval in zip(tid_list, pos_list):
                            if tid and str(tid).split(".")[0] == ensembl_transcript_id:
                                try:
                                    chosen_pos = int(pval)
                                    break
                                except (ValueError, TypeError):
                                    pass
                    if chosen_pos is None:
                        for pval in pos_list:
                            try:
                                pi = int(pval)
                            except (ValueError, TypeError):
                                continue
                            if 1 <= pi <= len(canonical_seq) and canonical_seq[pi - 1] == ref_aa:
                                chosen_pos = pi
                                break
                    if chosen_pos is None:
                        continue
                    if canonical_seq and (
                        chosen_pos < 1
                        or chosen_pos > len(canonical_seq)
                        or canonical_seq[chosen_pos - 1] != ref_aa
                    ):
                        continue

                    rows.append(
                        {
                            "variant": f"{ref_aa}{chosen_pos}{alt_aa}",
                            "revel_score": revel_score,
                            "genomic_id": h.get("_id", ""),
                        }
                    )
        scroll_id = data.get("_scroll_id")
        if not scroll_id:
            break

    revel_df = (
        pd.DataFrame(rows)
        .groupby("variant", as_index=False)
        .agg(revel_score=("revel_score", "max"), n_snvs_revel=("genomic_id", "nunique"))
        if rows
        else pd.DataFrame(columns=["variant", "revel_score", "n_snvs_revel"])
    )
    revel_df.to_csv(cache_tsv, sep="\t", index=False)
    return revel_df


# ---------------------------------------------------------------------------
# 4. gnomAD v4 (Variants + Gene Constraint + ClinVar fallback)
# ---------------------------------------------------------------------------

_GNOMAD_GENE_QUERY = """
query GeneVariants($geneSymbol: String!, $dataset: DatasetId!, $refGenome: ReferenceGenomeId!) {
  gene(gene_symbol: $geneSymbol, reference_genome: $refGenome) {
    gene_id
    symbol
    canonical_transcript_id
    mane_select_transcript {
      ensembl_id
    }
    gnomad_constraint {
      pLI
      oe_lof
      oe_lof_upper
      oe_mis
      mis_z
      oe_syn
      lof_z
    }
    variants(dataset: $dataset) {
      variant_id
      pos
      ref
      alt
      rsids
      hgvsp
      consequence
      exome {
        ac
        an
        ac_hom
      }
      genome {
        ac
        an
        ac_hom
      }
      in_silico_predictors {
        id
        value
      }
    }
    clinvar_variants {
      variant_id
      clinvar_variation_id
      clinical_significance
      gold_stars
      review_status
      hgvsp
      major_consequence
      in_gnomad
    }
  }
}
"""


def fetch_gnomad_gene_data(
    gene: str,
    canonical_seq: str,
    ref_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Fetch/cache gnomAD v4 gene constraint, population missense variants, and gnomAD-hosted ClinVar."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    raw_cache = ref_dir / f"{gene}_gnomad_v4.json"

    if raw_cache.exists():
        gdata = json.loads(raw_cache.read_text(encoding="utf-8"))
    else:
        resp = _post_json(
            "https://gnomad.broadinstitute.org/api",
            payload={
                "query": _GNOMAD_GENE_QUERY,
                "variables": {
                    "geneSymbol": gene,
                    "dataset": "gnomad_r4",
                    "refGenome": "GRCh38",
                },
            },
        )
        gdata = (resp.get("data") or {}).get("gene") or {}
        if not gdata:
            raise RuntimeError(f"gnomAD GraphQL query returned empty gene record for {gene}: {resp.get('errors')}")
        raw_cache.write_text(json.dumps(gdata, indent=2), encoding="utf-8")

    constraint = gdata.get("gnomad_constraint") or {}
    mane_tid = (gdata.get("mane_select_transcript") or {}).get("ensembl_id") or gdata.get(
        "canonical_transcript_id", ""
    )

    # Parse gnomAD population missense variants (strictly missense_variant consequence)
    gn_rows: list[dict[str, Any]] = []
    gnomad_spliceai_by_vid: dict[str, float] = {}
    for v in gdata.get("variants") or []:
        vid_str = str(v.get("variant_id") or "")
        for pred in v.get("in_silico_predictors") or []:
            if pred.get("id") == "spliceai_ds_max" and pred.get("value") not in (None, ""):
                try:
                    gnomad_spliceai_by_vid[vid_str] = float(pred["value"])
                except (ValueError, TypeError):
                    pass
        cons = str(v.get("consequence") or "").lower()
        if cons and "missense" not in cons:
            continue
        short = parse_hgvsp_to_short(v.get("hgvsp"))
        if not short:
            continue
        pos = int(short[1:-1])
        if canonical_seq and (pos < 1 or pos > len(canonical_seq) or canonical_seq[pos - 1] != short[0]):
            continue
        ex = v.get("exome") or {}
        ge = v.get("genome") or {}
        ac = int(ex.get("ac") or 0) + int(ge.get("ac") or 0)
        an = int(ex.get("an") or 0) + int(ge.get("an") or 0)
        hom = int(ex.get("ac_hom") or 0) + int(ge.get("ac_hom") or 0)
        af = (ac / an) if an > 0 else 0.0
        gn_rows.append(
            {
                "variant": short,
                "gnomad_ac": ac,
                "gnomad_an": an,
                "gnomad_af": af,
                "gnomad_hom": hom,
                "gnomad_variant_id": v.get("variant_id", ""),
            }
        )

    if gn_rows:
        gn_raw = pd.DataFrame(gn_rows)
        gnomad_df = (
            gn_raw.groupby("variant", as_index=False)
            .agg(
                gnomad_ac=("gnomad_ac", "sum"),
                gnomad_an=("gnomad_an", "max"),
                gnomad_af=("gnomad_af", "max"),
                gnomad_hom=("gnomad_hom", "sum"),
                gnomad_n_alleles=("gnomad_variant_id", "nunique"),
            )
        )
    else:
        gnomad_df = pd.DataFrame(
            columns=["variant", "gnomad_ac", "gnomad_an", "gnomad_af", "gnomad_hom", "gnomad_n_alleles"]
        )

    # Parse ClinVar variants embedded in gnomAD gene payload (strictly missense)
    cv_rows: list[dict[str, Any]] = []
    for cv in gdata.get("clinvar_variants") or []:
        mcons = str(cv.get("major_consequence") or "").lower()
        if mcons and "missense" not in mcons:
            continue
        short = parse_hgvsp_to_short(cv.get("hgvsp"))
        if not short:
            continue
        pos = int(short[1:-1])
        if canonical_seq and (pos < 1 or pos > len(canonical_seq) or canonical_seq[pos - 1] != short[0]):
            continue
        stars = int(cv.get("gold_stars") if cv.get("gold_stars") is not None else parse_clinvar_star_rating(cv.get("review_status")))
        csig = str(cv.get("clinical_significance") or "")
        cv_rows.append(
            {
                "variant": short,
                "clinvar_id": str(cv.get("clinvar_variation_id") or ""),
                "clinvar_genomic_id": str(cv.get("variant_id") or ""),
                "clinvar_sig_raw": csig,
                "clinvar_class": classify_clinvar_significance(csig),
                "clinvar_stars": stars,
                "clinvar_review_status": str(cv.get("review_status") or ""),
                "clinvar_spliceai_ds_max": gnomad_spliceai_by_vid.get(str(cv.get("variant_id") or ""), np.nan),
            }
        )

    cv_df = _deduplicate_clinvar_rows(cv_rows)
    meta = {
        "gene_id": gdata.get("gene_id", ""),
        "mane_transcript_id": mane_tid,
        "constraint": constraint,
    }
    return meta, gnomad_df, cv_df


def fetch_clinvar_ncbi(
    gene: str,
    canonical_seq: str,
    ref_dir: Path,
    *,
    skill_summary_json: Path | None = None,
) -> pd.DataFrame:
    """Fetch ClinVar missense variants from pre-fetched skill JSON or NCBI E-utilities."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    cache_tsv = ref_dir / f"{gene}_clinvar_ncbi.tsv"

    records: list[dict[str, Any]] = []
    if skill_summary_json and skill_summary_json.exists():
        records = json.loads(skill_summary_json.read_text(encoding="utf-8"))
    elif cache_tsv.exists():
        return pd.read_csv(cache_tsv, sep="\t")
    else:
        api_key = os.environ.get("NCBI_API_KEY", "")
        base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        s_params: dict[str, Any] = {
            "db": "clinvar",
            "term": f"{gene}[gene] AND \"missense variant\"[molecular_consequence]",
            "retmode": "json",
            "retmax": 5000,
        }
        if api_key:
            s_params["api_key"] = api_key
        s_data = _get_json(f"{base}/esearch.fcgi", params=s_params)
        id_list = (s_data.get("esearchresult") or {}).get("idlist") or []
        for i in range(0, len(id_list), 200):
            batch = id_list[i : i + 200]
            e_params: dict[str, Any] = {
                "db": "clinvar",
                "id": ",".join(batch),
                "retmode": "json",
            }
            if api_key:
                e_params["api_key"] = api_key
            e_data = _get_json(f"{base}/esummary.fcgi", params=e_params)
            res = e_data.get("result") or {}
            for uid in batch:
                item = res.get(str(uid))
                if not isinstance(item, dict):
                    continue
                germline = item.get("germline_classification") or {}
                csig = germline.get("description") or (item.get("clinical_significance") or {}).get("description", "")
                rstat = germline.get("review_status") or (item.get("clinical_significance") or {}).get("review_status", "")
                vset = item.get("variation_set") or []
                v0 = vset[0] if (isinstance(vset, list) and vset and isinstance(vset[0], dict)) else {}
                genomic_id = parse_spdi_to_grch38_vid(
                    v0.get("canonical_spdi"),
                    v0.get("variation_loc"),
                )
                records.append(
                    {
                        "variant_id": str(uid),
                        "genomic_id": genomic_id,
                        "title": item.get("title", ""),
                        "clinical_significance": csig,
                        "review_status": rstat,
                    }
                )
            time.sleep(0.35 if not api_key else 0.12)

    cv_rows: list[dict[str, Any]] = []
    for rec in records:
        title = str(rec.get("title") or "")
        short = parse_hgvsp_to_short(title)
        if not short:
            continue
        pos = int(short[1:-1])
        if canonical_seq and (pos < 1 or pos > len(canonical_seq) or canonical_seq[pos - 1] != short[0]):
            continue
        rstat = str(rec.get("review_status") or "")
        csig = str(rec.get("clinical_significance") or "")
        cv_rows.append(
            {
                "variant": short,
                "clinvar_id": str(rec.get("variant_id") or ""),
                "clinvar_genomic_id": str(rec.get("genomic_id") or ""),
                "clinvar_sig_raw": csig,
                "clinvar_class": classify_clinvar_significance(csig),
                "clinvar_stars": parse_clinvar_star_rating(rstat),
                "clinvar_review_status": rstat,
            }
        )
    df = _deduplicate_clinvar_rows(cv_rows)
    df.to_csv(cache_tsv, sep="\t", index=False)
    return df


def _deduplicate_clinvar_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    cols = [
        "variant",
        "clinvar_id",
        "clinvar_genomic_id",
        "clinvar_sig_raw",
        "clinvar_sig_exact",
        "clinvar_class",
        "clinvar_stars",
        "clinvar_review_status",
        "clinvar_spliceai_ds_max",
    ]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    if "clinvar_spliceai_ds_max" not in df.columns:
        df["clinvar_spliceai_ds_max"] = np.nan
    df["clinvar_sig_exact"] = [classify_clinvar_exact(s) for s in df["clinvar_sig_raw"]]
    # Re-parse stars cleanly when review_status is present (guards against stale cached tables)
    if "clinvar_review_status" in df.columns:
        df["clinvar_stars"] = [
            parse_clinvar_star_rating(rs) if (rs is not None and str(rs).strip() and str(rs).lower() != "nan") else int(st)
            for rs, st in zip(df["clinvar_review_status"], df["clinvar_stars"].fillna(0))
        ]
    # Priority when multiple nucleotide changes map to the same AA substitution:
    # highest stars first, then P/LP > B/LB > VUS > Conflicting > Other, then having genomic_id
    prio = {"P/LP": 4, "B/LB": 3, "VUS": 2, "Conflicting": 1, "Other": 0}
    df["_prio"] = df["clinvar_class"].map(prio).fillna(0)
    df["_has_gid"] = df["clinvar_genomic_id"].fillna("").astype(str).str.strip().ne("").astype(int)
    df["_has_sa"] = pd.to_numeric(df["clinvar_spliceai_ds_max"], errors="coerce").notna().astype(int)
    # Preserve best available genomic_id & spliceai per variant if winning row is missing them
    gid_fallback = (
        df[df["_has_gid"] == 1].groupby("variant")["clinvar_genomic_id"].first().to_dict()
    )
    sa_fallback = (
        df[df["_has_sa"] == 1].groupby("variant")["clinvar_spliceai_ds_max"].first().to_dict()
    )
    df = (
        df.sort_values(["clinvar_stars", "_prio", "_has_gid", "_has_sa"], ascending=[False, False, False, False])
        .drop_duplicates(subset=["variant"], keep="first")
        .drop(columns=["_prio", "_has_gid", "_has_sa"])
        .reset_index(drop=True)
    )
    df["clinvar_genomic_id"] = [
        str(g).strip() if (g is not None and str(g).strip() and str(g).lower() != "nan") else gid_fallback.get(v, "")
        for v, g in zip(df["variant"], df["clinvar_genomic_id"])
    ]
    df["clinvar_spliceai_ds_max"] = [
        s if pd.notna(s) else sa_fallback.get(v, np.nan)
        for v, s in zip(df["variant"], df["clinvar_spliceai_ds_max"])
    ]
    return df[cols]


def summarize_clinvar_inventory(
    cv_all: pd.DataFrame,
    scored_variants: set[str],
    *,
    min_stars: int = 1,
    max_spliceai: float = 0.20,
) -> dict[str, Any]:
    """Summarize total gene-wide missense ClinVar inventory across every filtering step."""
    cat_order = [
        "Pathogenic",
        "Pathogenic/Likely pathogenic",
        "Likely pathogenic",
        "VUS",
        "Conflicting",
        "Likely benign",
        "Benign/Likely benign",
        "Benign",
        "Other",
    ]
    if cv_all.empty:
        return {"min_stars": min_stars, "max_spliceai": max_spliceai, "rows": [], "totals": {}}

    df = cv_all.copy()
    if "clinvar_sig_exact" not in df.columns:
        df["clinvar_sig_exact"] = [classify_clinvar_exact(s) for s in df.get("clinvar_sig_raw", [])]
    stars = pd.to_numeric(df["clinvar_stars"], errors="coerce").fillna(0)
    sa = pd.to_numeric(df.get("clinvar_spliceai_ds_max"), errors="coerce")
    pass_star = stars >= min_stars
    pass_sa = pass_star & (sa.isna() | (sa <= max_spliceai))
    in_assay = pass_sa & df["variant"].astype(str).isin(scored_variants)

    rows = []
    for cat in cat_order:
        m = df["clinvar_sig_exact"] == cat
        n_tot = int(m.sum())
        if n_tot == 0:
            continue
        rows.append(
            {
                "category": cat,
                "total_clinvar_missense": n_tot,
                "ge_min_stars": int((m & pass_star).sum()),
                "pass_spliceai": int((m & pass_sa).sum()),
                "scored_in_assay": int((m & in_assay).sum()),
            }
        )
    totals = {
        "total_clinvar_missense": int(len(df)),
        "excluded_below_min_stars": int((~pass_star).sum()),
        "ge_min_stars": int(pass_star.sum()),
        "excluded_spliceai_gt_cutoff": int((pass_star & ~pass_sa).sum()),
        "pass_spliceai": int(pass_sa.sum()),
        "scored_in_assay": int(in_assay.sum()),
    }
    return {"min_stars": min_stars, "max_spliceai": max_spliceai, "rows": rows, "totals": totals}


def fetch_spliceai_vep(
    variant_ids: list[str],
    gene: str,
    ref_dir: Path,
) -> dict[str, float]:
    """Batch-fetch SpliceAI max delta score via Ensembl VEP REST API (?SpliceAI=1) and cache locally."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    cache_tsv = ref_dir / f"{gene}_spliceai.tsv"
    cached: dict[str, float] = {}
    if cache_tsv.exists():
        cdf = pd.read_csv(cache_tsv, sep="\t")
        for r in cdf.itertuples(index=False):
            if pd.notna(r.spliceai_ds_max):
                cached[str(r.variant_id)] = float(r.spliceai_ds_max)

    to_fetch = sorted({vid for vid in variant_ids if vid and "-" in vid and vid not in cached})
    if to_fetch:
        vep_url = "https://rest.ensembl.org/vep/human/region?SpliceAI=1"
        for i in range(0, len(to_fetch), 120):
            batch = to_fetch[i : i + 120]
            vep_strings = []
            vid_by_input: dict[str, str] = {}
            for vid in batch:
                parts = vid.split("-")
                if len(parts) != 4:
                    continue
                chrom, pos, ref, alt = parts
                v_str = f"{chrom} {pos} . {ref} {alt} . . ."
                vep_strings.append(v_str)
                vid_by_input[v_str] = vid
            if not vep_strings:
                continue
            try:
                resp = _SESSION.post(
                    vep_url,
                    json={"variants": vep_strings},
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                    timeout=60,
                )
                if resp.status_code == 429:
                    time.sleep(2.0)
                    resp = _SESSION.post(
                        vep_url,
                        json={"variants": vep_strings},
                        headers={"Content-Type": "application/json", "Accept": "application/json"},
                        timeout=60,
                    )
                resp.raise_for_status()
                items = resp.json()
            except Exception:
                continue
            for item in items:
                inp = str(item.get("input") or "")
                vid = vid_by_input.get(inp)
                if not vid:
                    continue
                ds_vals: list[float] = []
                for tc in item.get("transcript_consequences") or []:
                    sa = tc.get("spliceai")
                    if isinstance(sa, dict):
                        sym = str(sa.get("SYMBOL") or "").upper()
                        if sym and sym != gene.upper():
                            continue
                        for k in ("DS_AG", "DS_AL", "DS_DG", "DS_DL"):
                            if sa.get(k) is not None:
                                try:
                                    ds_vals.append(float(sa[k]))
                                except (ValueError, TypeError):
                                    pass
                if ds_vals:
                    cached[vid] = max(ds_vals)
            time.sleep(0.25)

        if cached:
            pd.DataFrame(
                [{"variant_id": k, "spliceai_ds_max": v} for k, v in sorted(cached.items())]
            ).to_csv(cache_tsv, sep="\t", index=False)

    return cached


def enumerate_cds_snv_coordinates(
    cds_seq: str,
    exons: list[dict[str, Any]],
    *,
    translation_start: int,
    translation_end: int,
    chrom: str,
    strand: int,
    canonical_seq: str,
) -> pd.DataFrame:
    """Deterministically enumerate all 1-bp GRCh38 SNVs encoding every AA change on a transcript.

    Handles both forward (+1) and reverse (-1) strand genes; VCF ref/alt alleles are always
    emitted on the GRCh38 forward (+) strand (1-based `chrom-pos-ref-alt`).
    """
    cols = ["variant", "grch38_snv_ids", "hgvs_c_snvs", "n_snv_alleles", "snv_accessible"]
    cds = cds_seq.strip().upper()
    if not cds or len(cds) % 3 != 0 or strand not in (1, -1):
        return pd.DataFrame(columns=cols)

    ordered = sorted(exons, key=lambda e: int(e["start"]), reverse=(strand == -1))
    cds_gpos: list[int] = []
    for ex in ordered:
        es = max(int(ex["start"]), int(translation_start))
        ee = min(int(ex["end"]), int(translation_end))
        if es > ee:
            continue
        if strand == 1:
            cds_gpos.extend(range(es, ee + 1))
        else:
            cds_gpos.extend(range(ee, es - 1, -1))

    if len(cds_gpos) != len(cds):
        return pd.DataFrame(columns=cols)

    aa_chars: list[str] = []
    for i in range(0, len(cds), 3):
        aa = _CODON_TABLE.get(cds[i : i + 3], "X")
        if i == len(cds) - 3 and aa == "*":
            break
        aa_chars.append(aa)
    translated = "".join(aa_chars)
    if canonical_seq and translated != canonical_seq:
        return pd.DataFrame(columns=cols)

    chrom_clean = str(chrom).replace("chr", "").strip()
    by_var: dict[str, list[tuple[str, str]]] = {}
    n_aa = len(translated)
    for pos in range(1, n_aa + 1):
        wt_aa = translated[pos - 1]
        c0 = 3 * (pos - 1)
        codon = cds[c0 : c0 + 3]
        for j in range(3):
            ref_c = codon[j]
            if ref_c not in _DNA_COMP:
                continue
            cds_1based = c0 + j + 1
            gpos = cds_gpos[c0 + j]
            for alt_c in ("A", "C", "G", "T"):
                if alt_c == ref_c:
                    continue
                mut_codon = codon[:j] + alt_c + codon[j + 1 :]
                mut_aa = _CODON_TABLE.get(mut_codon)
                if not mut_aa:
                    continue
                var_key = f"{wt_aa}{pos}{mut_aa}"
                if strand == 1:
                    ref_g, alt_g = ref_c, alt_c
                else:
                    ref_g, alt_g = _DNA_COMP[ref_c], _DNA_COMP[alt_c]
                gvid = f"{chrom_clean}-{gpos}-{ref_g}-{alt_g}"
                hgvs_c = f"c.{cds_1based}{ref_c}>{alt_c}"
                by_var.setdefault(var_key, []).append((gvid, hgvs_c))

    rows = []
    for var_key, pairs in by_var.items():
        pairs_sorted = sorted(set(pairs), key=lambda t: t[0])
        rows.append(
            {
                "variant": var_key,
                "grch38_snv_ids": ";".join(p[0] for p in pairs_sorted),
                "hgvs_c_snvs": ";".join(p[1] for p in pairs_sorted),
                "n_snv_alleles": len(pairs_sorted),
                "snv_accessible": True,
            }
        )
    return pd.DataFrame(rows, columns=cols)


def _translate_cds_to_protein(cds_seq: str) -> str:
    """Translate a coding DNA sequence (5'->3') into 1-letter amino acids (stripping terminal stop)."""
    cds = (cds_seq or "").upper().replace("U", "T")
    aa_chars: list[str] = []
    for i in range(0, len(cds) - 2, 3):
        aa = _CODON_TABLE.get(cds[i : i + 3], "X")
        if aa == "*":
            break
        aa_chars.append(aa)
    return "".join(aa_chars)


def check_construct_vs_mane_select(
    df: pd.DataFrame,
    *,
    mane_protein_seq: str = "",
    canonical_seq: str = "",
    genomic_meta: dict[str, Any] | None = None,
    mane_cds_seq: str = "",
) -> dict[str, Any]:
    """Compare library observed WT amino acids at every assayed position against MANE Select.

    Detects plasmid background polymorphisms (e.g., ETV6 D311E), systemic numbering/isoform
    offsets, and out-of-bounds residue coordinates.
    """
    gm = genomic_meta or {}
    ref_seq = (mane_protein_seq or canonical_seq or "").strip().upper()
    ref_source = (
        "MANE_Select"
        if (mane_protein_seq and gm.get("is_mane_select"))
        else ("Ensembl_canonical" if mane_protein_seq else "UniProt_canonical")
    )
    enst = str(gm.get("ensembl_transcript_id") or "")
    refseq_tx = str(gm.get("refseq_transcript_id") or "")
    cds = (mane_cds_seq or str(gm.get("mane_cds_seq") or "")).upper()

    if not ref_seq or df.empty or "position" not in df.columns or "wt_aa" not in df.columns:
        return {
            "status": "SKIPPED",
            "severity": "SKIPPED",
            "reference_source": ref_source,
            "ensembl_transcript_id": enst,
            "refseq_transcript_id": refseq_tx,
            "reference_length": len(ref_seq),
            "uniprot_matches_mane": bool(mane_protein_seq and canonical_seq and mane_protein_seq == canonical_seq)
            if (mane_protein_seq and canonical_seq)
            else None,
            "n_positions_checked": 0,
            "n_positions_matched": 0,
            "n_mismatches": 0,
            "n_variants_affected": 0,
            "n_out_of_bounds": 0,
            "mismatch_labels": [],
            "mismatches": [],
            "out_of_bounds_positions": [],
        }

    score_col = "score_clean" if "score_clean" in df.columns else ("score" if "score" in df.columns else None)
    single_cats = {"missense", "synonymous", "nonsense", "3nt deletion"}
    if "variant_category" in df.columns:
        sub = df[df["variant_category"].astype(str).isin(single_cats)].copy()
    else:
        sub = df.copy()
    sub["_pos_num"] = pd.to_numeric(sub["position"], errors="coerce")
    sub = sub.dropna(subset=["_pos_num", "wt_aa"]).copy()

    n_checked = 0
    n_matched = 0
    n_var_affected = 0
    mismatches: list[dict[str, Any]] = []
    out_of_bounds: list[int] = []

    for pos_val, grp in sub.groupby("_pos_num", sort=True):
        pos = int(pos_val)
        if pos < 1 or pos > len(ref_seq):
            out_of_bounds.append(pos)
            n_var_affected += int(len(grp))
            continue
        obs_series = grp["wt_aa"].astype(str).str.strip().str.upper()
        obs_series = obs_series[obs_series.isin(AA1_TO_3.keys())]
        if obs_series.empty:
            continue
        n_checked += 1
        obs_wt = str(obs_series.mode().iloc[0])
        mane_aa = ref_seq[pos - 1]
        if obs_wt == mane_aa:
            n_matched += 1
        else:
            n_aff = int(len(grp))
            n_var_affected += n_aff
            mane_codon = cds[(pos - 1) * 3 : pos * 3] if len(cds) >= pos * 3 else ""
            rev_var = f"{obs_wt}{pos}{mane_aa}"
            syn_var = f"{obs_wt}{pos}{obs_wt}"
            rev_score: float | None = None
            syn_score: float | None = None
            if score_col and "variant" in grp.columns:
                r_rows = grp.loc[grp["variant"].astype(str) == rev_var, score_col].dropna()
                if len(r_rows):
                    rev_score = round(float(r_rows.iloc[0]), 4)
                s_rows = grp.loc[grp["variant"].astype(str) == syn_var, score_col].dropna()
                if len(s_rows):
                    syn_score = round(float(s_rows.iloc[0]), 4)
            mismatches.append(
                {
                    "position": pos,
                    "mane_aa": mane_aa,
                    "mane_codon": mane_codon,
                    "library_wt_aa": obs_wt,
                    "label": f"{mane_aa}{pos}{obs_wt}",
                    "n_variants_affected": n_aff,
                    "reversion_variant": rev_var,
                    "reversion_score_clean": rev_score,
                    "synonymous_score_clean": syn_score,
                }
            )

    if not mismatches and not out_of_bounds:
        status, severity = "PASS", "PASS"
    elif len(mismatches) >= 5 or len(out_of_bounds) > 0:
        status, severity = "MISMATCH", "SYSTEMIC_SHIFT"
    else:
        status, severity = "MISMATCH", "CONSTRUCT_MISMATCH"

    return {
        "status": status,
        "severity": severity,
        "reference_source": ref_source,
        "ensembl_transcript_id": enst,
        "refseq_transcript_id": refseq_tx,
        "reference_length": len(ref_seq),
        "uniprot_matches_mane": bool(mane_protein_seq == canonical_seq)
        if (mane_protein_seq and canonical_seq)
        else None,
        "n_positions_checked": n_checked,
        "n_positions_matched": n_matched,
        "n_mismatches": len(mismatches),
        "n_variants_affected": n_var_affected,
        "n_out_of_bounds": len(out_of_bounds),
        "mismatch_labels": [m["label"] for m in mismatches],
        "mismatches": mismatches,
        "out_of_bounds_positions": out_of_bounds[:25],
    }


def fetch_mane_snv_map(
    gene: str,
    ensembl_transcript_id: str,
    canonical_seq: str,
    ref_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fetch Ensembl MANE Select / canonical transcript CDS + exons (GRCh38) and enumerate all 1-bp SNVs."""
    cols = ["variant", "grch38_snv_ids", "hgvs_c_snvs", "n_snv_alleles", "snv_accessible"]
    ref_dir.mkdir(parents=True, exist_ok=True)
    cache_tsv = ref_dir / f"{gene}_mane_snv_map.tsv"
    meta_json = ref_dir / f"{gene}_ensembl_transcript.json"

    if cache_tsv.exists() and meta_json.exists():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        # Backfill MANE metadata seamlessly if cache was created before mane_protein_seq was stored
        if "mane_protein_seq" in meta and "refseq_transcript_id" in meta:
            return meta, pd.read_csv(cache_tsv, sep="\t")

    def _try_transcript(
        cand_tid: str,
        *,
        mane_refseq: str = "",
        is_mane_select: bool = False,
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        tx_data = _get_json(
            f"https://rest.ensembl.org/lookup/id/{cand_tid}",
            params={"expand": 1, "mane": 1, "content-type": "application/json"},
        )
        seq_data = _get_json(
            f"https://rest.ensembl.org/sequence/id/{cand_tid}",
            params={"type": "cds", "content-type": "application/json"},
        )
        cds_seq = str(seq_data.get("seq") or "")
        mane_prot = _translate_cds_to_protein(cds_seq)
        transl = tx_data.get("Translation") or {}
        exons = tx_data.get("Exon") or []
        chrom = str(tx_data.get("seq_region_name") or "")
        strand = int(tx_data.get("strand") or 1)
        t_start = int(transl.get("start") or 0)
        t_end = int(transl.get("end") or 0)

        for m_item in tx_data.get("MANE") or []:
            if str(m_item.get("type") or "") == "MANE_Select":
                is_mane_select = True
                mane_refseq = str(m_item.get("refseq_match") or mane_refseq)
                break

        df_out = enumerate_cds_snv_coordinates(
            cds_seq,
            exons,
            translation_start=t_start,
            translation_end=t_end,
            chrom=chrom,
            strand=strand,
            canonical_seq=canonical_seq,
        )
        m_out = {
            "ensembl_transcript_id": cand_tid,
            "refseq_transcript_id": mane_refseq,
            "is_mane_select": bool(is_mane_select),
            "assembly": "GRCh38",
            "chrom": chrom,
            "strand": strand,
            "translation_start": t_start,
            "translation_end": t_end,
            "n_exons": len(exons),
            "cds_length_nt": len(cds_seq),
            "mane_protein_seq": mane_prot,
            "mane_cds_seq": cds_seq,
            "n_variants_snv_accessible": int(len(df_out)),
        }
        return m_out, df_out

    tried: set[str] = set()
    meta: dict[str, Any] = {}
    snv_df = pd.DataFrame(columns=cols)

    # First resolve the official MANE Select transcript for this gene from Ensembl when possible
    sym_transcripts: list[dict[str, Any]] = []
    if gene:
        try:
            sym_data = _get_json(
                f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{gene}",
                params={"expand": 1, "mane": 1, "content-type": "application/json"},
            )
            sym_transcripts = [
                tr
                for tr in (sym_data.get("Transcript") or [])
                if tr.get("biotype") == "protein_coding" and tr.get("id")
            ]
        except Exception:
            sym_transcripts = []

    def _mane_info(tr: dict[str, Any]) -> tuple[bool, str]:
        for m_item in tr.get("MANE") or []:
            if str(m_item.get("type") or "") == "MANE_Select":
                return True, str(m_item.get("refseq_match") or "")
        return False, ""

    # Prioritize: (1) MANE Select, (2) Ensembl canonical, (3) user/UniProt supplied transcript, (4) longest coding
    ordered_cands: list[tuple[str, str, bool]] = []
    sym_transcripts.sort(
        key=lambda tr: (
            0 if _mane_info(tr)[0] else 1,
            0 if tr.get("is_canonical") == 1 else 1,
            -int(tr.get("length") or 0),
        )
    )
    for tr in sym_transcripts:
        is_ms, refseq_m = _mane_info(tr)
        ordered_cands.append((str(tr["id"]).split(".")[0], refseq_m, is_ms))

    init_tid = (ensembl_transcript_id or "").split(".")[0].strip()
    if init_tid and all(c[0] != init_tid for c in ordered_cands):
        ordered_cands.insert(0 if not sym_transcripts else 1, (init_tid, "", False))

    for cand_tid, refseq_m, is_ms in ordered_cands:
        if cand_tid in tried:
            continue
        tried.add(cand_tid)
        try:
            m_cand, df_cand = _try_transcript(cand_tid, mane_refseq=refseq_m, is_mane_select=is_ms)
        except Exception:
            continue
        if not df_cand.empty:
            meta, snv_df = m_cand, df_cand
            break
        if not meta:
            meta, snv_df = m_cand, df_cand

    if not meta:
        return {}, pd.DataFrame(columns=cols)
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    snv_df.to_csv(cache_tsv, sep="\t", index=False)
    return meta, snv_df


def fetch_canonical_pdbs(
    canonical_pdbs: list[dict[str, Any]],
    ref_dir: Path,
) -> list[dict[str, Any]]:
    """Download/cache requested experimental PDB structures from RCSB PDB."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    for item in canonical_pdbs or []:
        pid = str(item.get("pdb_id") or "").upper().strip()
        if not pid:
            continue
        pdb_file = ref_dir / f"{pid}.pdb"
        if not pdb_file.exists():
            try:
                resp = _SESSION.get(f"https://files.rcsb.org/download/{pid}.pdb", timeout=45)
                resp.raise_for_status()
                pdb_file.write_bytes(resp.content)
            except Exception:
                continue
        entry = dict(item)
        entry["pdb_id"] = pid
        entry["pdb_path"] = str(pdb_file)
        out.append(entry)
    return out


# ---------------------------------------------------------------------------
# 5. Summary Statistics: ClinVar + OddsPath, gnomAD, VEP Discordance
# ---------------------------------------------------------------------------


def classify_oddspath_evidence(val: float | None, *, benign: bool = False) -> str:
    """Map Brnich et al. (2019) OddsPath value to ACMG/AMP PS3 or BS3 evidence strength."""
    if val is None or not np.isfinite(val):
        return "N/A"
    if benign:
        if val < 0.053:
            return "BS3_Strong"
        if val < 0.23:
            return "BS3_Moderate"
        if val < 0.48:
            return "BS3_Supporting"
        return "Indeterminate"
    if val > 18.7:
        return "PS3_Strong"
    if val > 4.3:
        return "PS3_Moderate"
    if val > 2.08:
        return "PS3_Supporting"
    return "Indeterminate"


def _calc_oddspath_for_tail(
    plp: pd.Series,
    blb: pd.Series,
    *,
    cutoff: float | None,
    tail: str,
) -> dict[str, Any]:
    """Compute Brnich et al. (2019) OddsPath for both Abnormal (PS3) and Normal (BS3) at a given tail cutoff."""
    if cutoff is None or len(plp) < 1 or len(blb) < 1:
        return {
            "cutoff": cutoff,
            "n_plp_abn": 0,
            "n_blb_abn": 0,
            "n_plp_norm": int(len(plp)),
            "n_blb_norm": int(len(blb)),
            "sensitivity": None,
            "specificity": None,
            "oddspath_ps3": None,
            "ps3_strength": "N/A",
            "oddspath_bs3": None,
            "bs3_strength": "N/A",
        }
    plp_abn = int((plp > cutoff).sum()) if tail == "high" else int((plp < cutoff).sum())
    blb_abn = int((blb > cutoff).sum()) if tail == "high" else int((blb < cutoff).sum())
    plp_norm = len(plp) - plp_abn
    blb_norm = len(blb) - blb_abn
    sens = round(plp_abn / len(plp), 4)
    spec = round(blb_norm / len(blb), 4)
    n_tot = len(plp) + len(blb)
    p1 = len(plp) / n_tot

    op_ps3: float | None = None
    n_abn = plp_abn + blb_abn
    if n_abn > 0:
        if blb_abn == 0:
            p2_abn = plp_abn / (n_abn + 1)
        elif plp_abn == 0:
            p2_abn = 1.0 / (n_abn + 1)
        else:
            p2_abn = plp_abn / n_abn
        if 0 < p2_abn < 1:
            op_ps3 = round((p2_abn * (1.0 - p1)) / ((1.0 - p2_abn) * p1), 3)

    op_bs3: float | None = None
    n_norm = plp_norm + blb_norm
    if n_norm > 0:
        if plp_norm == 0:
            p2_norm = 1.0 / (n_norm + 1)
        elif blb_norm == 0:
            p2_norm = plp_norm / (n_norm + 1)
        else:
            p2_norm = plp_norm / n_norm
        if 0 < p2_norm < 1:
            op_bs3 = round((p2_norm * (1.0 - p1)) / ((1.0 - p2_norm) * p1), 3)

    return {
        "cutoff": round(float(cutoff), 4),
        "n_plp_abn": plp_abn,
        "n_blb_abn": blb_abn,
        "n_plp_norm": plp_norm,
        "n_blb_norm": blb_norm,
        "sensitivity": sens,
        "specificity": spec,
        "oddspath_ps3": op_ps3,
        "ps3_strength": classify_oddspath_evidence(op_ps3, benign=False),
        "oddspath_bs3": op_bs3,
        "bs3_strength": classify_oddspath_evidence(op_bs3, benign=True),
    }


def compute_clinvar_metrics(
    df: pd.DataFrame,
    *,
    score_col: str = "score_clean",
    min_stars: int = 1,
    max_spliceai: float = 0.20,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
) -> dict[str, Any]:
    """Compute ClinVar missense P/LP vs B/LB separation (excluding SpliceAI > max_spliceai), AUROC & OddsPath."""
    mis = df[df["variant_category"] == "missense"].copy()
    if "clinvar_spliceai_ds_max" in mis.columns:
        sa_vals = pd.to_numeric(mis["clinvar_spliceai_ds_max"], errors="coerce")
    else:
        sa_vals = pd.Series(np.nan, index=mis.index, dtype=float)
    is_splice = sa_vals.notna() & (sa_vals > max_spliceai)

    # Audit SpliceAI-excluded clinical variants at primary star threshold
    sub_all_hi = mis[mis["clinvar_stars"].fillna(-1) >= min_stars]
    excl_hi = sub_all_hi[is_splice.loc[sub_all_hi.index]]
    excluded_splice_list = [
        {
            "variant": str(r.variant),
            "clinvar_class": str(r.clinvar_class),
            "clinvar_sig_exact": str(getattr(r, "clinvar_sig_exact", r.clinvar_class)),
            "clinvar_stars": int(r.clinvar_stars),
            "spliceai_ds_max": round(float(r.clinvar_spliceai_ds_max), 3),
            "score": round(float(getattr(r, score_col)), 3) if pd.notna(getattr(r, score_col)) else None,
        }
        for r in excl_hi.itertuples(index=False)
    ]

    sub = mis[(mis["clinvar_stars"].fillna(-1) >= min_stars) & (~is_splice)]

    plp = sub.loc[sub["clinvar_class"] == "P/LP", score_col].dropna()
    blb = sub.loc[sub["clinvar_class"] == "B/LB", score_col].dropna()
    vus = sub.loc[sub["clinvar_class"] == "VUS", score_col].dropna()
    conf = sub.loc[sub["clinvar_class"] == "Conflicting", score_col].dropna()

    # Secondary >=2* summary for high-confidence comparison
    sub2 = mis[(mis["clinvar_stars"].fillna(-1) >= 2) & (~is_splice)]
    plp2 = sub2.loc[sub2["clinvar_class"] == "P/LP", score_col].dropna()
    blb2 = sub2.loc[sub2["clinvar_class"] == "B/LB", score_col].dropna()
    counts_2star = {
        k: int((sub2["clinvar_class"] == k).sum()) for k in ("P/LP", "B/LB", "VUS", "Conflicting")
    }

    # Keep >=1* summary dictionary too for backwards compatibility
    sub1 = mis[(mis["clinvar_stars"].fillna(-1) >= 1) & (~is_splice)]
    plp1 = sub1.loc[sub1["clinvar_class"] == "P/LP", score_col].dropna()
    blb1 = sub1.loc[sub1["clinvar_class"] == "B/LB", score_col].dropna()
    counts_1star = {
        k: int((sub1["clinvar_class"] == k).sum()) for k in ("P/LP", "B/LB", "VUS", "Conflicting")
    }

    syn = df.loc[df["variant_category"] == "synonymous", score_col].dropna()
    syn_med = float(syn.median()) if len(syn) else 1.0

    def _auroc_pair(pos_vals: pd.Series, neg_vals: pd.Series) -> tuple[float | None, float | None, float | None, float | None]:
        if len(pos_vals) < 2 or len(neg_vals) < 2:
            return None, None, None, None
        y_true = np.concatenate([np.ones(len(pos_vals)), np.zeros(len(neg_vals))])
        raw = np.concatenate([pos_vals.to_numpy(dtype=float), neg_vals.to_numpy(dtype=float)])
        auc_low = round(float(roc_auc_score(y_true, -raw)), 4)
        auc_high = round(float(roc_auc_score(y_true, raw)), 4)
        auc_abs = round(float(roc_auc_score(y_true, np.abs(raw - syn_med))), 4)
        _, pval = stats.mannwhitneyu(pos_vals, neg_vals, alternative="two-sided")
        return auc_low, auc_high, auc_abs, float(pval)

    auc_low, auc_high, auc_abs, mwu_p = _auroc_pair(plp, blb)
    auc_syn_low, auc_syn_high, auc_syn_abs, _ = _auroc_pair(plp, syn)
    auc1_low, auc1_high, auc1_abs, mwu1_p = _auroc_pair(plp1, blb1)
    auc2_low, auc2_high, auc2_abs, mwu2_p = _auroc_pair(plp2, blb2)

    # Determine dominant direction (low vs high vs two-sided) from P/LP median relative to synonymous median
    direction = "low"
    if len(plp) >= 2 and float(plp.median()) > syn_med + 0.15:
        direction = "high"
    elif len(plp) == 0 and len(plp1) >= 2 and float(plp1.median()) > syn_med + 0.15:
        direction = "high"

    primary_auroc = (
        (auc_high if direction == "high" else auc_low)
        if auc_low is not None
        else None
    )
    primary_auroc_vs_syn = (
        (auc_syn_high if direction == "high" else auc_syn_low)
        if auc_syn_low is not None
        else None
    )

    def _is_abn(vals: pd.Series) -> pd.Series:
        if direction == "high" and high_cutoff is not None:
            return vals > high_cutoff
        if low_cutoff is not None and high_cutoff is not None:
            return vals < low_cutoff
        if low_cutoff is not None:
            return vals < low_cutoff
        return pd.Series(False, index=vals.index)

    def _is_abn_either(vals: pd.Series) -> pd.Series:
        m = pd.Series(False, index=vals.index)
        if low_cutoff is not None:
            m |= vals < low_cutoff
        if high_cutoff is not None:
            m |= vals > high_cutoff
        return m

    op_low = _calc_oddspath_for_tail(plp, blb, cutoff=low_cutoff, tail="low")
    op_high = _calc_oddspath_for_tail(plp, blb, cutoff=high_cutoff, tail="high")
    op_primary = op_high if (direction == "high" and high_cutoff is not None) else op_low

    oddspath_path = op_primary["oddspath_ps3"]
    oddspath_benign = op_primary["oddspath_bs3"]
    sens = op_primary["sensitivity"]
    spec = op_primary["specificity"]

    vus_low_frac = (
        round(float((vus < low_cutoff).mean()), 4)
        if (low_cutoff is not None and len(vus) > 0)
        else None
    )
    vus_high_frac = (
        round(float((vus > high_cutoff).mean()), 4)
        if (high_cutoff is not None and len(vus) > 0)
        else None
    )
    vus_abn_either_frac = (
        round(float(_is_abn_either(vus).mean()), 4)
        if ((low_cutoff is not None or high_cutoff is not None) and len(vus) > 0)
        else None
    )

    return {
        "min_stars": min_stars,
        "max_spliceai_cutoff": max_spliceai,
        "n_excluded_spliceai": int(len(excluded_splice_list)),
        "excluded_spliceai_variants": excluded_splice_list,
        "effect_direction": direction,
        "n_plp": int(len(plp)),
        "n_blb": int(len(blb)),
        "n_vus": int(len(vus)),
        "n_conflicting": int(len(conf)),
        "plp_median": round(float(plp.median()), 4) if len(plp) else None,
        "blb_median": round(float(blb.median()), 4) if len(blb) else None,
        "vus_median": round(float(vus.median()), 4) if len(vus) else None,
        "auroc_plp_vs_blb": primary_auroc,
        "auroc_plp_vs_blb_low": auc_low,
        "auroc_plp_vs_blb_high": auc_high,
        "auroc_plp_vs_blb_twosided": auc_abs,
        "auroc_plp_vs_syn": primary_auroc_vs_syn,
        "mwu_p_plp_vs_blb": mwu_p,
        "sensitivity_at_syn_cutoff": sens,
        "specificity_at_syn_cutoff": spec,
        "oddspath_pathogenic": oddspath_path,
        "oddspath_ps3_strength": op_primary["ps3_strength"],
        "oddspath_benign": oddspath_benign,
        "oddspath_bs3_strength": op_primary["bs3_strength"],
        "oddspath_by_direction": {
            "low_tail": op_low,
            "high_tail": op_high,
            "primary_tail": "high" if (direction == "high" and high_cutoff is not None) else "low",
        },
        "vus_low_fraction": vus_low_frac,
        "vus_high_fraction": vus_high_frac,
        "vus_abnormal_fraction": vus_abn_either_frac,
        "counts_ge_1star": counts_1star,
        "ge_1star_auroc_plp_vs_blb": (auc1_high if direction == "high" else auc1_low) if auc1_low is not None else None,
        "ge_1star_mwu_p": mwu1_p,
        "ge_1star_plp_median": round(float(plp1.median()), 4) if len(plp1) else None,
        "ge_1star_blb_median": round(float(blb1.median()), 4) if len(blb1) else None,
        "counts_ge_2star": counts_2star,
        "ge_2star_auroc_plp_vs_blb": (auc2_high if direction == "high" else auc2_low) if auc2_low is not None else None,
        "ge_2star_mwu_p": mwu2_p,
        "ge_2star_plp_median": round(float(plp2.median()), 4) if len(plp2) else None,
        "ge_2star_blb_median": round(float(blb2.median()), 4) if len(blb2) else None,
    }


def compute_gnomad_metrics(
    df: pd.DataFrame,
    constraint: dict[str, Any],
    *,
    score_col: str = "score_clean",
    low_cutoff: float | None = None,
) -> dict[str, Any]:
    """Summarize gnomAD allele frequency tiers, constraint, and DMS score correlation."""
    mis = df[df["variant_category"] == "missense"].copy()
    af = pd.to_numeric(mis.get("gnomad_af"), errors="coerce").fillna(0.0)
    obs = mis[af > 0].copy()
    unobs = mis[af <= 0].copy()

    def _af_tier(val: float) -> str:
        if val <= 0:
            return "Absent"
        if val < 1e-5:
            return "Ultra-rare (<1e-5)"
        if val < 1e-4:
            return "Rare (1e-5–1e-4)"
        if val < 1e-3:
            return "Low-freq (1e-4–1e-3)"
        return "Common (>=1e-3)"

    tiers = [_af_tier(v) for v in af]
    mis["_af_tier"] = tiers
    tier_summary: list[dict[str, Any]] = []
    for tname in [
        "Absent",
        "Ultra-rare (<1e-5)",
        "Rare (1e-5–1e-4)",
        "Low-freq (1e-4–1e-3)",
        "Common (>=1e-3)",
    ]:
        vals = mis.loc[mis["_af_tier"] == tname, score_col].dropna()
        if len(vals):
            tier_summary.append(
                {
                    "tier": tname,
                    "n": int(len(vals)),
                    "median_score": round(float(vals.median()), 4),
                    "frac_low": round(float((vals < low_cutoff).mean()), 4)
                    if low_cutoff is not None
                    else None,
                }
            )

    spearman_af: float | None = None
    spearman_p: float | None = None
    if len(obs) >= 10:
        rho, pval = stats.spearmanr(
            np.log10(pd.to_numeric(obs["gnomad_af"], errors="coerce")),
            pd.to_numeric(obs[score_col], errors="coerce"),
        )
        if np.isfinite(rho):
            spearman_af = round(float(rho), 4)
            spearman_p = float(pval)

    mwu_obs_unobs_p: float | None = None
    if len(obs) >= 5 and len(unobs) >= 5:
        _, pval = stats.mannwhitneyu(
            obs[score_col].dropna(), unobs[score_col].dropna(), alternative="two-sided"
        )
        mwu_obs_unobs_p = float(pval)

    return {
        "constraint": constraint,
        "n_missense_scored": int(len(mis)),
        "n_observed_in_gnomad": int(len(obs)),
        "frac_observed_in_gnomad": round(len(obs) / max(len(mis), 1), 4),
        "observed_median_score": round(float(obs[score_col].median()), 4) if len(obs) else None,
        "absent_median_score": round(float(unobs[score_col].median()), 4) if len(unobs) else None,
        "mwu_p_observed_vs_absent": mwu_obs_unobs_p,
        "spearman_score_vs_log10_af": spearman_af,
        "spearman_p": spearman_p,
        "tier_summary": tier_summary,
    }


def compute_vep_metrics(
    df: pd.DataFrame,
    *,
    score_col: str = "score_clean",
    low_cutoff: float | None = None,
) -> dict[str, Any]:
    """Compute AlphaMissense & REVEL correlations and abundance-vs-pathogenicity discordance quadrants."""
    mis = df[df["variant_category"] == "missense"].copy()
    cut = low_cutoff if low_cutoff is not None else 0.75

    def _corr_block(col: str, path_thresh: float, ben_thresh: float) -> dict[str, Any]:
        sub = mis[[score_col, col, "position", "wt_aa", "variant", "domain"]].dropna(
            subset=[score_col, col]
        )
        if len(sub) < 10:
            return {"n": int(len(sub))}
        x = sub[score_col].to_numpy(dtype=float)
        y = sub[col].to_numpy(dtype=float)
        r_val, r_p = stats.pearsonr(x, y)
        rho_val, rho_p = stats.spearmanr(x, y)

        is_low = x < cut
        is_path = y >= path_thresh
        is_ben = y <= ben_thresh

        q_conc_lof = int((is_low & is_path).sum())
        q_disc_nondestab = int((~is_low & is_path).sum())
        q_conc_ben = int((~is_low & is_ben).sum())
        q_disc_destab_only = int((is_low & is_ben).sum())

        # Per-domain Spearman
        dom_corrs: dict[str, dict[str, Any]] = {}
        if "domain" in sub.columns:
            for dom, grp in sub.groupby("domain"):
                if len(grp) >= 15:
                    dr, _ = stats.spearmanr(grp[score_col], grp[col])
                    dom_corrs[str(dom)] = {"n": int(len(grp)), "spearman_rho": round(float(dr), 4)}

        # Top discordant residues: predicted pathogenic (high VEP) yet WT-like abundance
        disc_sub = sub.loc[~is_low & is_path]
        top_disc_pos: list[dict[str, Any]] = []
        if not disc_sub.empty:
            grp_p = (
                disc_sub.groupby(["position", "wt_aa", "domain"], as_index=False)
                .agg(
                    n_discordant=("variant", "count"),
                    mean_score=(score_col, "mean"),
                    mean_vep=(col, "mean"),
                )
                .sort_values(["n_discordant", "mean_vep"], ascending=[False, False])
                .head(12)
            )
            for r in grp_p.itertuples(index=False):
                top_disc_pos.append(
                    {
                        "residue": f"{r.wt_aa}{int(r.position)}",
                        "position": int(r.position),
                        "domain": str(r.domain),
                        "n_discordant": int(r.n_discordant),
                        "mean_score": round(float(r.mean_score), 3),
                        "mean_vep": round(float(r.mean_vep), 3),
                    }
                )

        return {
            "n": int(len(sub)),
            "pearson_r": round(float(r_val), 4),
            "pearson_p": float(r_p),
            "spearman_rho": round(float(rho_val), 4),
            "spearman_p": float(rho_p),
            "pathogenic_threshold": path_thresh,
            "benign_threshold": ben_thresh,
            "quadrants": {
                "concordant_lof_destabilizing": q_conc_lof,
                "discordant_pred_pathogenic_wt_abundance": q_disc_nondestab,
                "concordant_benign": q_conc_ben,
                "discordant_low_abundance_pred_benign": q_disc_destab_only,
            },
            "domain_spearman": dom_corrs,
            "top_non_destabilizing_predicted_pathogenic_positions": top_disc_pos,
        }

    am_stats = _corr_block("am_pathogenicity", path_thresh=0.564, ben_thresh=0.340)
    rev_stats = _corr_block("revel_score", path_thresh=0.75, ben_thresh=0.25)

    am_rev_rho: float | None = None
    both = mis[["am_pathogenicity", "revel_score"]].dropna()
    if len(both) >= 10:
        rho, _ = stats.spearmanr(both["am_pathogenicity"], both["revel_score"])
        am_rev_rho = round(float(rho), 4)

    return {
        "score_low_cutoff_used": round(float(cut), 4),
        "alphamissense": am_stats,
        "revel": rev_stats,
        "alphamissense_vs_revel_spearman": am_rev_rho,
        "n_both_am_and_revel": int(len(both)),
    }


def annotate_dataset(
    cleaned_df: pd.DataFrame,
    cfg: AnalysisConfig,
    layout: ProjectLayout,
    *,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    clinvar_skill_json: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run full annotation pipeline: UniProt/domains, AlphaFold/RSA/SS, ClinVar, gnomAD, AM, REVEL."""
    from dms_basic_analysis.structure import (
        analyze_structure_file,
        write_score_projected_structures,
    )

    gene = cfg.protein.gene
    if not gene:
        raise ValueError("protein.gene must be specified in analysis_config.yaml")

    up_info = fetch_uniprot_and_domains(
        gene,
        cfg.protein.uniprot_id,
        layout.data_reference,
        custom_domains=cfg.protein.custom_domains or None,
    )
    uniprot_id = up_info["uniprot_id"]
    canonical_seq = up_info["sequence"]
    domains = up_info["domains"]
    enst = cfg.protein.ensembl_transcript_id or up_info["ensembl_transcript_id"]

    df = cleaned_df.copy()
    df["position_int"] = pd.to_numeric(df["position"], errors="coerce")
    df["domain"] = [
        assign_domain_for_position(int(p), domains) if np.isfinite(p) else "WT / Global"
        for p in df["position_int"].to_numpy(dtype=float)
    ]

    # Step 1 (earliest check): Fetch MANE Select transcript & validate library WT sequence against MANE Select
    genomic_meta: dict[str, Any] = {}
    snv_df = pd.DataFrame()
    if cfg.annotations.fetch_genomic_coords:
        try:
            genomic_meta, snv_df = fetch_mane_snv_map(
                gene, enst, canonical_seq, layout.data_reference
            )
            if genomic_meta.get("ensembl_transcript_id"):
                enst = str(genomic_meta["ensembl_transcript_id"])
        except Exception:
            genomic_meta = {}
            snv_df = pd.DataFrame()

    mane_check = check_construct_vs_mane_select(
        df,
        mane_protein_seq=str(genomic_meta.get("mane_protein_seq") or ""),
        canonical_seq=canonical_seq,
        genomic_meta=genomic_meta,
        mane_cds_seq=str(genomic_meta.get("mane_cds_seq") or ""),
    )
    if mane_check.get("status") == "MISMATCH":
        import sys

        sys.stderr.write(
            f"[WARNING] {gene} construct WT sequence differs from {mane_check['reference_source']} "
            f"({mane_check.get('ensembl_transcript_id') or 'canonical'}"
            f"{'/' + mane_check['refseq_transcript_id'] if mane_check.get('refseq_transcript_id') else ''}): "
            f"{mane_check['n_mismatches']} position mismatch(es) {mane_check['mismatch_labels']}, "
            f"{mane_check['n_out_of_bounds']} out-of-bounds, {mane_check['n_variants_affected']} variants affected.\n"
        )

    if not snv_df.empty:
        df = df.merge(snv_df, on="variant", how="left")
        df["grch38_snv_ids"] = df["grch38_snv_ids"].fillna("")
        df["hgvs_c_snvs"] = df["hgvs_c_snvs"].fillna("")
        df["n_snv_alleles"] = df["n_snv_alleles"].fillna(0).astype(int)
        df["snv_accessible"] = df["snv_accessible"].fillna(False).astype(bool)
    else:
        df["grch38_snv_ids"] = ""
        df["hgvs_c_snvs"] = ""
        df["n_snv_alleles"] = 0
        df["snv_accessible"] = False

    # AlphaFold structure + AlphaMissense
    cif_path, am_df = fetch_alphafold_and_alphamissense(
        uniprot_id,
        layout.data_reference,
        fetch_structure=cfg.annotations.fetch_structure,
        fetch_am=cfg.annotations.fetch_alphamissense,
    )
    if not am_df.empty:
        df = df.merge(am_df, on="variant", how="left")
    else:
        df["am_pathogenicity"] = np.nan
        df["am_class"] = ""

    # REVEL (MyVariant.info dbNSFP)
    if cfg.annotations.fetch_revel:
        revel_df = fetch_revel_myvariant(
            gene, canonical_seq, layout.data_reference, ensembl_transcript_id=enst
        )
        df = df.merge(revel_df[["variant", "revel_score"]], on="variant", how="left")
    else:
        df["revel_score"] = np.nan

    # gnomAD v4 + embedded ClinVar
    gnomad_meta: dict[str, Any] = {}
    cv_from_gnomad = pd.DataFrame()
    if cfg.annotations.fetch_gnomad:
        gnomad_meta, gnomad_df, cv_from_gnomad = fetch_gnomad_gene_data(
            gene, canonical_seq, layout.data_reference
        )
        df = df.merge(gnomad_df, on="variant", how="left")
        df["gnomad_af"] = df["gnomad_af"].fillna(0.0)
        df["gnomad_ac"] = df["gnomad_ac"].fillna(0).astype(int)
        df["gnomad_hom"] = df["gnomad_hom"].fillna(0).astype(int)
    else:
        df["gnomad_af"] = np.nan
        df["gnomad_ac"] = 0
        df["gnomad_hom"] = 0

    # ClinVar: merge NCBI ClinVar (or skill JSON) with gnomAD's ClinVar table (keeping higher-star entry)
    cv_ncbi = pd.DataFrame()
    try:
        cv_ncbi = fetch_clinvar_ncbi(
            gene, canonical_seq, layout.data_reference, skill_summary_json=clinvar_skill_json
        )
    except Exception:
        pass

    cv_frames = [f for f in (cv_ncbi, cv_from_gnomad) if not f.empty]
    cv_merged = pd.DataFrame()
    if cv_frames:
        cv_merged = _deduplicate_clinvar_rows(
            pd.concat(cv_frames, ignore_index=True).to_dict(orient="records")
        )
        # Enrich ClinVar missense variants with SpliceAI max delta score via Ensembl VEP
        need_sa_vids = [
            str(r.clinvar_genomic_id)
            for r in cv_merged.itertuples(index=False)
            if str(r.clinvar_genomic_id or "").strip() and pd.isna(r.clinvar_spliceai_ds_max)
        ]
        if need_sa_vids:
            sa_map = fetch_spliceai_vep(need_sa_vids, gene, layout.data_reference)
            cv_merged["clinvar_spliceai_ds_max"] = [
                sa_map.get(str(r.clinvar_genomic_id), r.clinvar_spliceai_ds_max)
                if pd.isna(r.clinvar_spliceai_ds_max)
                else r.clinvar_spliceai_ds_max
                for r in cv_merged.itertuples(index=False)
            ]
        max_sa = cfg.annotations.clinvar_max_spliceai
        cv_merged["clinvar_pass_spliceai"] = cv_merged["clinvar_spliceai_ds_max"].isna() | (
            pd.to_numeric(cv_merged["clinvar_spliceai_ds_max"], errors="coerce") <= max_sa
        )
        df = df.merge(cv_merged, on="variant", how="left")
    else:
        for col in ("clinvar_id", "clinvar_genomic_id", "clinvar_sig_raw", "clinvar_sig_exact", "clinvar_class", "clinvar_review_status"):
            df[col] = ""
        df["clinvar_stars"] = np.nan
        df["clinvar_spliceai_ds_max"] = np.nan
        df["clinvar_pass_spliceai"] = True

    canonical_pdbs_downloaded = fetch_canonical_pdbs(cfg.protein.canonical_pdbs, layout.data_reference)

    # Structural analysis (RSA, burial, secondary structure, pLDDT)
    struct_res = pd.DataFrame()
    struct_stats: dict[str, Any] = {}
    if cif_path and cif_path.exists():
        struct_res, atom_df = analyze_structure_file(
            cif_path,
            chain_id=None,
            buried_rsa_threshold=cfg.annotations.buried_rsa_threshold,
            ordered_plddt_threshold=cfg.annotations.ordered_plddt_threshold,
        )
        df = df.merge(
            struct_res[
                ["position", "sasa", "rsa", "plddt", "secondary_structure", "burial_class", "order_class"]
            ],
            left_on="position_int",
            right_on="position",
            how="left",
            suffixes=("", "_struct"),
        )
        if "position_struct" in df.columns:
            df = df.drop(columns=["position_struct"])

    # Build per-position summary table across 1..L
    prot_len = cfg.protein.protein_length or up_info["length"] or int(df["position_int"].max())
    mis = df[df["variant_category"] == "missense"].copy()
    syn = df[df["variant_category"] == "synonymous"].copy()
    dels = df[df["variant_category"] == "3nt deletion"].copy()
    nons = df[df["variant_category"] == "nonsense"].copy()

    pos_rows: list[dict[str, Any]] = []
    mis_by_pos = {int(k): g for k, g in mis.dropna(subset=["position_int"]).groupby("position_int")}
    syn_by_pos = syn.dropna(subset=["position_int"]).groupby("position_int")["score_clean"].mean().to_dict()
    del_by_pos = dels.dropna(subset=["position_int"]).groupby("position_int")["score_clean"].mean().to_dict()
    non_by_pos = nons.dropna(subset=["position_int"]).groupby("position_int")["score_clean"].mean().to_dict()
    struct_by_pos = (
        struct_res.set_index("position").to_dict(orient="index") if not struct_res.empty else {}
    )

    min_stars = cfg.annotations.clinvar_min_stars
    for pos in range(1, prot_len + 1):
        wt_aa = canonical_seq[pos - 1] if 1 <= pos <= len(canonical_seq) else ""
        g = mis_by_pos.get(pos)
        st = struct_by_pos.get(pos, {})
        if g is not None and not g.empty:
            sc = g["score_clean"].dropna()
            mean_sc = float(sc.mean()) if len(sc) else np.nan
            med_sc = float(sc.median()) if len(sc) else np.nan
            min_sc = float(sc.min()) if len(sc) else np.nan
            max_sc = float(sc.max()) if len(sc) else np.nan
            frac_low = float((sc < low_cutoff).mean()) if (low_cutoff is not None and len(sc)) else np.nan
            mean_am = float(g["am_pathogenicity"].dropna().mean()) if g["am_pathogenicity"].notna().any() else np.nan
            mean_rev = float(g["revel_score"].dropna().mean()) if g["revel_score"].notna().any() else np.nan
            cv_hi = g[g["clinvar_stars"].fillna(-1) >= min_stars]
            n_plp = int((cv_hi["clinvar_class"] == "P/LP").sum())
            n_blb = int((cv_hi["clinvar_class"] == "B/LB").sum())
            n_gn = int((pd.to_numeric(g["gnomad_af"], errors="coerce").fillna(0) > 0).sum())
            n_mis = int(len(sc))
        else:
            mean_sc = med_sc = min_sc = max_sc = frac_low = mean_am = mean_rev = np.nan
            n_plp = n_blb = n_gn = n_mis = 0

        pos_rows.append(
            {
                "position": pos,
                "wt_aa": wt_aa,
                "domain": assign_domain_for_position(pos, domains),
                "n_missense": n_mis,
                "mean_score": mean_sc,
                "median_score": med_sc,
                "min_score": min_sc,
                "max_score": max_sc,
                "frac_low": frac_low,
                "syn_score": syn_by_pos.get(float(pos), np.nan),
                "del_score": del_by_pos.get(float(pos), np.nan),
                "nonsense_score": non_by_pos.get(float(pos), np.nan),
                "sasa": st.get("sasa", np.nan),
                "rsa": st.get("rsa", np.nan),
                "plddt": st.get("plddt", np.nan),
                "secondary_structure": st.get("secondary_structure", ""),
                "burial_class": st.get("burial_class", ""),
                "order_class": st.get("order_class", ""),
                "mean_am": mean_am,
                "mean_revel": mean_rev,
                "n_clinvar_plp": n_plp,
                "n_clinvar_blb": n_blb,
                "n_gnomad": n_gn,
            }
        )

    pos_df = pd.DataFrame(pos_rows)

    # Write score-projected 3D structures (.cif and .pdb)
    proj_cif = layout.data_processed / f"{gene}_structure_scores.cif"
    proj_pdb = layout.data_processed / f"{gene}_structure_scores.pdb"
    if cif_path and cif_path.exists():
        pos_score_map = {
            int(r.position): float(r.mean_score)
            for r in pos_df.itertuples(index=False)
            if np.isfinite(r.mean_score)
        }
        write_score_projected_structures(
            cif_path,
            atom_df,
            pos_score_map,
            out_cif=proj_cif,
            out_pdb=proj_pdb,
        )
        # Compute structure-function correlation stats
        p_valid = pos_df.dropna(subset=["mean_score", "rsa", "plddt"])
        if len(p_valid) >= 10:
            rho_rsa, p_rsa = stats.spearmanr(p_valid["mean_score"], p_valid["rsa"])
            rho_plddt, p_plddt = stats.spearmanr(p_valid["mean_score"], p_valid["plddt"])
            bur = p_valid.loc[p_valid["burial_class"] == "buried", "mean_score"]
            exp = p_valid.loc[p_valid["burial_class"] == "exposed", "mean_score"]
            ord_s = p_valid.loc[p_valid["order_class"] == "ordered", "mean_score"]
            dis_s = p_valid.loc[p_valid["order_class"] == "disordered", "mean_score"]
            mwu_bur = float(stats.mannwhitneyu(bur, exp).pvalue) if len(bur) >= 3 and len(exp) >= 3 else None
            mwu_ord = float(stats.mannwhitneyu(ord_s, dis_s).pvalue) if len(ord_s) >= 3 and len(dis_s) >= 3 else None
            struct_stats = {
                "structure_source": cif_path.name,
                "projected_cif": str(proj_cif),
                "projected_pdb": str(proj_pdb),
                "n_positions_mapped": int(len(p_valid)),
                "spearman_score_vs_rsa": round(float(rho_rsa), 4),
                "p_score_vs_rsa": float(p_rsa),
                "spearman_score_vs_plddt": round(float(rho_plddt), 4),
                "p_score_vs_plddt": float(p_plddt),
                "buried_median_score": round(float(bur.median()), 4) if len(bur) else None,
                "exposed_median_score": round(float(exp.median()), 4) if len(exp) else None,
                "mwu_p_buried_vs_exposed": mwu_bur,
                "ordered_median_score": round(float(ord_s.median()), 4) if len(ord_s) else None,
                "disordered_median_score": round(float(dis_s.median()), 4) if len(dis_s) else None,
                "mwu_p_ordered_vs_disordered": mwu_ord,
                "domain_summary": [
                    {
                        "domain": str(dom),
                        "n_positions_scored": int(len(g)),
                        "median_pos_score": round(float(g["mean_score"].median()), 4),
                        "mean_rsa": round(float(g["rsa"].mean()), 3) if g["rsa"].notna().any() else None,
                        "mean_plddt": round(float(g["plddt"].mean()), 1) if g["plddt"].notna().any() else None,
                    }
                    for dom, g in pos_df.dropna(subset=["mean_score"]).groupby("domain")
                ],
            }

    clinvar_stats = compute_clinvar_metrics(
        df,
        min_stars=cfg.annotations.clinvar_min_stars,
        max_spliceai=cfg.annotations.clinvar_max_spliceai,
        low_cutoff=low_cutoff,
        high_cutoff=high_cutoff,
    )
    scored_mis_set = set(df.loc[df["variant_category"] == "missense", "variant"].astype(str))
    clinvar_stats["gene_inventory"] = summarize_clinvar_inventory(
        cv_merged,
        scored_mis_set,
        min_stars=cfg.annotations.clinvar_min_stars,
        max_spliceai=cfg.annotations.clinvar_max_spliceai,
    )
    gnomad_stats = compute_gnomad_metrics(
        df, gnomad_meta.get("constraint", {}), low_cutoff=low_cutoff
    )
    vep_stats = compute_vep_metrics(df, low_cutoff=low_cutoff)

    mis_snv_acc = int(df.loc[df["variant_category"] == "missense", "snv_accessible"].sum()) if "snv_accessible" in df.columns else 0
    mis_total_n = int((df["variant_category"] == "missense").sum())
    genomic_summary = {
        **{k: v for k, v in genomic_meta.items() if k not in {"mane_protein_seq", "mane_cds_seq"}},
        "n_scored_missense_snv_accessible": mis_snv_acc,
        "n_scored_missense_mnv_only": mis_total_n - mis_snv_acc,
        "frac_scored_missense_snv_accessible": round(mis_snv_acc / max(mis_total_n, 1), 4) if mis_total_n else None,
    }

    summary = {
        "uniprot": {
            "uniprot_id": uniprot_id,
            "gene": gene,
            "length": prot_len,
            "ensembl_gene_id": gnomad_meta.get("gene_id") or up_info["ensembl_gene_id"],
            "ensembl_transcript_id": genomic_meta.get("ensembl_transcript_id")
            or gnomad_meta.get("mane_transcript_id")
            or enst,
            "refseq_transcript_id": genomic_meta.get("refseq_transcript_id") or "",
            "domains": domains,
            "functional_sites": up_info["functional_sites"][:25],
            "pdbs": up_info["pdbs"][:10],
            "function_summary": up_info["function_summary"],
        },
        "mane_select_check": mane_check,
        "genomic_mapping": genomic_summary,
        "structure": {**struct_stats, "canonical_pdbs": canonical_pdbs_downloaded},
        "clinvar": clinvar_stats,
        "gnomad": gnomad_stats,
        "vep": vep_stats,
    }

    df = df.drop(columns=["position_int"], errors="ignore")
    return df, pos_df, summary
