"""Pull seqtoscore outputs from a remote cluster (via SSH/rsync) or local workspace."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dms_basic_analysis.config import AnalysisConfig, ProjectLayout, TileSourceConfig


@dataclass
class FetchResult:
    """Summary of pulled raw files and discovered experiment metadata."""

    scores_path: Path
    excluded_path: Path | None
    provenance_path: Path | None
    config_path: Path | None
    qc_summary_path: Path | None
    cell_name: str
    metadata: dict[str, Any]


def _run_checked(cmd: list[str], *, desc: str) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"{desc} failed (exit {proc.returncode}): {stderr}")
    return proc.stdout


def _discover_remote_cells(host: str, experiment_dir: str) -> list[str]:
    out = _run_checked(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            host,
            f"ls -1 {experiment_dir.rstrip('/')}/scores",
        ],
        desc=f"Listing scored cells on {host}:{experiment_dir}",
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def _rsync_optional(src: str, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["rsync", "-az", "-e", "ssh -o BatchMode=yes", src, str(dst)],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and dst.exists()


def fetch_from_cluster(
    layout: ProjectLayout,
    *,
    host: str,
    experiment_dir: str,
    cell_name: str = "",
    include_barcode_scores: bool = False,
    dest_dir: Path | None = None,
) -> FetchResult:
    """Pull variant_scores.tsv, excluded_variants.tsv, provenance, config, and QC summary from cluster."""
    layout.ensure_dirs()
    out_raw = Path(dest_dir) if dest_dir is not None else layout.data_raw
    out_raw.mkdir(parents=True, exist_ok=True)
    exp_dir = experiment_dir.rstrip("/")

    cells = _discover_remote_cells(host, exp_dir)
    if not cells:
        raise RuntimeError(f"No scored cell directories found in {host}:{exp_dir}/scores")
    if cell_name:
        if cell_name not in cells:
            raise ValueError(
                f"Cell '{cell_name}' not found in {host}:{exp_dir}/scores. Available: {cells}"
            )
        chosen_cell = cell_name
    elif len(cells) == 1:
        chosen_cell = cells[0]
    else:
        raise ValueError(
            f"Multiple scored cells found in {exp_dir}/scores: {cells}. Pass --cell to pick one."
        )

    remote_cell = f"{host}:{exp_dir}/scores/{chosen_cell}"
    scores_dst = out_raw / "variant_scores.tsv"
    if not _rsync_optional(f"{remote_cell}/variant_scores.tsv", scores_dst):
        raise RuntimeError(f"Failed to pull {remote_cell}/variant_scores.tsv")

    excluded_dst = out_raw / "excluded_variants.tsv"
    has_excl = _rsync_optional(f"{remote_cell}/excluded_variants.tsv", excluded_dst)

    prov_dst = out_raw / "provenance.json"
    has_prov = _rsync_optional(f"{host}:{exp_dir}/provenance.json", prov_dst)

    cfg_dst = out_raw / "seqtoscore_config.yaml"
    has_cfg = _rsync_optional(f"{host}:{exp_dir}/config.yaml", cfg_dst)

    qc_dst = out_raw / "qc_summary.json"
    has_qc = _rsync_optional(f"{remote_cell}/qc/summary.json", qc_dst)

    if include_barcode_scores:
        _rsync_optional(
            f"{remote_cell}/barcode_scores.tsv.gz",
            out_raw / "barcode_scores.tsv.gz",
        )

    metadata = _read_pulled_metadata(
        prov_dst if has_prov else None,
        qc_dst if has_qc else None,
        chosen_cell,
        cluster_source=f"{host}:{exp_dir}",
    )
    return FetchResult(
        scores_path=scores_dst,
        excluded_path=excluded_dst if has_excl else None,
        provenance_path=prov_dst if has_prov else None,
        config_path=cfg_dst if has_cfg else None,
        qc_summary_path=qc_dst if has_qc else None,
        cell_name=chosen_cell,
        metadata=metadata,
    )


def fetch_from_local(
    layout: ProjectLayout,
    *,
    source_path: Path,
    cell_name: str = "",
    dest_dir: Path | None = None,
) -> FetchResult:
    """Copy a local seqtoscore experiment directory or standalone score TSV/CSV into data/raw/."""
    layout.ensure_dirs()
    out_raw = Path(dest_dir) if dest_dir is not None else layout.data_raw
    out_raw.mkdir(parents=True, exist_ok=True)
    src = Path(source_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source path not found: {src}")

    if src.is_file():
        dst = out_raw / "variant_scores.tsv"
        if src.suffix.lower() == ".csv":
            import pandas as pd

            pd.read_csv(src).to_csv(dst, sep="\t", index=False)
        else:
            shutil.copy2(src, dst)
        return FetchResult(
            scores_path=dst,
            excluded_path=None,
            provenance_path=None,
            config_path=None,
            qc_summary_path=None,
            cell_name=src.stem,
            metadata={"source": str(src)},
        )

    scores_root = src / "scores"
    if scores_root.is_dir():
        cells = sorted(p.name for p in scores_root.iterdir() if p.is_dir())
        if not cells:
            raise RuntimeError(f"No cell directories found under {scores_root}")
        if cell_name:
            if cell_name not in cells:
                raise ValueError(f"Cell '{cell_name}' not in {cells}")
            chosen_cell = cell_name
        elif len(cells) == 1:
            chosen_cell = cells[0]
        else:
            raise ValueError(f"Multiple cells in {scores_root}: {cells}. Pass --cell.")
        cell_dir = scores_root / chosen_cell
    else:
        chosen_cell = cell_name or src.name
        cell_dir = src

    scores_src = cell_dir / "variant_scores.tsv"
    if not scores_src.exists():
        raise FileNotFoundError(f"Expected {scores_src}")
    scores_dst = out_raw / "variant_scores.tsv"
    shutil.copy2(scores_src, scores_dst)

    def _copy_if(src_p: Path, dst_name: str) -> Path | None:
        if src_p.exists():
            out_p = out_raw / dst_name
            shutil.copy2(src_p, out_p)
            return out_p
        return None

    excl_dst = _copy_if(cell_dir / "excluded_variants.tsv", "excluded_variants.tsv")
    prov_dst = _copy_if(src / "provenance.json", "provenance.json")
    cfg_dst = _copy_if(src / "config.yaml", "seqtoscore_config.yaml")
    qc_dst = _copy_if(cell_dir / "qc" / "summary.json", "qc_summary.json")

    metadata = _read_pulled_metadata(prov_dst, qc_dst, chosen_cell, cluster_source=str(src))
    return FetchResult(
        scores_path=scores_dst,
        excluded_path=excl_dst,
        provenance_path=prov_dst,
        config_path=cfg_dst,
        qc_summary_path=qc_dst,
        cell_name=chosen_cell,
        metadata=metadata,
    )


def tile_raw_dir(layout: ProjectLayout, tile: TileSourceConfig, *, multi_tile: bool) -> Path:
    """Return raw data directory for a tile (data/raw/ for single-tile, data/raw/tiles/<id>/ for multi-tile)."""
    if not multi_tile:
        return layout.data_raw
    safe_id = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in tile.tile_id.strip()) or "tile"
    return layout.data_raw / "tiles" / safe_id


def fetch_all_tiles(
    cfg: AnalysisConfig,
    layout: ProjectLayout,
    *,
    include_barcode_scores: bool = False,
) -> list[tuple[TileSourceConfig, FetchResult]]:
    """Fetch one or more tile score tables into data/raw/ (or data/raw/tiles/<tile_id>/)."""
    tiles = cfg.effective_tiles()
    multi = len(tiles) > 1 or bool(cfg.sources)
    results: list[tuple[TileSourceConfig, FetchResult]] = []
    for tile in tiles:
        dest = tile_raw_dir(layout, tile, multi_tile=multi)
        if tile.local_scores_file:
            res = fetch_from_local(
                layout,
                source_path=Path(tile.local_scores_file),
                cell_name=tile.cell_name,
                dest_dir=dest,
            )
        elif tile.cluster_experiment_dir:
            res = fetch_from_cluster(
                layout,
                host=tile.cluster_host or cfg.source.cluster_host or "gs",
                experiment_dir=tile.cluster_experiment_dir,
                cell_name=tile.cell_name,
                include_barcode_scores=include_barcode_scores,
                dest_dir=dest,
            )
        else:
            raise ValueError(
                f"Tile '{tile.tile_id}' must configure either cluster_experiment_dir or local_scores_file."
            )
        results.append((tile, res))
    return results


def _read_pulled_metadata(
    prov_path: Path | None,
    qc_path: Path | None,
    cell_name: str,
    *,
    cluster_source: str,
) -> dict[str, Any]:
    meta: dict[str, Any] = {"cell_name": cell_name, "source": cluster_source}
    if prov_path and prov_path.exists():
        try:
            meta["provenance"] = json.loads(prov_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    if qc_path and qc_path.exists():
        try:
            meta["qc_summary"] = json.loads(qc_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return meta
