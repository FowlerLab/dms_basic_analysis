"""Pure-Python 3D structural parsing, RSA/burial, secondary structure, and score projection."""

from __future__ import annotations

import math
import shlex
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Standard Bondi / ProtOr Van der Waals radii (Angstroms)
VDW_RADII: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "SE": 1.90,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "ZN": 1.39,
    "MG": 1.73,
    "CA": 1.97,
    "FE": 1.40,
}

# Tien et al. (2013) theoretical maximum ASA (Angstrom^2) for 20 standard amino acids
MAX_ASA_TIEN: dict[str, float] = {
    "A": 129.0,
    "R": 274.0,
    "N": 195.0,
    "D": 193.0,
    "C": 167.0,
    "E": 223.0,
    "Q": 225.0,
    "G": 104.0,
    "H": 224.0,
    "I": 197.0,
    "L": 201.0,
    "K": 236.0,
    "M": 224.0,
    "F": 240.0,
    "P": 159.0,
    "S": 155.0,
    "T": 172.0,
    "W": 285.0,
    "Y": 263.0,
    "V": 174.0,
}

AA3_TO_1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLU": "E",
    "GLN": "Q",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
}


def _golden_sphere(n_points: int = 92) -> np.ndarray:
    """Uniformly distributed unit vectors on a sphere via Fibonacci spiral."""
    idx = np.arange(n_points, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_points)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.column_stack([x, y, z])


def parse_mmcif_atoms(cif_path: Path, chain_id: str | None = None) -> tuple[pd.DataFrame, dict[int, str]]:
    """Parse ATOM records and optional secondary structure loops from an mmCIF file."""
    lines = cif_path.read_text(encoding="utf-8", errors="replace").splitlines()
    atoms: list[dict[str, Any]] = []
    ss_map: dict[int, str] = {}

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if line == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and lines[i].lstrip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            rows: list[list[str]] = []
            while i < n:
                s = lines[i].strip()
                if not s or s.startswith("#") or s.startswith("loop_") or s.startswith("_") or s.startswith("data_"):
                    break
                if s.startswith(";"):
                    # Skip multiline string token
                    i += 1
                    while i < n and not lines[i].startswith(";"):
                        i += 1
                    i += 1
                    continue
                try:
                    toks = shlex.split(s)
                except ValueError:
                    toks = s.split()
                if len(toks) >= len(cols):
                    rows.append(toks[: len(cols)])
                i += 1

            col_idx = {c: idx for idx, c in enumerate(cols)}
            if "_atom_site.Cartn_x" in col_idx:
                g_i = col_idx.get("_atom_site.group_PDB")
                alt_i = col_idx.get("_atom_site.label_alt_id")
                model_i = col_idx.get("_atom_site.pdbx_PDB_model_num")
                ch_i = col_idx.get("_atom_site.auth_asym_id", col_idx.get("_atom_site.label_asym_id"))
                seq_i = col_idx.get("_atom_site.auth_seq_id", col_idx.get("_atom_site.label_seq_id"))
                comp_i = col_idx.get("_atom_site.auth_comp_id", col_idx.get("_atom_site.label_comp_id"))
                atom_i = col_idx.get("_atom_site.auth_atom_id", col_idx.get("_atom_site.label_atom_id"))
                el_i = col_idx.get("_atom_site.type_symbol")
                x_i = col_idx["_atom_site.Cartn_x"]
                y_i = col_idx["_atom_site.Cartn_y"]
                z_i = col_idx["_atom_site.Cartn_z"]
                b_i = col_idx.get("_atom_site.B_iso_or_equiv")
                id_i = col_idx.get("_atom_site.id")

                first_model: str | None = None
                for r in rows:
                    if g_i is not None and r[g_i] != "ATOM":
                        continue
                    if model_i is not None:
                        if first_model is None:
                            first_model = r[model_i]
                        elif r[model_i] != first_model:
                            continue
                    if alt_i is not None and r[alt_i] not in {".", "?", "A"}:
                        continue
                    ch = r[ch_i] if ch_i is not None else "A"
                    if chain_id and ch != chain_id:
                        continue
                    try:
                        resnum = int(r[seq_i])
                        x = float(r[x_i])
                        y = float(r[y_i])
                        z = float(r[z_i])
                    except (ValueError, TypeError):
                        continue
                    el = (r[el_i] if el_i is not None else r[atom_i][0]).upper()
                    if el == "H":
                        continue
                    bfac = float(r[b_i]) if (b_i is not None and r[b_i] not in {".", "?"}) else float("nan")
                    atoms.append(
                        {
                            "atom_id": int(r[id_i]) if (id_i is not None and r[id_i].isdigit()) else len(atoms) + 1,
                            "chain": ch,
                            "position": resnum,
                            "resname": r[comp_i].upper(),
                            "aa": AA3_TO_1.get(r[comp_i].upper(), "X"),
                            "atom_name": r[atom_i].strip(),
                            "element": el,
                            "x": x,
                            "y": y,
                            "z": z,
                            "bfactor": bfac,
                        }
                    )

            elif "_struct_conf.beg_auth_seq_id" in col_idx:
                t_i = col_idx.get("_struct_conf.conf_type_id")
                ch_i = col_idx.get("_struct_conf.beg_auth_asym_id")
                b_i = col_idx["_struct_conf.beg_auth_seq_id"]
                e_i = col_idx["_struct_conf.end_auth_seq_id"]
                for r in rows:
                    if chain_id and ch_i is not None and r[ch_i] != chain_id:
                        continue
                    ctype = (r[t_i] if t_i is not None else "").upper()
                    ss_val = None
                    if "STRN" in ctype:
                        ss_val = "sheet"
                    elif "HELX" in ctype and "PP" not in ctype:
                        # Exclude left-handed polyproline-II helices (HELX_LH_PP_P) from alpha/3_10 helices
                        ss_val = "helix"
                    if ss_val is not None:
                        try:
                            for pos in range(int(r[b_i]), int(r[e_i]) + 1):
                                ss_map[pos] = ss_val
                        except ValueError:
                            pass

            elif "_struct_sheet_range.beg_auth_seq_id" in col_idx:
                ch_i = col_idx.get("_struct_sheet_range.beg_auth_asym_id")
                b_i = col_idx["_struct_sheet_range.beg_auth_seq_id"]
                e_i = col_idx["_struct_sheet_range.end_auth_seq_id"]
                for r in rows:
                    if chain_id and ch_i is not None and r[ch_i] != chain_id:
                        continue
                    try:
                        for pos in range(int(r[b_i]), int(r[e_i]) + 1):
                            ss_map[pos] = "sheet"
                    except ValueError:
                        pass
            continue
        i += 1

    atom_df = pd.DataFrame(atoms)
    if atom_df.empty:
        raise ValueError(f"No polymer ATOM records parsed from {cif_path} (chain={chain_id})")
    # If chain_id was not provided and multiple chains exist, default to the longest chain
    if chain_id is None and atom_df["chain"].nunique() > 1:
        primary_chain = atom_df.groupby("chain")["position"].nunique().idxmax()
        atom_df = atom_df[atom_df["chain"] == primary_chain].copy()
    return atom_df.reset_index(drop=True), ss_map


def compute_shrake_rupley_rsa(
    atom_df: pd.DataFrame,
    *,
    probe_radius: float = 1.4,
    n_sphere_points: int = 92,
) -> pd.DataFrame:
    """Compute per-residue SASA and Tien (2013) RSA using pure-NumPy Shrake-Rupley."""
    coords = atom_df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    radii = np.array(
        [VDW_RADII.get(el, 1.70) + probe_radius for el in atom_df["element"].astype(str)],
        dtype=np.float64,
    )
    sphere = _golden_sphere(n_sphere_points)  # (P, 3)
    n_atoms = len(coords)
    atom_sasa = np.zeros(n_atoms, dtype=np.float64)
    max_rad = float(np.max(radii))

    # Blockwise pairwise neighbor search (fast for <=10,000 heavy atoms, zero scipy overhead)
    # Use cKDTree for O(N) neighbor queries
    from scipy.spatial import cKDTree

    tree = cKDTree(coords)
    neighbors_list = tree.query_ball_point(coords, r=2.0 * max_rad)

    for idx in range(n_atoms):
        r_i = radii[idx]
        nbrs = [j for j in neighbors_list[idx] if j != idx]
        if not nbrs:
            atom_sasa[idx] = 4.0 * math.pi * r_i * r_i
            continue
        nbr_arr = np.array(nbrs, dtype=int)
        # Filter neighbors strictly within r_i + r_j
        diff_c = coords[nbr_arr] - coords[idx]
        d_c = np.sqrt(np.sum(diff_c * diff_c, axis=1))
        valid = d_c < (r_i + radii[nbr_arr])
        if not np.any(valid):
            atom_sasa[idx] = 4.0 * math.pi * r_i * r_i
            continue
        nbr_arr = nbr_arr[valid]
        nbr_coords = coords[nbr_arr]  # (M, 3)
        nbr_r2 = (radii[nbr_arr] ** 2)[None, :]  # (1, M)
        pts = coords[idx] + r_i * sphere  # (P, 3)
        # Squared distances from P sphere points to M neighbor centers
        d2 = np.sum((pts[:, None, :] - nbr_coords[None, :, :]) ** 2, axis=2)  # (P, M)
        exposed = ~np.any(d2 < nbr_r2, axis=1)
        atom_sasa[idx] = 4.0 * math.pi * r_i * r_i * (float(np.sum(exposed)) / n_sphere_points)

    tmp = atom_df[["position", "aa", "bfactor"]].copy()
    tmp["atom_sasa"] = atom_sasa
    res = (
        tmp.groupby("position", as_index=False)
        .agg(
            struct_aa=("aa", "first"),
            sasa=("atom_sasa", "sum"),
            plddt=("bfactor", "mean"),
        )
        .sort_values("position")
    )
    res["max_asa"] = res["struct_aa"].map(MAX_ASA_TIEN).fillna(190.0)
    res["rsa"] = np.clip(res["sasa"] / res["max_asa"], 0.0, 1.0)
    return res.reset_index(drop=True)


def assign_secondary_structure_dssp_lite(atom_df: pd.DataFrame) -> dict[int, str]:
    """Assign helix/sheet/coil from backbone N, CA, C, O coordinates via Kabsch-Sander H-bonds."""
    bb = atom_df[atom_df["atom_name"].isin(["N", "CA", "C", "O"])]
    positions = sorted(bb["position"].unique())
    pos_to_idx = {p: i for i, p in enumerate(positions)}
    n = len(positions)
    if n < 5:
        return {p: "coil" for p in positions}

    N = np.full((n, 3), np.nan)
    CA = np.full((n, 3), np.nan)
    C = np.full((n, 3), np.nan)
    O = np.full((n, 3), np.nan)
    is_pro = np.zeros(n, dtype=bool)

    for row in bb.itertuples(index=False):
        idx = pos_to_idx[row.position]
        xyz = (row.x, row.y, row.z)
        if row.atom_name == "N":
            N[idx] = xyz
            if row.aa == "P":
                is_pro[idx] = True
        elif row.atom_name == "CA":
            CA[idx] = xyz
        elif row.atom_name == "C":
            C[idx] = xyz
        elif row.atom_name == "O":
            O[idx] = xyz

    # Approximate amide H position for residue i using C(i-1)-O(i-1) antiparallel unit vector
    H = np.full((n, 3), np.nan)
    for i in range(1, n):
        if is_pro[i] or positions[i] != positions[i - 1] + 1:
            continue
        if np.any(np.isnan(N[i])) or np.any(np.isnan(C[i - 1])) or np.any(np.isnan(O[i - 1])):
            continue
        co = C[i - 1] - O[i - 1]
        norm = np.linalg.norm(co)
        if norm > 1e-6:
            H[i] = N[i] + (co / norm) * 1.01

    # Kabsch-Sander electrostatic H-bond energy E = 0.084 * 332 * (1/rON + 1/rCH - 1/rOH - 1/rCN)
    # H-bond(donor=j, acceptor=i) exists if E < -0.5 kcal/mol
    valid_acc = ~np.isnan(C[:, 0]) & ~np.isnan(O[:, 0])
    valid_don = ~np.isnan(N[:, 0]) & ~np.isnan(H[:, 0])

    # Pairwise distances between donor j and acceptor i
    # Restrict to pairs with |i - j| >= 2 and CA distance < 12 A for speed
    hbond = np.zeros((n, n), dtype=bool)  # hbond[donor, acceptor]
    for j in range(n):
        if not valid_don[j]:
            continue
        d_on = np.linalg.norm(O - N[j], axis=1)
        cand = np.where(valid_acc & (d_on < 5.5) & (np.abs(np.arange(n) - j) >= 2))[0]
        if len(cand) == 0:
            continue
        r_on = d_on[cand]
        r_ch = np.linalg.norm(C[cand] - H[j], axis=1)
        r_oh = np.linalg.norm(O[cand] - H[j], axis=1)
        r_cn = np.linalg.norm(C[cand] - N[j], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            energy = 27.888 * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn)
        hbond[j, cand[energy < -0.5]] = True

    ss = ["coil"] * n
    # 4-turns (alpha helix: H-bond donor i+4 -> acceptor i; 2 consecutive turns -> helix)
    turn4 = np.array([hbond[i + 4, i] if i + 4 < n else False for i in range(n)], dtype=bool)
    for i in range(1, n - 4):
        if turn4[i - 1] and turn4[i]:
            for k in range(i, min(i + 4, n)):
                ss[k] = "helix"

    # 3-turns (3_10 helix: donor i+3 -> acceptor i; 2 consecutive turns)
    turn3 = np.array([hbond[i + 3, i] if i + 3 < n else False for i in range(n)], dtype=bool)
    for i in range(1, n - 3):
        if turn3[i - 1] and turn3[i]:
            for k in range(i, min(i + 3, n)):
                if ss[k] == "coil":
                    ss[k] = "helix"

    # Beta-bridges (parallel and antiparallel Kabsch-Sander patterns)
    bridge = np.zeros(n, dtype=bool)
    for i in range(1, n - 1):
        for j in range(i + 3, n - 1):
            # Parallel bridge
            par1 = hbond[j, i - 1] and hbond[i + 1, j]
            par2 = hbond[i, j - 1] and hbond[j + 1, i]
            # Antiparallel bridge
            anti1 = hbond[j, i] and hbond[i, j]
            anti2 = hbond[j - 1, i + 1] and hbond[i - 1, j + 1]
            if par1 or par2 or anti1 or anti2:
                bridge[i] = True
                bridge[j] = True
    for i in range(n):
        if bridge[i] and ss[i] == "coil":
            ss[i] = "sheet"

    return {positions[i]: ss[i] for i in range(n)}


def analyze_structure_file(
    cif_path: Path,
    *,
    chain_id: str | None = None,
    buried_rsa_threshold: float = 0.20,
    ordered_plddt_threshold: float = 70.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse structure mmCIF and compute per-residue RSA, burial, pLDDT, and secondary structure."""
    atom_df, mmcif_ss = parse_mmcif_atoms(cif_path, chain_id=chain_id)
    res_df = compute_shrake_rupley_rsa(atom_df)

    # Use mmCIF secondary structure if populated, otherwise DSSP-lite
    if len(mmcif_ss) >= max(5, int(0.10 * len(res_df))):
        ss_map = mmcif_ss
    else:
        ss_map = assign_secondary_structure_dssp_lite(atom_df)

    res_df["secondary_structure"] = res_df["position"].map(ss_map).fillna("coil")
    res_df["burial_class"] = np.where(
        res_df["rsa"] < buried_rsa_threshold, "buried", "exposed"
    )
    res_df["order_class"] = np.where(
        res_df["plddt"] >= ordered_plddt_threshold, "ordered", "disordered"
    )
    return res_df, atom_df


def write_score_projected_structures(
    cif_path: Path,
    atom_df: pd.DataFrame,
    position_scores: dict[int, float],
    *,
    out_cif: Path,
    out_pdb: Path,
    missing_value: float = -1.0,
) -> None:
    """Write score-projected mmCIF and PDB files with positional mean score in the B-factor column."""
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)

    # 1. Write clean PDB with score in B-factor column (standard for PyMOL / 3Dmol.js)
    pdb_lines: list[str] = [
        "REMARK   1 B-FACTOR COLUMN CONTAINS PER-POSITION MEAN DMS SCORE",
        f"REMARK   2 MISSING POSITIONS SET TO {missing_value:.2f}",
    ]
    for row in atom_df.itertuples(index=False):
        bval = float(position_scores.get(int(row.position), missing_value))
        if not np.isfinite(bval):
            bval = missing_value
        atom_name = row.atom_name
        name_fmt = f" {atom_name:<3s}" if len(atom_name) < 4 else f"{atom_name[:4]:<4s}"
        pdb_lines.append(
            f"ATOM  {int(row.atom_id):5d} {name_fmt} {row.resname[:3]:>3s} "
            f"{str(row.chain)[0]}{int(row.position):4d}    "
            f"{row.x:8.3f}{row.y:8.3f}{row.z:8.3f}{1.00:6.2f}{bval:6.2f}          "
            f"{row.element[:2]:>2s}"
        )
    pdb_lines.append("END")
    out_pdb.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

    # 2. Rewrite mmCIF replacing _atom_site.B_iso_or_equiv in place (preserving full mmCIF metadata)
    orig_lines = cif_path.read_text(encoding="utf-8", errors="replace").splitlines()
    out_lines: list[str] = []
    i = 0
    n = len(orig_lines)
    while i < n:
        line = orig_lines[i]
        if line.strip() == "loop_":
            out_lines.append(line)
            i += 1
            cols: list[str] = []
            while i < n and orig_lines[i].lstrip().startswith("_"):
                cols.append(orig_lines[i].strip())
                out_lines.append(orig_lines[i])
                i += 1
            col_idx = {c: idx for idx, c in enumerate(cols)}
            is_atom_loop = "_atom_site.Cartn_x" in col_idx and "_atom_site.B_iso_or_equiv" in col_idx
            if is_atom_loop:
                seq_i = col_idx.get("_atom_site.auth_seq_id", col_idx.get("_atom_site.label_seq_id"))
                b_i = col_idx["_atom_site.B_iso_or_equiv"]
                while i < n:
                    s = orig_lines[i].strip()
                    if not s or s.startswith("#") or s.startswith("loop_") or s.startswith("_") or s.startswith("data_"):
                        break
                    toks = orig_lines[i].split()
                    if len(toks) == len(cols) and seq_i is not None:
                        try:
                            pos = int(toks[seq_i])
                            val = float(position_scores.get(pos, missing_value))
                            if not np.isfinite(val):
                                val = missing_value
                            toks[b_i] = f"{val:.3f}"
                            out_lines.append(" ".join(toks))
                        except ValueError:
                            out_lines.append(orig_lines[i])
                    else:
                        out_lines.append(orig_lines[i])
                    i += 1
                continue
        else:
            out_lines.append(line)
            i += 1

    out_cif.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
