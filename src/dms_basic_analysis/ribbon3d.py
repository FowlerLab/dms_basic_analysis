"""Pure-Python shaded 3D protein ribbon renderer using NumPy and Matplotlib Poly3DCollection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _catmull_rom(pts: np.ndarray, subdivisions: int = 6) -> np.ndarray:
    """Smooth Catmull-Rom spline through 3D control points (N, 3) -> ((N-1)*sub + 1, 3)."""
    n = len(pts)
    if n < 2:
        return pts.copy()
    ext = np.vstack([pts[0:1] - (pts[1:2] - pts[0:1]), pts, pts[-1:] + (pts[-1:] - pts[-2:-1])])
    t = np.linspace(0.0, 1.0, subdivisions, endpoint=False)[:, None]
    t2 = t * t
    t3 = t2 * t
    segs = []
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        segs.append(seg)
    segs.append(pts[-1:])
    return np.vstack(segs)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, np.where(n > 1e-8, n, 1.0))


def _extract_backbone_segments(
    atom_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    *,
    pos_range: tuple[int, int] | None = None,
    min_plddt: float | None = None,
) -> list[pd.DataFrame]:
    """Extract contiguous backbone C-alpha + peptide O records split at chain breaks."""
    ca = atom_df[atom_df["atom_name"] == "CA"][["position", "x", "y", "z"]].copy()
    o_at = atom_df[atom_df["atom_name"] == "O"][["position", "x", "y", "z"]].rename(
        columns={"x": "ox", "y": "oy", "z": "oz"}
    )
    bb = ca.merge(o_at, on="position", how="left").sort_values("position").reset_index(drop=True)
    meta_cols = [c for c in ("mean_score", "plddt", "secondary_structure", "cluster_id", "domain") if c in pos_df.columns]
    bb = bb.merge(pos_df[["position"] + meta_cols], on="position", how="left")

    if pos_range is not None:
        bb = bb[(bb["position"] >= pos_range[0]) & (bb["position"] <= pos_range[1])].copy()
    elif min_plddt is not None and "plddt" in bb.columns:
        filt = bb[bb["plddt"] >= min_plddt]
        if len(filt) >= 30:
            # Keep contiguous blocks of ordered residues (>= 8 aa) so stray 1-2 aa specks are omitted
            keep_pos = set()
            pos_list = filt["position"].astype(int).tolist()
            run: list[int] = []
            for p in pos_list:
                if not run or p <= run[-1] + 3:
                    run.append(p)
                else:
                    if len(run) >= 8:
                        keep_pos.update(range(run[0], run[-1] + 1))
                    run = [p]
            if len(run) >= 8:
                keep_pos.update(range(run[0], run[-1] + 1))
            if len(keep_pos) >= 25:
                bb = bb[bb["position"].isin(keep_pos)].copy()

    if bb.empty:
        return []

    bb = bb.sort_values("position").reset_index(drop=True)
    # Split into contiguous segments where position gap > 2 or CA-CA distance > 5.0 A
    segs: list[pd.DataFrame] = []
    start = 0
    xyz = bb[["x", "y", "z"]].to_numpy(dtype=float)
    pos_arr = bb["position"].to_numpy(dtype=int)
    for i in range(1, len(bb)):
        d = float(np.linalg.norm(xyz[i] - xyz[i - 1]))
        if (pos_arr[i] - pos_arr[i - 1] > 2) or (d > 5.5):
            if i - start >= 3:
                segs.append(bb.iloc[start:i].reset_index(drop=True))
            start = i
    if len(bb) - start >= 3:
        segs.append(bb.iloc[start:].reset_index(drop=True))
    return segs


def _build_ribbon_quads(
    seg: pd.DataFrame,
    color_fn,
    *,
    subdivisions: int = 5,
) -> tuple[list[np.ndarray], list[tuple[float, float, float, float]], list[np.ndarray]]:
    """Build shaded ribbon quads + face colors + normals for one contiguous backbone segment."""
    ca = seg[["x", "y", "z"]].to_numpy(dtype=float)
    n = len(ca)
    # Peptide plane guide vector (CA -> O), fallback to CA-CA binormal
    ox = seg["ox"].to_numpy(dtype=float)
    oy = seg["oy"].to_numpy(dtype=float)
    oz = seg["oz"].to_numpy(dtype=float)
    o_xyz = np.column_stack([ox, oy, oz])
    guides = np.zeros_like(ca)
    for i in range(n):
        if np.all(np.isfinite(o_xyz[i])):
            v = o_xyz[i] - ca[i]
        else:
            prev_i = max(0, i - 1)
            next_i = min(n - 1, i + 1)
            v = np.cross(ca[next_i] - ca[i], ca[i] - ca[prev_i])
        nrm = float(np.linalg.norm(v))
        guides[i] = v / nrm if nrm > 1e-6 else np.array([0.0, 0.0, 1.0])
        if i > 0 and float(np.dot(guides[i], guides[i - 1])) < 0:
            guides[i] = -guides[i]

    # Smooth ribbon guide slightly to eliminate high-frequency jitter in coils
    smooth_g = guides.copy()
    for i in range(1, n - 1):
        smooth_g[i] = 0.25 * guides[i - 1] + 0.5 * guides[i] + 0.25 * guides[i + 1]
    smooth_g = _normalize(smooth_g)

    ss_list = seg["secondary_structure"].fillna("coil").astype(str).tolist() if "secondary_structure" in seg.columns else ["coil"] * n
    pos_list = seg["position"].astype(int).tolist()

    # For helices, pull centerline slightly toward helix axis for smooth helical ribbon aesthetic
    ca_smooth = ca.copy()
    for i in range(1, n - 1):
        if ss_list[i] == "helix":
            ca_smooth[i] = 0.22 * ca[i - 1] + 0.56 * ca[i] + 0.22 * ca[i + 1]
        elif ss_list[i] == "sheet":
            ca_smooth[i] = 0.25 * ca[i - 1] + 0.50 * ca[i] + 0.25 * ca[i + 1]

    pts = _catmull_rom(ca_smooth, subdivisions=subdivisions)
    g_interp = _normalize(_catmull_rom(smooth_g, subdivisions=subdivisions))
    n_pts = len(pts)

    # Tangent along ribbon
    tang = np.zeros_like(pts)
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    tang[1:-1] = pts[2:] - pts[:-2]
    tang = _normalize(tang)

    # Width vector perpendicular to tangent in peptide plane
    w_vec = g_interp - np.sum(g_interp * tang, axis=1, keepdims=True) * tang
    w_vec = _normalize(w_vec)
    # Surface normal perpendicular to both tangent and width
    n_vec = _normalize(np.cross(tang, w_vec))

    # Map each interpolated point to its residue index
    res_idx = np.clip(np.round(np.arange(n_pts) / subdivisions).astype(int), 0, n - 1)

    # Compute half-widths per point (helix = wide ribbon, sheet = arrow ribbon, coil = sleek tube)
    widths = np.full(n_pts, 0.42, dtype=float)
    for k in range(n_pts):
        ri = int(res_idx[k])
        s = ss_list[ri]
        if s == "helix":
            widths[k] = 1.12
        elif s == "sheet":
            # Detect C-term arrowhead at end of beta-strand
            is_end = (ri == n - 1) or (ss_list[min(n - 1, ri + 1)] != "sheet")
            if is_end:
                frac = (k - ri * subdivisions) / max(subdivisions, 1)
                widths[k] = max(0.35, 1.55 * (1.0 - max(0.0, frac)))
            else:
                widths[k] = 1.02
        else:
            widths[k] = 0.42

    # Smooth width transitions slightly
    w_smooth = widths.copy()
    for k in range(1, n_pts - 1):
        w_smooth[k] = 0.25 * widths[k - 1] + 0.5 * widths[k] + 0.25 * widths[k + 1]

    left = pts - w_smooth[:, None] * w_vec
    right = pts + w_smooth[:, None] * w_vec

    # Build top + side thickness quads for clean 3D volume
    thick = 0.22
    left_top = left + thick * n_vec
    right_top = right + thick * n_vec
    left_bot = left - thick * n_vec
    right_bot = right - thick * n_vec

    quads: list[np.ndarray] = []
    colors: list[tuple[float, float, float, float]] = []
    normals: list[np.ndarray] = []

    for k in range(n_pts - 1):
        ri = int(res_idx[k])
        base_rgba = color_fn(pos_list[ri], seg.iloc[ri])
        # Top ribbon face
        quads.append(np.array([left_top[k], right_top[k], right_top[k + 1], left_top[k + 1]]))
        colors.append(base_rgba)
        normals.append(n_vec[k])
        # Bottom ribbon face (gives solid double-sided appearance from all angles)
        quads.append(np.array([right_bot[k], left_bot[k], left_bot[k + 1], right_bot[k + 1]]))
        colors.append(base_rgba)
        normals.append(-n_vec[k])
        # Ribbon edge strip (adds crisp depth cue)
        quads.append(np.array([right_bot[k], right_top[k], right_top[k + 1], right_bot[k + 1]]))
        colors.append(base_rgba)
        normals.append(w_vec[k])

    return quads, colors, normals


def render_ribbon_structure(
    ax: Any,
    atom_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    color_fn,
    *,
    pos_range: tuple[int, int] | None = None,
    min_plddt: float | None = 60.0,
    elev: float = 20.0,
    azim: float = 35.0,
    title: str = "",
    highlight_positions: dict[int, tuple[str, str]] | None = None,
    dna_df: pd.DataFrame | None = None,
) -> bool:
    """Render a shaded 3D protein ribbon diagram onto a Matplotlib 3D axes."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    segs = _extract_backbone_segments(atom_df, pos_df, pos_range=pos_range, min_plddt=min_plddt)
    if not segs:
        segs = _extract_backbone_segments(atom_df, pos_df, pos_range=None, min_plddt=None)
    if not segs:
        return False

    all_quads: list[np.ndarray] = []
    all_rgba: list[tuple[float, float, float, float]] = []
    all_normals: list[np.ndarray] = []
    all_pts: list[np.ndarray] = []

    for seg in segs:
        q, c, nrm = _build_ribbon_quads(seg, color_fn)
        all_quads.extend(q)
        all_rgba.extend(c)
        all_normals.extend(nrm)
        all_pts.append(seg[["x", "y", "z"]].to_numpy(dtype=float))

    # Compute Lambertian + ambient lighting relative to camera viewing direction
    el_r = np.deg2rad(elev)
    az_r = np.deg2rad(azim)
    cam_dir = np.array([np.cos(el_r) * np.cos(az_r), np.cos(el_r) * np.sin(az_r), np.sin(el_r)])
    light_dir = _normalize(cam_dir + np.array([0.25, -0.25, 0.55]))

    shaded_faces = []
    edge_colors = []
    for rgba, nrm in zip(all_rgba, all_normals):
        diff = abs(float(np.dot(nrm, light_dir)))
        shade = 0.42 + 0.58 * diff
        r = min(1.0, rgba[0] * shade)
        g = min(1.0, rgba[1] * shade)
        b = min(1.0, rgba[2] * shade)
        a = rgba[3] if len(rgba) > 3 else 1.0
        shaded_faces.append((r, g, b, a))
        edge_colors.append((r * 0.78, g * 0.78, b * 0.78, min(1.0, a * 0.6)))

    poly = Poly3DCollection(
        all_quads,
        facecolors=shaded_faces,
        edgecolors=edge_colors,
        linewidths=0.18,
        zsort="average",
    )
    ax.add_collection3d(poly)

    # Optional DNA double-helix backbone rendering (e.g. PDB 4MHG)
    if dna_df is not None and not dna_df.empty:
        for ch, grp in dna_df.groupby("chain"):
            p_atoms = grp[grp["atom_name"].isin(["P", "C4'"])].sort_values("position")
            p_only = grp[grp["atom_name"] == "P"].sort_values("position")
            use_d = p_only if len(p_only) >= 3 else p_atoms
            if len(use_d) >= 2:
                dxyz = use_d[["x", "y", "z"]].to_numpy(dtype=float)
                ax.plot(dxyz[:, 0], dxyz[:, 1], dxyz[:, 2], color="#475569", lw=2.8, alpha=0.75)
                all_pts.append(dxyz)

    # Optional labeled landmark spheres (e.g. ClinVar P/LP residues)
    if highlight_positions:
        ca_all = pd.concat(segs, ignore_index=True).set_index("position")
        for pos_i, (col_hex, lbl) in highlight_positions.items():
            if pos_i in ca_all.index:
                row = ca_all.loc[pos_i]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                ax.scatter(
                    [float(row["x"])],
                    [float(row["y"])],
                    [float(row["z"])],
                    s=46,
                    color=col_hex,
                    edgecolors="black",
                    linewidths=0.6,
                    zorder=10,
                )
                if lbl:
                    ax.text(
                        float(row["x"]) + 1.0,
                        float(row["y"]) + 1.0,
                        float(row["z"]) + 1.0,
                        lbl,
                        fontsize=7.2,
                        fontweight="bold",
                        color="#0f172a",
                    )

    pts_cat = np.vstack(all_pts)
    mid = 0.5 * (pts_cat.max(axis=0) + pts_cat.min(axis=0))
    span = float(np.max(pts_cat.max(axis=0) - pts_cat.min(axis=0))) * 0.44
    span = max(span, 5.0)
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(mid[2] - span, mid[2] + span)
    try:
        ax.set_box_aspect([1.0, 1.0, 1.0])
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=2)
    return True
