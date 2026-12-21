"""Official Fowler Lab color palette for DMS scores, ClinVar classes, clusters, and domains."""

from __future__ import annotations

from typing import Any

# Exact Fowler Lab clinical classification hex colors
# Rule: combined B/LB uses Benign (#1D7AAB); combined P/LP uses Pathogenic (#CA7682)
CLINVAR_COLORS: dict[str, str] = {
    "Pathogenic": "#CA7682",
    "Pathogenic*": "#CA7682",
    "P": "#CA7682",
    "P/LP": "#CA7682",
    "Likely Pathogenic": "#E6B1B8",
    "Likely Pathogenic*": "#E6B1B8",
    "Likely pathogenic": "#E6B1B8",
    "LP": "#E6B1B8",
    "Benign": "#1D7AAB",
    "Benign*": "#1D7AAB",
    "B": "#1D7AAB",
    "B/LB": "#1D7AAB",
    "Likely Benign": "#63A1C4",
    "Likely Benign*": "#63A1C4",
    "Likely benign": "#63A1C4",
    "LB": "#63A1C4",
    "Uncertain significance": "#A0A0A0",
    "VUS": "#A0A0A0",
    "No Classification": "#A0A0A0",
    "Combined LR is not <0.5 or >2": "#A0A0A0",
    "Model not applied": "#A0A0A0",
    "No evidence": "#E0E0E0",
    "Conflicting": "#808080",
    "Conflicting evidence": "#808080",
    "Other": "#A0A0A0",
}

# Reclassification transition palette
RECLASS_COLORS: dict[str, str] = {
    "Pathogenic to Benign": "#CA7682",
    "Benign to Pathogenic": "#7AB5D1",
    "Pathogenic to Pathogenic": "#B85F6E",
    "Benign to Benign": "#5C9EBD",
    "Benign to Uncertain": "#6FA6C5",
    "Pathogenic to Uncertain": "#C27B87",
    "Benign to Conflicting": "#80B3CC",
    "Pathogenic to Conflicting": "#CC8A94",
    "Benign to No Evidence": "#92C1D6",
    "Pathogenic to No Evidence": "#D29AA3",
}

# Official 25-stop diverging ramp (-12 deepest blue -> 0 neutral -> +12 near-black wine red)
SCORE_RAMP_NEG: list[str] = [
    "#176082",  # -12 deepest blue
    "#1D7AAB",  # -11 deep steel blue
    "#4B91A6",  # -10 medium steel blue
    "#63A1C4",  # -9 sky blue
    "#7AB5D1",  # -8 soft blue-gray
    "#99C8DC",  # -7 light blue-gray
    "#B8DCE8",  # -6 very light blue
    "#D0E8F0",  # -5 icy pale blue
    "#E4F1F6",  # -4 faint pale blue
    "#EDF6FA",  # -3 hint of blue
    "#F4F9FC",  # -2 nearly white blue
    "#F9FCFE",  # -1 even paler blue
]

SCORE_RAMP_POS: list[str] = [
    "#F7E4E7",  # +1 very pale pink
    "#F0D0D5",  # +2 pale dusty pink
    "#E6B1B8",  # +3 blush pink
    "#D68F99",  # +4 dusty rose
    "#CA7682",  # +5 muted rose
    "#B85C6B",  # +6 deeper rose
    "#A84957",  # +7 muted wine
    "#943744",  # +8 rich berry red
    "#7F2936",  # +9 burgundy
    "#671B28",  # +10 dark wine red
    "#520F1C",  # +11 deeper red
    "#3A060D",  # +12 near black red
]

NEUTRAL_GRAY = "#E0E0E0"
SILVER_GRAY = "#A0A0A0"
WT_WHITE = "#FAF9FA"

# Full continuous ramp (25 stops with crisp near-white WT center; missing data uses #E0E0E0)
FOWLER_SCORE_STOPS: list[str] = SCORE_RAMP_NEG + [WT_WHITE] + SCORE_RAMP_POS

# Distinct categorical cluster palette (orthogonal to the blue-white-wine score ramp)
# Ordered for high contrast, colorblind legibility, white-label readability, and visibility on gray 3D ribbons
CLUSTER_PALETTE_BY_K: dict[int, list[str]] = {
    3: ["#1A936F", "#E08E1B", "#7353BA"],
    4: ["#1A936F", "#E08E1B", "#7353BA", "#C23B8A"],
    5: ["#1A936F", "#739E2B", "#E08E1B", "#7353BA", "#C23B8A"],
    6: ["#1A936F", "#739E2B", "#E08E1B", "#C95B2B", "#7353BA", "#C23B8A"],
    7: ["#1A936F", "#3E7C88", "#739E2B", "#E08E1B", "#C95B2B", "#7353BA", "#C23B8A"],
    8: ["#1A936F", "#3E7C88", "#739E2B", "#E08E1B", "#C95B2B", "#7353BA", "#C23B8A", "#6E5A4F"],
}

# Domain palette derived from the Fowler Lab palette
DOMAIN_PALETTE: list[str] = [
    "#1D7AAB",  # deep steel blue
    "#99C8DC",  # light blue-gray (good for linker)
    "#943744",  # rich berry red
    "#63A1C4",  # sky blue
    "#CA7682",  # muted rose
    "#4B91A6",  # medium steel blue
    "#671B28",  # dark wine red
    "#7AB5D1",  # soft blue-gray
]


def get_fowler_diverging_cmap(*, bad_color: str = NEUTRAL_GRAY) -> Any:
    """Return a Matplotlib LinearSegmentedColormap matching the 25-stop Fowler Lab scale."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("fowler_diverging", FOWLER_SCORE_STOPS, N=256)
    return cmap.with_extremes(bad=bad_color)


def get_cluster_colors(k: int) -> list[str]:
    if k in CLUSTER_PALETTE_BY_K:
        return list(CLUSTER_PALETTE_BY_K[k])
    base = CLUSTER_PALETTE_BY_K[8]
    return [base[i % len(base)] for i in range(k)]
