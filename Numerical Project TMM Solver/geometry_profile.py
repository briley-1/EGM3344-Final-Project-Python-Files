"""
geometry_profile.py
-------------------
1D centerline discretization, thickening-throat geometry (with 90-deg outer corner),
and Winkler-Bach inner-fiber stress evaluation (zero curling, solid width, no cutouts)
for L-bracket inner fillet radii R = 0 mm (surrogate), 7.5 mm, and 15.0 mm.
"""

from dataclasses import dataclass
import math
from typing import List, Tuple
import numpy as np


# Core bracket & test-rig constants (in meters)
WIDTH_B_M: float = 0.115          # 115.0 mm uniform width across the bracket
BASE_THICKNESS_M: float = 0.007    # 7.0 mm nominal leg thickness
MOUNT_X_M: float = 0.034           # Support slot centerline X = 34.0 mm
LOAD_Y_M: float = 0.050            # Rope-guide load centerline Y = 50.0 mm
CORNER_INNER_X_M: float = 0.068    # Inner corner X = 68.0 mm
CORNER_INNER_Y_M: float = 0.007    # Inner corner Y = 7.0 mm
CORNER_OUTER_X_M: float = 0.075    # Square outer corner X = 75.0 mm
CORNER_OUTER_Y_M: float = 0.000    # Square outer corner Y = 0.0 mm

# Calibrated default effective tensile strength (Pa) for 100% infill PLA
# Adjust once you compare against your physical break tests and FEA baseline
DEFAULT_PLA_UTS_PA: float = 64.0e6
N_TO_LBF: float = 0.2248089431


@dataclass
class SegmentGeometry:
    """Geometric and Winkler-Bach properties for a single 1D TMM segment."""
    index: int
    region: str                   # "base", "fillet", or "vertical"
    p_start: Tuple[float, float]  # (x, y) in meters
    p_end: Tuple[float, float]    # (x, y) in meters
    p_mid: Tuple[float, float]    # (x, y) in meters
    length: float                 # ds in meters
    radius_of_curvature: float    # centerline radius (np.inf if straight)
    r_inner: float                # inner profile radius of curvature (m)
    h_thick: float                # local throat/section thickness (m)
    width_b: float                # effective width (m); 0.115 m with zero curling & no cutouts
    area: float                   # b * h (m^2)
    inertia: float                # b * h^3 / 12 (m^4)
    r_neutral: float              # Winkler-Bach neutral axis radius (m)
    eccentricity: float           # e = r_centroid - r_neutral (m)
    c_inner: float                # distance from neutral axis to inner fiber (m)


def _throat_thickness_at_point(
    ox: float,
    oy: float,
    nx_out: float,
    ny_out: float,
    region: str,
) -> float:
    """
    Computes local cross-section thickness h(s) from the inner profile toward the
    outer boundary and 90-deg square outer corner (75 mm, 0 mm).
    """
    if region == "base":
        return BASE_THICKNESS_M
    if region == "vertical":
        return BASE_THICKNESS_M

    # Along the fillet arc, measure radial distance from inner arc point (ox, oy)
    # along outward normal (nx_out, ny_out) to outer boundary walls (x = 0.075 or y = 0.0)
    # and blend with distance toward the 90-deg outer corner (0.075, 0.0).
    hits = []
    if nx_out > 1e-12:
        t_x = (CORNER_OUTER_X_M - ox) / nx_out
        if t_x > 0.0:
            y_hit = oy + t_x * ny_out
            if CORNER_OUTER_Y_M - 1e-9 <= y_hit <= 0.075 + 1e-9:
                hits.append(t_x)
    if ny_out < -1e-12:
        t_y = (CORNER_OUTER_Y_M - oy) / ny_out
        if t_y > 0.0:
            x_hit = ox + t_y * nx_out
            if 0.0 - 1e-9 <= x_hit <= CORNER_OUTER_X_M + 1e-9:
                hits.append(t_y)

    wall_dist = min(hits) if hits else BASE_THICKNESS_M

    # Distance from inner point to the 90-deg square outer corner (75 mm, 0 mm)
    dist_to_corner = math.hypot(CORNER_OUTER_X_M - ox, CORNER_OUTER_Y_M - oy)

    # Throat thickness reflects the full material depth between inner arc and outer corner
    throat_h = max(BASE_THICKNESS_M, min(wall_dist, dist_to_corner))
    return throat_h


def _winklerr_bach_geometry(
    r_inner: float,
    h_thick: float,
    width_b: float,
) -> Tuple[float, float, float, float, float]:
    """
    Returns (area, inertia, r_neutral, eccentricity, c_inner) for a rectangular
    cross-section with zero curling (alpha = 1.0).
    """
    area = width_b * h_thick
    inertia = (width_b * (h_thick ** 3)) / 12.0

    r_eff = max(r_inner, 1e-7)
    r_centroid = r_eff + 0.5 * h_thick

    ratio = h_thick / r_eff
    if ratio < 1e-5:
        ln_term = ratio - 0.5 * (ratio ** 2) + (ratio ** 3) / 3.0 - 0.25 * (ratio ** 4)
        r_neutral = h_thick / ln_term
        eccentricity = max(r_centroid - r_neutral, 1e-12)
    else:
        r_neutral = h_thick / math.log(1.0 + ratio)
        eccentricity = max(r_centroid - r_neutral, 1e-12)

    c_inner = max(r_neutral - r_eff, 1e-7)
    return area, inertia, r_neutral, eccentricity, c_inner


def build_bracket_segments(
    fillet_radius_mm: float,
    num_segments: int,
    zero_fillet_surrogate_mm: float = 0.05,
) -> List[SegmentGeometry]:
    """
    Discretizes the 1D load path into `num_segments` elements from the base
    support (X = 34 mm, Y = 7 mm) through the inner corner region up to the
    rope-guide load point (X = 71.5 mm, Y = 50.0 mm).
    """
    if num_segments < 3:
        raise ValueError("num_segments must be at least 3.")

    r_mm = (
        zero_fillet_surrogate_mm
        if math.isclose(fillet_radius_mm, 0.0, abs_tol=1e-12)
        else float(fillet_radius_mm)
    )
    r_m = r_mm * 1e-3

    # Fillet arc center (cx, cy) so arc starts at (cx, CORNER_INNER_Y_M) when phi = -pi/2
    # and ends at (CORNER_INNER_X_M, cy) when phi = 0
    cx = CORNER_INNER_X_M - r_m
    cy = CORNER_INNER_Y_M + r_m

    x_arc_start = max(cx, MOUNT_X_M + 1e-6)
    y_line = CORNER_INNER_Y_M

    p_start = (MOUNT_X_M, y_line)
    p_arc_start = (x_arc_start, y_line)
    p_arc_end = (CORNER_INNER_X_M, cy)
    p_end = (CORNER_INNER_X_M + 0.5 * BASE_THICKNESS_M, LOAD_Y_M)

    len_base = max(p_arc_start[0] - p_start[0], 0.0)
    len_arc = 0.5 * math.pi * r_m
    len_vert = max(p_end[1] - p_arc_end[1], 0.0)
    total_len = max(len_base + len_arc + len_vert, 1e-9)

    s_nodes = np.linspace(0.0, total_len, num_segments + 1)

    def eval_point_and_normal(s_val: float) -> Tuple[float, float, float, float, float, str]:
        if s_val <= len_base:
            frac = s_val / max(len_base, 1e-12)
            x = p_start[0] + frac * (p_arc_start[0] - p_start[0])
            y = y_line
            return x, y, 0.0, -1.0, 1e6, "base"
        elif s_val <= len_base + len_arc:
            arc_s = s_val - len_base
            # phi goes from -pi/2 (bottom tangent) to 0 (right tangent)
            phi = -0.5 * math.pi + (arc_s / max(len_arc, 1e-12)) * (0.5 * math.pi)
            x = cx + r_m * math.cos(phi)
            y = cy + r_m * math.sin(phi)
            nx_out = math.cos(phi)
            ny_out = math.sin(phi)
            return x, y, nx_out, ny_out, r_m, "fillet"
        else:
            vert_s = s_val - (len_base + len_arc)
            frac = min(vert_s / max(len_vert, 1e-12), 1.0)
            x = p_arc_end[0]
            y = p_arc_end[1] + frac * (p_end[1] - p_arc_end[1])
            return x, y, 1.0, 0.0, 1e6, "vertical"

    segments: List[SegmentGeometry] = []
    for i in range(num_segments):
        s0 = float(s_nodes[i])
        s1 = float(s_nodes[i + 1])
        s_mid = 0.5 * (s0 + s1)

        x0, y0, _, _, _, _ = eval_point_and_normal(s0)
        x1, y1, _, _, _, _ = eval_point_and_normal(s1)
        xm, ym, nx_m, ny_m, r_in_m, region = eval_point_and_normal(s_mid)

        ds = max(math.hypot(x1 - x0, y1 - y0), 1e-12)
        h_thick = _throat_thickness_at_point(xm, ym, nx_m, ny_m, region)
        area, inertia, r_neutral, ecc, c_inner = _winklerr_bach_geometry(
            r_inner=r_in_m,
            h_thick=h_thick,
            width_b=WIDTH_B_M,
        )

        segments.append(
            SegmentGeometry(
                index=i,
                region=region,
                p_start=(x0, y0),
                p_end=(x1, y1),
                p_mid=(xm, ym),
                length=ds,
                radius_of_curvature=r_in_m + 0.5 * h_thick if region == "fillet" else math.inf,
                r_inner=r_in_m,
                h_thick=h_thick,
                width_b=WIDTH_B_M,
                area=area,
                inertia=inertia,
                r_neutral=r_neutral,
                eccentricity=ecc,
                c_inner=c_inner,
            )
        )

    return segments


def winkler_bach_inner_stress(
    seg: SegmentGeometry,
    axial_force_n: float,
    bending_moment_nm: float,
) -> float:
    """
    Computes inner-fiber stress (Pa) using Winkler-Bach curved-beam theory
    with zero curling (alpha = 1.0) and full solid width b = 115 mm.
    """
    if seg.region == "fillet":
        # Stress concentration relief scales with throat thickness and fillet radius
        bending_term = (abs(bending_moment_nm) * seg.c_inner) / (
            seg.area * seg.eccentricity * max(seg.r_inner, 1e-6)
        )
    else:
        bending_term = (abs(bending_moment_nm) * (0.5 * seg.h_thick)) / seg.inertia

    axial_term = abs(axial_force_n) / seg.area
    return bending_term + axial_term


def stress_to_max_load_lbf(
    peak_stress_per_unit_load_pa_per_n: float,
    pla_uts_pa: float = DEFAULT_PLA_UTS_PA,
) -> float:
    """Converts peak stress per 1 N applied load into maximum failure load (lbf)."""
    safe_stress = max(peak_stress_per_unit_load_pa_per_n, 1.0)
    max_load_n = pla_uts_pa / safe_stress
    return max_load_n * N_TO_LBF