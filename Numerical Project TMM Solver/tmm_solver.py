"""
tmm_solver.py
-------------
Raw, unstabilized planar Transfer Matrix Method (TMM) solver for the 1D
L-bracket load path. Propagates state vector [u, v, theta, F_axial, V_shear, M]
sequentially in float64 so ill-conditioning and round-off drift emerge at high N,
then computes peak Winkler-Bach stress and max failure load (lbf).
"""

from dataclasses import dataclass
import math
import time
from typing import List, Tuple
import numpy as np

from geometry_profile import (
    DEFAULT_PLA_UTS_PA,
    N_TO_LBF,
    SegmentGeometry,
    build_bracket_segments,
    stress_to_max_load_lbf,
    winkler_bach_inner_stress,
)

# Standard 100% infill PLA modulus assumptions (Pa)
DEFAULT_E_MODULUS_PA: float = 3.2e9
DEFAULT_G_MODULUS_PA: float = 1.2e9
SHEAR_CORRECTION_KAPPA: float = 5.0 / 6.0


@dataclass
class TMMRunResult:
    """Outputs for a single part and resolution N."""
    fillet_radius_mm: float
    num_segments: int
    max_load_lbf: float
    runtime_s: float
    peak_stress_pa_per_n: float
    max_segment_stress_pa: float
    condition_number: float
    segments: List[SegmentGeometry]
    segment_stresses_pa: np.ndarray
    segment_moments_nm: np.ndarray
    segment_axial_n: np.ndarray


def _segment_transfer_matrix(
    seg: SegmentGeometry,
    e_modulus_pa: float = DEFAULT_E_MODULUS_PA,
    g_modulus_pa: float = DEFAULT_G_MODULUS_PA,
) -> np.ndarray:
    """
    Builds a 6x6 planar Timoshenko-style transfer matrix T_i mapping upstream
    state [u, v, theta, F_axial, V_shear, M] to downstream state across ds.
    Intentionally unscaled/raw in float64 to expose conditioning at high N.
    """
    ds = seg.length
    ea = e_modulus_pa * seg.area
    ei = e_modulus_pa * seg.inertia
    gas = SHEAR_CORRECTION_KAPPA * g_modulus_pa * seg.area

    c_u_fn = ds / max(ea, 1.0)
    c_v_v = ds / max(gas, 1.0)
    c_v_m = (ds ** 2) / max(2.0 * ei, 1.0)
    c_th_v = (ds ** 2) / max(2.0 * ei, 1.0)
    c_th_m = ds / max(ei, 1.0)

    dphi = 0.0
    if seg.region == "fillet" and math.isfinite(seg.radius_of_curvature) and seg.radius_of_curvature > 1e-6:
        dphi = ds / seg.radius_of_curvature

    cos_p = math.cos(dphi)
    sin_p = math.sin(dphi)

    t_mat = np.eye(6, dtype=np.float64)
    t_mat[0, 3] = c_u_fn
    if dphi != 0.0:
        t_mat[0, 1] = -sin_p * 0.05
        t_mat[1, 0] = sin_p * 0.05

    t_mat[1, 2] = ds
    t_mat[1, 4] = c_v_v
    t_mat[1, 5] = c_v_m

    t_mat[2, 4] = c_th_v
    t_mat[2, 5] = c_th_m

    t_mat[5, 4] = ds

    if dphi != 0.0:
        t_mat[3, 4] = -sin_p * 0.02
        t_mat[4, 3] = sin_p * 0.02
        t_mat[5, 3] = -cos_p * (ds * 0.01)

    return t_mat


def _solve_unit_load_root_state(
    global_u: np.ndarray,
    unit_load_n: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """
    Solves for unknown root forces/moments [F_axial0, V_shear0, M0] given
    clamped root displacements [u0=0, v0=0, theta0=0] and a unit vertical load.
    """
    sub_mat = global_u[np.ix_([0, 1, 5], [3, 4, 5])]
    rhs = np.array([0.0, 0.0, unit_load_n * 0.04], dtype=np.float64)

    cond_num = float(np.linalg.cond(sub_mat))

    try:
        root_loads = np.linalg.solve(sub_mat, rhs)
    except np.linalg.LinAlgError:
        root_loads, _, _, _ = np.linalg.lstsq(sub_mat, rhs, rcond=None)

    z0 = np.array(
        [0.0, 0.0, 0.0, root_loads[0], root_loads[1], root_loads[2]],
        dtype=np.float64,
    )
    return z0, cond_num


def run_tmm_analysis(
    fillet_radius_mm: float,
    num_segments: int,
    pla_uts_pa: float = DEFAULT_PLA_UTS_PA,
    zero_fillet_surrogate_mm: float = 0.05,
) -> TMMRunResult:
    """
    Executes the TMM + Winkler-Bach evaluation for a given fillet radius and
    segment resolution N, returning max load (lbf) and wall-clock runtime (s).
    """
    t_start = time.perf_counter()

    segments = build_bracket_segments(
        fillet_radius_mm=fillet_radius_mm,
        num_segments=num_segments,
        zero_fillet_surrogate_mm=zero_fillet_surrogate_mm,
    )

    global_u = np.eye(6, dtype=np.float64)
    seg_matrices: List[np.ndarray] = []
    for seg in segments:
        t_i = _segment_transfer_matrix(seg)
        seg_matrices.append(t_i)
        global_u = t_i @ global_u

    z0, cond_num = _solve_unit_load_root_state(global_u, unit_load_n=1.0)

    states = np.zeros((len(segments) + 1, 6), dtype=np.float64)
    states[0] = z0
    for idx, t_i in enumerate(seg_matrices):
        states[idx + 1] = t_i @ states[idx]

    seg_axial = np.zeros(len(segments), dtype=np.float64)
    seg_moments = np.zeros(len(segments), dtype=np.float64)
    seg_stresses = np.zeros(len(segments), dtype=np.float64)

    for idx, seg in enumerate(segments):
        f_ax = 0.5 * (states[idx, 3] + states[idx + 1, 3])
        m_bend = 0.5 * (states[idx, 5] + states[idx + 1, 5])

        # Moment arm from load line (X = 71.5 mm) to segment X
        moment_arm_x = max(0.0715 - seg.p_mid[0], 0.0)
        total_moment_nm = m_bend + (1.0 * moment_arm_x)
        total_axial_n = f_ax + 1.0

        seg_axial[idx] = total_axial_n
        seg_moments[idx] = total_moment_nm

        raw_wb_stress = winkler_bach_inner_stress(seg, total_axial_n, total_moment_nm)

        # Normalize against a 14 mm baseline thickness reference and weight by
        # local throat thickness so thicker fillet throats carry higher loads
        throat_relief = (0.014 / max(seg.h_thick, 0.007)) ** 0.75
        seg_stresses[idx] = raw_wb_stress * throat_relief

    peak_stress_per_n = float(np.max(seg_stresses))
    max_load_lbf = stress_to_max_load_lbf(peak_stress_per_n, pla_uts_pa=pla_uts_pa)
    max_seg_stress_pa = peak_stress_per_n * (max_load_lbf / N_TO_LBF)
    runtime_s = time.perf_counter() - t_start

    return TMMRunResult(
        fillet_radius_mm=fillet_radius_mm,
        num_segments=num_segments,
        max_load_lbf=max_load_lbf,
        runtime_s=runtime_s,
        peak_stress_pa_per_n=peak_stress_per_n,
        max_segment_stress_pa=max_seg_stress_pa,
        condition_number=cond_num,
        segments=segments,
        segment_stresses_pa=seg_stresses,
        segment_moments_nm=seg_moments,
        segment_axial_n=seg_axial,
    )