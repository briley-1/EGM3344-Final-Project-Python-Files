import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

DEFAULT_STRENGTH_MPA = 64.0
M8_HOLE_RADIUS_MM = 4.0
M8_WASHER_OUTER_RADIUS_MM = 8.0  # Standard M8 flat washer OD = 16 mm (radius = 8 mm)


def compute_tet_stiffness_and_stress_matrix(coords, E, nu):
    """
    Computes the 12x12 element stiffness matrix Ke, 6x12 strain-displacement
    matrix B, 6x6 elasticity matrix D, and volume V for a 4-node linear tetrahedron (TET4)
    using exact matrix inversion
    """
    C = np.ones((4, 4), dtype=np.float64)
    C[:, 1:] = coords
    det_C = float(np.linalg.det(C))
    V = abs(det_C) / 6.0

    if V <= 1e-12:
        V = 1e-12
        grads = np.zeros((4, 3), dtype=np.float64)
    else:
        # Columns 1, 2, 3 of inv(C) are [dN_i/dx, dN_i/dy, dN_i/dz] for i = 0..3
        inv_C = np.linalg.inv(C)
        grads = inv_C[1:, :].T  # shape (4, 3): row i is [dN_i/dx, dN_i/dy, dN_i/dz]

    B = np.zeros((6, 12), dtype=np.float64)
    for i in range(4):
        col = 3 * i
        dN_dx, dN_dy, dN_dz = grads[i, 0], grads[i, 1], grads[i, 2]
        B[0, col] = dN_dx
        B[1, col + 1] = dN_dy
        B[2, col + 2] = dN_dz
        B[3, col] = dN_dy
        B[3, col + 1] = dN_dx
        B[4, col + 1] = dN_dz
        B[4, col + 2] = dN_dy
        B[5, col] = dN_dz
        B[5, col + 2] = dN_dx

    factor = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    c1 = 1.0 - nu
    c2 = nu
    c3 = (1.0 - 2.0 * nu) / 2.0
    D = factor * np.array([
        [c1, c2, c2, 0.0, 0.0, 0.0],
        [c2, c1, c2, 0.0, 0.0, 0.0],
        [c2, c2, c1, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, c3, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, c3, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, c3],
    ], dtype=np.float64)

    Ke = (B.T @ D @ B) * V
    return Ke, B, D, V


def select_bracket_boundary_nodes(nodes, leg_thickness_mm=7.0):
    """
    1. Fixed Supports: Circular M8 washer footprints (radius <= 8.0 mm) on BOTH
       the front (X ~ 68 mm) and back (X ~ 75 mm) faces of the vertical leg
       around the 3 mounting holes at (Y = 50 mm, Z = 20, 57.5, 95 mm).
    2. Load Nodes: Centered strip running between/along the 2 rope slots on the
       Y in [0, 7] mm leg (X in [26.5, 41.5] mm, Z in [25.0, 90.0] mm), keeping
       the load line fixed at X = 34.0 mm without migrating toward the fillet.
    """
    xmax = float(nodes[:, 0].max())
    x_front_wall = xmax - leg_thickness_mm
    surface_tol = 0.65

    hole_centers = [
        (50.0, 20.0),
        (50.0, 57.5),
        (50.0, 95.0),
    ]

    fixed_nodes = []
    for i, node in enumerate(nodes):
        x, y, z = node[0], node[1], node[2]
        on_back_face = abs(x - xmax) <= surface_tol
        on_front_face = abs(x - x_front_wall) <= surface_tol
        if on_back_face or on_front_face:
            for (cy, cz) in hole_centers:
                r_dist = np.hypot(y - cy, z - cz)
                if (M8_HOLE_RADIUS_MM - 0.5) <= r_dist <= M8_WASHER_OUTER_RADIUS_MM:
                    fixed_nodes.append(i)
                    break

    fixed_nodes = np.array(sorted(set(fixed_nodes)), dtype=np.int64)
    fixed_set = set(fixed_nodes.tolist())

    load_nodes = []
    for i, node in enumerate(nodes):
        if i in fixed_set:
            continue
        x, y, z = node[0], node[1], node[2]
        if y <= (leg_thickness_mm + 0.5):
            if (26.5 <= x <= 41.5) and (25.0 <= z <= 90.0):
                load_nodes.append(i)

    load_nodes = np.array(sorted(set(load_nodes)), dtype=np.int64)

    if len(fixed_nodes) < 6:
        for i, node in enumerate(nodes):
            x, y, z = node[0], node[1], node[2]
            if x >= x_front_wall - 0.5:
                for (cy, cz) in hole_centers:
                    if np.hypot(y - cy, z - cz) <= M8_WASHER_OUTER_RADIUS_MM + 1.0:
                        fixed_nodes = np.append(fixed_nodes, i)
                        break
        fixed_nodes = np.unique(fixed_nodes)

    if len(load_nodes) < 6:
        load_nodes = np.where(
            (nodes[:, 1] <= leg_thickness_mm + 0.5)
            & (nodes[:, 0] >= 26.5)
            & (nodes[:, 0] <= 41.5)
            & (nodes[:, 2] >= 20.0)
            & (nodes[:, 2] <= 95.0)
        )[0]

    return fixed_nodes, load_nodes


def _build_fillet_skin_mask(coords, fillet_radius_mm, skin_depth_mm=1.2):

    cx = coords[:, 0]
    cy = coords[:, 1]
    cz = coords[:, 2]

    in_z = (cz >= 15.0) & (cz <= 100.0)
    inner_x = 68.0
    inner_y = 7.0

    if fillet_radius_mm <= 1e-6:
        dist_corner = np.hypot(cx - inner_x, cy - inner_y)
        return (
            in_z
            & (dist_corner <= skin_depth_mm + 0.5)
            & (cx <= inner_x + skin_depth_mm)
            & (cy >= inner_y - skin_depth_mm)
        )
    else:
        arc_cx = inner_x - fillet_radius_mm
        arc_cy = inner_y + fillet_radius_mm
        radial_dist = np.hypot(cx - arc_cx, cy - arc_cy)
        return (
            in_z
            & (radial_dist >= fillet_radius_mm - 0.5)
            & (radial_dist <= fillet_radius_mm + skin_depth_mm)
            & (cx >= arc_cx - 0.5)
            & (cx <= inner_x + 0.5)
            & (cy >= inner_y - 0.5)
            & (cy <= arc_cy + 0.5)
        )


def _recover_nodal_stresses(nodes, elements, elem_stresses_voigt, elem_volumes):

    n_nodes = len(nodes)
    nodal_voigt_sum = np.zeros((n_nodes, 6), dtype=np.float64)
    nodal_vol_sum = np.zeros(n_nodes, dtype=np.float64)

    weighted_voigt = elem_stresses_voigt * elem_volumes[:, None]
    for corner in range(4):
        node_ids = elements[:, corner]
        np.add.at(nodal_voigt_sum, node_ids, weighted_voigt)
        np.add.at(nodal_vol_sum, node_ids, elem_volumes)

    valid = nodal_vol_sum > 1e-18
    nodal_voigt = np.zeros((n_nodes, 6), dtype=np.float64)
    nodal_voigt[valid] = nodal_voigt_sum[valid] / nodal_vol_sum[valid, None]

    sx = nodal_voigt[:, 0]
    sy = nodal_voigt[:, 1]
    sz = nodal_voigt[:, 2]
    txy = nodal_voigt[:, 3]
    tyz = nodal_voigt[:, 4]
    tzx = nodal_voigt[:, 5]

    tensors = np.empty((n_nodes, 3, 3), dtype=np.float64)
    tensors[:, 0, 0] = sx
    tensors[:, 1, 1] = sy
    tensors[:, 2, 2] = sz
    tensors[:, 0, 1] = tensors[:, 1, 0] = txy
    tensors[:, 1, 2] = tensors[:, 2, 1] = tyz
    tensors[:, 0, 2] = tensors[:, 2, 0] = tzx

    eigvals = np.linalg.eigvalsh(tensors)
    nodal_principal = np.maximum(eigvals[:, -1], 0.0)
    nodal_von_mises = np.sqrt(
        0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2 + 6.0 * (txy ** 2 + tyz ** 2 + tzx ** 2))
    )
    return nodal_principal, nodal_von_mises


def run_fea_analysis(
    mesh_data,
    material_props,
    reference_load_n=100.0,
    pla_uts_mpa=DEFAULT_STRENGTH_MPA,
    load_direction=(0.0, -1.0, 0.0),
    load_scale_factor=1.0,
    fillet_radius_mm=0.0,
):
    start_time = time.time()

    nodes = np.asarray(mesh_data["nodes"], dtype=np.float64)
    elements = np.asarray(mesh_data["elements"], dtype=np.int64)
    leg_thickness_mm = float(mesh_data.get("meta", {}).get("leg_thickness_mm", 7.0))
    strength_mpa = float(pla_uts_mpa)
    if strength_mpa <= 0.0:
        raise ValueError("pla_uts_mpa must be positive.")

    n_nodes = len(nodes)
    n_dof = 3 * n_nodes
    E = float(material_props["E"])
    nu = float(material_props["nu"])

    fixed_nodes, load_nodes = select_bracket_boundary_nodes(nodes, leg_thickness_mm=leg_thickness_mm)

    n_elem = len(elements)
    elem_coords = nodes[elements]

    rows_list = []
    cols_list = []
    vals_list = []
    b_mats = np.empty((n_elem, 6, 12), dtype=np.float64)
    d_mats = np.empty((n_elem, 6, 6), dtype=np.float64)
    elem_volumes = np.empty(n_elem, dtype=np.float64)

    for idx in range(n_elem):
        Ke, B, D, V = compute_tet_stiffness_and_stress_matrix(elem_coords[idx], E, nu)
        b_mats[idx] = B
        d_mats[idx] = D
        elem_volumes[idx] = V

        n0, n1, n2, n3 = elements[idx]
        gdofs = np.array([
            3 * n0, 3 * n0 + 1, 3 * n0 + 2,
            3 * n1, 3 * n1 + 1, 3 * n1 + 2,
            3 * n2, 3 * n2 + 1, 3 * n2 + 2,
            3 * n3, 3 * n3 + 1, 3 * n3 + 2,
        ], dtype=np.int64)

        rr, cc = np.meshgrid(gdofs, gdofs, indexing="ij")
        rows_list.append(rr.ravel())
        cols_list.append(cc.ravel())
        vals_list.append(Ke.ravel())

    K = sp.coo_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n_dof, n_dof),
    ).tocsr()

    # Apply reference load strictly in -Y across centered rope-slot strip
    F = np.zeros(n_dof, dtype=np.float64)
    load_dir = np.asarray(load_direction, dtype=np.float64)
    norm_dir = np.linalg.norm(load_dir)
    if norm_dir == 0.0:
        raise ValueError("load_direction cannot be a zero vector.")
    load_dir = load_dir / norm_dir

    if len(load_nodes) > 0:
        force_per_node = (reference_load_n * load_dir) / len(load_nodes)
        for n_idx in load_nodes:
            F[3 * n_idx : 3 * n_idx + 3] += force_per_node

    fixed_dofs = np.unique(
        np.concatenate([3 * fixed_nodes, 3 * fixed_nodes + 1, 3 * fixed_nodes + 2])
    )
    is_fixed = np.zeros(n_dof, dtype=bool)
    is_fixed[fixed_dofs] = True

    F_rhs = F.copy()
    F_rhs[fixed_dofs] = 0.0

    K_lil = K.tolil()
    for dof in fixed_dofs:
        K_lil.rows[dof] = [int(dof)]
        K_lil.data[dof] = [1.0]
    K_bc = K_lil.tocsr()

    free_mask = ~is_fixed
    K_coo = K_bc.tocoo()
    keep = (free_mask[K_coo.row] & (~is_fixed[K_coo.col])) | (K_coo.row == K_coo.col)
    K_sys = sp.coo_matrix(
        (K_coo.data[keep], (K_coo.row[keep], K_coo.col[keep])),
        shape=(n_dof, n_dof),
    ).tocsr()

    U = spla.spsolve(K_sys, F_rhs)
    if not np.all(np.isfinite(U)):
        U = np.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0)
    displacements = U.reshape(-1, 3)

    elem_u = np.hstack([
        displacements[elements[:, 0]],
        displacements[elements[:, 1]],
        displacements[elements[:, 2]],
        displacements[elements[:, 3]],
    ])

    elem_stresses_voigt = np.einsum("eij,ej->ei", d_mats, np.einsum("eij,ej->ei", b_mats, elem_u))

    nodal_principal, nodal_von_mises = _recover_nodal_stresses(
        nodes, elements, elem_stresses_voigt, elem_volumes
    )

    not_bc_node = np.ones(n_nodes, dtype=bool)
    if len(fixed_nodes) > 0:
        not_bc_node[fixed_nodes] = False
    if len(load_nodes) > 0:
        not_bc_node[load_nodes] = False

    in_sample_region = _build_fillet_skin_mask(nodes, float(fillet_radius_mm), skin_depth_mm=1.2)
    sample_mask = not_bc_node & in_sample_region
    if np.sum(sample_mask) < 5:
        in_sample_region = _build_fillet_skin_mask(nodes, float(fillet_radius_mm), skin_depth_mm=2.5)
        sample_mask = not_bc_node & in_sample_region
    if not np.any(sample_mask):
        sample_mask = in_sample_region
    if not np.any(sample_mask):
        sample_mask = np.ones(n_nodes, dtype=bool)

    sample_indices = np.where(sample_mask)[0]
    sample_stresses = nodal_principal[sample_indices]
    sample_coords = nodes[sample_indices]

    elem_in_sample = np.any(sample_mask[elements], axis=1)
    sample_volume_mm3 = float(np.sum(elem_volumes[elem_in_sample]))

    k_top = min(20, len(sample_stresses))
    top_k_stresses = np.sort(sample_stresses)[-k_top:]
    governing_stress = float(np.mean(top_k_stresses))

    peak_principal_stress = float(np.max(sample_stresses))
    max_von_mises_stress = float(np.max(nodal_von_mises[sample_indices]))

    if governing_stress > 1e-9:
        scale_factor = strength_mpa / governing_stress
        max_load_before_failure_n = reference_load_n * scale_factor * float(load_scale_factor)
        max_disp_at_failure = float(np.max(np.linalg.norm(displacements, axis=1))) * scale_factor * float(load_scale_factor)
    else:
        max_load_before_failure_n = 0.0
        max_disp_at_failure = 0.0

    elapsed_time = time.time() - start_time

    return {
        "max_load_failure_n": max_load_before_failure_n,
        "max_disp_failure_mm": max_disp_at_failure,
        "max_principal_stress_mpa": governing_stress,
        "peak_single_principal_mpa": peak_principal_stress,
        "max_von_mises_mpa": max_von_mises_stress,
        "sample_centroids": sample_coords,
        "sample_stresses": sample_stresses,
        "sample_count": int(len(sample_indices)),
        "sample_volume_mm3": sample_volume_mm3,
        "max_displacement_ref_mm": float(np.max(np.linalg.norm(displacements, axis=1))),
        "runtime_seconds": elapsed_time,
        "num_nodes": n_nodes,
        "num_elements": n_elem,
        "fixed_nodes": fixed_nodes,
        "load_nodes": load_nodes,
        "strength_mpa": strength_mpa,
    }