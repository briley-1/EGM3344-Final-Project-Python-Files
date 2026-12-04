import os
import gmsh
import numpy as np

LEG_THICKNESS_MM = 7.0
DEFAULT_LEG_MESH_SIZE_MM = 3.5  # 2 element layers across the 7 mm wall


def load_and_mesh_step(
    step_filepath: str,
    mesh_size: float = 1.0,
    leg_mesh_size: float = DEFAULT_LEG_MESH_SIZE_MM,
):
    """
    Imports an AP214 .step file and generates a locally refined TET4 mesh
    using the exact 15mm corner refinement envelope across all parts (0mm, 7.5mm, 15mm):
      - Flat legs stay locked at `leg_mesh_size` (3.5 mm).
      - Inner corner / fillet pocket refines down to `mesh_size` with curvature sizing preserved.
    """
    if not os.path.exists(step_filepath):
        raise FileNotFoundError(f"Could not find STEP file at: {step_filepath}")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("step_imported_part")

        shape_dim_tags = gmsh.model.occ.importShapes(step_filepath)
        gmsh.model.occ.synchronize()

        volumes = [tag for dim, tag in shape_dim_tags if dim == 3]
        surfaces = [tag for dim, tag in shape_dim_tags if dim == 2]

        if volumes:
            domain_dim = 3
            elem_type = 4
            nodes_per_elem = 4
            elem_name = "Tetrahedra"
        elif surfaces:
            domain_dim = 2
            elem_type = 2
            nodes_per_elem = 3
            elem_name = "Triangles"
        else:
            raise ValueError("Could not find any valid 2D surfaces or 3D volumes in the STEP file.")

        corner_size = min(float(mesh_size), float(leg_mesh_size))
        outer_size = float(leg_mesh_size)

        # Identical 15mm corner refinement box applied to all three parts (0mm, 7.5mm, 15mm)
        box_field = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(box_field, "VIn", corner_size)
        gmsh.model.mesh.field.setNumber(box_field, "VOut", outer_size)
        gmsh.model.mesh.field.setNumber(box_field, "XMin", 49.0)
        gmsh.model.mesh.field.setNumber(box_field, "XMax", 75.5)
        gmsh.model.mesh.field.setNumber(box_field, "YMin", -0.5)
        gmsh.model.mesh.field.setNumber(box_field, "YMax", 25.0)
        gmsh.model.mesh.field.setNumber(box_field, "ZMin", -1.0)
        gmsh.model.mesh.field.setNumber(box_field, "ZMax", 116.0)
        gmsh.model.mesh.field.setNumber(box_field, "Thickness", 10.0)

        gmsh.model.mesh.field.setAsBackgroundMesh(box_field)

        # Restore original Gmsh curvature & length settings that kept 15mm flat at 1.50mm
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", outer_size)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", min(0.2, corner_size))
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 1)

        gmsh.model.mesh.generate(domain_dim)

        node_tags, node_coords_raw, _ = gmsh.model.mesh.getNodes()
        nodes = node_coords_raw.reshape(-1, 3)

        tag_to_idx = {int(tag): idx for idx, tag in enumerate(node_tags)}

        _, elem_node_tags = gmsh.model.mesh.getElementsByType(elem_type)
        if len(elem_node_tags) == 0:
            raise RuntimeError(f"No elements of type {elem_name} generated for {step_filepath}.")

        elements_raw = elem_node_tags.reshape(-1, nodes_per_elem)
        elements = np.array(
            [[tag_to_idx[int(t)] for t in row] for row in elements_raw],
            dtype=np.int64,
        )

        meta = {
            "num_nodes": len(nodes),
            "num_elements": len(elements),
            "elem_type": elem_name,
            "domain_dim": domain_dim,
            "leg_mesh_size_mm": outer_size,
            "corner_mesh_size_mm": corner_size,
        }

        return {
            "nodes": nodes,
            "elements": elements,
            "meta": meta,
        }
    finally:
        gmsh.finalize()