import gmsh
import numpy as np

LEG_THICKNESS_MM = 7.0
DEFAULT_LEG_MESH_SIZE_MM = 3.5  # 2 clean element layers across the 7 mm wall


def generate_bracket_mesh(
    fillet_radius_mm: float = 7.5,
    mesh_size: float = 3.0,
    leg_mesh_size: float = DEFAULT_LEG_MESH_SIZE_MM,
):
    """
    Constructs the 3D L-bracket (75x75x115 mm, 7 mm walls, 3 M8 holes, 2 rope slots)
    parametrically in Gmsh OpenCASCADE with an exact inner corner fillet of
    `fillet_radius_mm` and generates the locally refined TET4 mesh.
    """
    r_fillet = float(fillet_radius_mm)
    if r_fillet < 0.0:
        raise ValueError("fillet_radius_mm must be non-negative.")

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("parametric_bracket_demo")

        occ = gmsh.model.occ

        # 1. Base L-bracket solid: horizontal leg Y in [0, 7], vertical leg X in [68, 75], Z in [0, 115]
        horiz_leg = occ.addBox(0.0, 0.0, 0.0, 75.0, LEG_THICKNESS_MM, 115.0)
        vert_leg = occ.addBox(75.0 - LEG_THICKNESS_MM, 0.0, 0.0, LEG_THICKNESS_MM, 75.0, 115.0)
        fused, _ = occ.fuse([(3, horiz_leg)], [(3, vert_leg)])
        occ.synchronize()

        bracket_tag = fused[0][1]

        # 2. Apply exact inner corner fillet along the edge (X = 68 mm, Y = 7 mm, Z in [0, 115])
        if r_fillet > 1e-4:
            inner_x = 75.0 - LEG_THICKNESS_MM  # 68.0 mm
            inner_y = LEG_THICKNESS_MM         # 7.0 mm
            corner_edges = []
            for dim, tag in occ.getEntities(1):
                xmin, ymin, zmin, xmax, ymax, zmax = occ.getBoundingBox(dim, tag)
                if (
                    abs(xmin - inner_x) < 1e-3
                    and abs(xmax - inner_x) < 1e-3
                    and abs(ymin - inner_y) < 1e-3
                    and abs(ymax - inner_y) < 1e-3
                    and abs((zmax - zmin) - 115.0) < 1e-2
                ):
                    corner_edges.append(tag)

            if corner_edges:
                filleted = occ.fillet([bracket_tag], corner_edges, [r_fillet])
                bracket_tag = filleted[0][1]
                occ.synchronize()

        # 3. Cut the 3 M8 mounting holes (R = 4.0 mm) through the vertical leg at Y = 50, Z = {20, 57.5, 95}
        cut_tools = []
        for cz in (20.0, 57.5, 95.0):
            cyl = occ.addCylinder(65.0, 50.0, cz, 13.0, 0.0, 0.0, 4.0)
            cut_tools.append((3, cyl))

        # 4. Cut the 2 rope slots on the horizontal leg (X in [26.5, 41.5], Z centered at 20 and 95)
        for sz in (20.0, 95.0):
            slot = occ.addBox(26.5, -2.0, sz - 4.0, 15.0, LEG_THICKNESS_MM + 4.0, 8.0)
            cut_tools.append((3, slot))

        final_vol, _ = occ.cut([(3, bracket_tag)], cut_tools)
        occ.synchronize()

        if not final_vol:
            raise RuntimeError("Boolean geometry build failed for the requested fillet radius.")

        corner_size = min(float(mesh_size), float(leg_mesh_size))
        outer_size = float(leg_mesh_size)

        # Corner refinement box scaled cleanly to the requested fillet radius
        r_reach = max(r_fillet, 3.0)
        box_field = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(box_field, "VIn", corner_size)
        gmsh.model.mesh.field.setNumber(box_field, "VOut", outer_size)
        gmsh.model.mesh.field.setNumber(box_field, "XMin", max(45.0, 68.0 - r_reach - 4.0))
        gmsh.model.mesh.field.setNumber(box_field, "XMax", 75.5)
        gmsh.model.mesh.field.setNumber(box_field, "YMin", -0.5)
        gmsh.model.mesh.field.setNumber(box_field, "YMax", min(35.0, 7.0 + r_reach + 4.0))
        gmsh.model.mesh.field.setNumber(box_field, "ZMin", -1.0)
        gmsh.model.mesh.field.setNumber(box_field, "ZMax", 116.0)
        gmsh.model.mesh.field.setNumber(box_field, "Thickness", 10.0)
        gmsh.model.mesh.field.setAsBackgroundMesh(box_field)

        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", outer_size)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", min(0.2, corner_size))
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 1)

        gmsh.model.mesh.generate(3)

        node_tags, node_coords_raw, _ = gmsh.model.mesh.getNodes()
        nodes = node_coords_raw.reshape(-1, 3)
        tag_to_idx = {int(tag): idx for idx, tag in enumerate(node_tags)}

        _, elem_node_tags = gmsh.model.mesh.getElementsByType(4)
        if len(elem_node_tags) == 0:
            raise RuntimeError("No tetrahedral elements generated.")

        elements_raw = elem_node_tags.reshape(-1, 4)
        elements = np.array(
            [[tag_to_idx[int(t)] for t in row] for row in elements_raw],
            dtype=np.int64,
        )

        meta = {
            "num_nodes": len(nodes),
            "num_elements": len(elements),
            "elem_type": "Tetrahedra",
            "domain_dim": 3,
            "leg_thickness_mm": LEG_THICKNESS_MM,
            "leg_mesh_size_mm": outer_size,
            "corner_mesh_size_mm": corner_size,
            "fillet_radius_mm": r_fillet,
        }

        return {
            "nodes": nodes,
            "elements": elements,
            "meta": meta,
        }
    finally:
        gmsh.finalize()