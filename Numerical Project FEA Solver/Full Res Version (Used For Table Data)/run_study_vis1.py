import csv
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from geometry1 import load_and_mesh_step
from solver1 import DEFAULT_STRENGTH_MPA, run_fea_analysis

# Put your three .STEP file paths here
STEP_PARTS = {
    "0mm": r"[.STEP FILEPATH HERE]",
    "7.5mm": r"[.STEP FILEPATH HERE]",
    "15mm": r"[.STEP FILEPATH HERE]",
}

PLA_MATERIAL = {
    "E": 3000.0,
    "nu": 0.35,
}

PLA_STRENGTH_MPA = DEFAULT_STRENGTH_MPA
LOAD_DIRECTION = (0.0, -1.0, 0.0)
LOAD_SCALE_FACTOR = 0.550
N_TO_LBS = 0.224808943870961

# Mesh resolution sweep (mm) starting below coarse shear-locking range
mesh_resolution_sweep = [3.0, 2.75, 2.50, 2.25, 2.00, 1.75, 1.5, 1.25]
CSV_OUTPUT_PATH = Path("fea_multi_part_7mm_results.csv")


def get_exterior_surface_triangles(elements):
    f0 = elements[:, [0, 1, 2]]
    f1 = elements[:, [0, 1, 3]]
    f2 = elements[:, [1, 2, 3]]
    f3 = elements[:, [0, 2, 3]]

    all_faces = np.vstack((f0, f1, f2, f3))
    sorted_faces = np.sort(all_faces, axis=1)
    _, unique_idx, counts = np.unique(sorted_faces, axis=0, return_index=True, return_counts=True)
    return all_faces[unique_idx[counts == 1]]


def update_live_dashboard(fig, ax_3d, ax_conv, nodes, elements, fixed_nodes, load_nodes, all_results):
    ax_3d.cla()
    ax_conv.cla()

    current = all_results[-1]

    boundary_faces = get_exterior_surface_triangles(elements)
    verts = nodes[boundary_faces]
    mesh_poly = Poly3DCollection(verts, alpha=0.35, facecolor="#4A90E2", edgecolor="#1B365D", linewidth=0.25)
    ax_3d.add_collection3d(mesh_poly)

    if len(fixed_nodes) > 0:
        ax_3d.scatter(
            nodes[fixed_nodes, 0], nodes[fixed_nodes, 1], nodes[fixed_nodes, 2],
            color="blue", s=16, label="Fixed Supports (M8 Washers)", zorder=5,
        )
    if len(load_nodes) > 0:
        ax_3d.scatter(
            nodes[load_nodes, 0], nodes[load_nodes, 1], nodes[load_nodes, 2],
            color="#E8569B", s=16, label="Load Nodes (Rope Slot Strip)", zorder=5,
        )

    sample_xyz = current["sample_centroids"]
    sample_stress = current["sample_stresses"]
    mean_stress = current["max_principal"]
    if len(sample_xyz) > 0:
        above_mean = sample_stress >= mean_stress
        ax_3d.scatter(
            sample_xyz[~above_mean, 0], sample_xyz[~above_mean, 1], sample_xyz[~above_mean, 2],
            color="#2E8B57", alpha=0.35, s=14, zorder=6,
        )
        ax_3d.scatter(
            sample_xyz[above_mean, 0], sample_xyz[above_mean, 1], sample_xyz[above_mean, 2],
            color="#8B0000", alpha=0.45, s=16,
            label=f"Sample Region (Green < Top-20 Mean {mean_stress:.2f} MPa <= Red)", zorder=7,
        )

    ax_3d.set_xlim(nodes[:, 0].min() - 5, nodes[:, 0].max() + 5)
    ax_3d.set_ylim(nodes[:, 1].min() - 5, nodes[:, 1].max() + 5)
    ax_3d.set_zlim(nodes[:, 2].min() - 5, nodes[:, 2].max() + 5)
    ax_3d.set_box_aspect([
        np.ptp(nodes[:, 0]) + 10,
        np.ptp(nodes[:, 1]) + 10,
        np.ptp(nodes[:, 2]) + 10,
    ])
    ax_3d.set_xlabel("X (mm)")
    ax_3d.set_ylabel("Y (mm)")
    ax_3d.set_zlabel("Z (mm)")
    ax_3d.set_title(
        f"{current['part']} | {current['mesh_size']:.2f} mm | Nodes: {current['nodes']:,} | Elements: {current['elements']:,}",
        fontsize=10, fontweight="bold",
    )
    ax_3d.legend(loc="upper right", fontsize=8)

    markers = {"0mm": "o", "7.5mm": "s", "15mm": "^"}
    for part_name in STEP_PARTS:
        part_rows = [r for r in all_results if r["part"] == part_name]
        if part_rows:
            ax_conv.plot(
                [r["elements"] for r in part_rows],
                [r["max_load_lbs"] for r in part_rows],
                marker=markers.get(part_name, "o"),
                linewidth=2,
                label=f"{part_name} Max Load (lbs)",
            )

    ax_conv.set_xlabel("Total Tetrahedral Elements", fontweight="bold")
    ax_conv.set_ylabel("Predicted Max Load (lbs)", fontweight="bold")
    ax_conv.grid(True, linestyle="--", alpha=0.5)
    ax_conv.set_title("Predicted Max Load Across All 3 Parts", fontsize=10, fontweight="bold")
    ax_conv.legend(loc="best", fontsize=8)

    plt.tight_layout()
    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.15)


def save_csv(rows, path: Path):
    fieldnames = [
        "part",
        "mesh_size_mm",
        "nodes",
        "elements",
        "max_load_lbs",
        "mean_stress_mpa",
        "sampled_count",
        "sampled_vol_mm3",
        "runtime_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "part": r["part"],
                "mesh_size_mm": f"{r['mesh_size']:.4f}",
                "nodes": r["nodes"],
                "elements": r["elements"],
                "max_load_lbs": f"{r['max_load_lbs']:.4f}",
                "mean_stress_mpa": f"{r['max_principal']:.4f}",
                "sampled_count": r["sample_count"],
                "sampled_vol_mm3": f"{r['sample_volume_mm3']:.1f}",
                "runtime_s": f"{r['runtime']:.4f}",
            })


def main():
    plt.ion()
    fig = plt.figure(figsize=(14, 6))
    ax_3d = fig.add_subplot(121, projection="3d")
    ax_conv = fig.add_subplot(122)
    ax_3d.view_init(elev=25, azim=-45)

    all_results = []

    print("=" * 105)
    print(
        f"{'Part':<8} | {'Mesh (mm)':<9} | {'Nodes':<7} | {'Elements':<9} | "
        f"{'Max Load (lbs)':<14} | {'Mean Stress (MPa)':<17} | {'Sampled (n / mm3)':<18}"
    )
    print("=" * 105)

    for part_name, step_path in STEP_PARTS.items():
        fillet_mm = float(part_name.replace("mm", ""))
        for m_size in mesh_resolution_sweep:
            print(f"\n[{part_name}] Running simulation for mesh size: {m_size:.2f} mm...")
            mesh_data = load_and_mesh_step(step_path, mesh_size=m_size)
            results = run_fea_analysis(
                mesh_data,
                PLA_MATERIAL,
                reference_load_n=100.0,
                pla_uts_mpa=PLA_STRENGTH_MPA,
                load_direction=LOAD_DIRECTION,
                load_scale_factor=LOAD_SCALE_FACTOR,
                fillet_radius_mm=fillet_mm,
            )

            max_load_n = results["max_load_failure_n"]
            max_load_lbs = max_load_n * N_TO_LBS

            row = {
                "part": part_name,
                "mesh_size": m_size,
                "nodes": results["num_nodes"],
                "elements": results["num_elements"],
                "max_load_n": max_load_n,
                "max_load_lbs": max_load_lbs,
                "max_disp_fail": results["max_disp_failure_mm"],
                "max_principal": results["max_principal_stress_mpa"],
                "sample_centroids": results["sample_centroids"],
                "sample_stresses": results["sample_stresses"],
                "sample_count": results["sample_count"],
                "sample_volume_mm3": results["sample_volume_mm3"],
                "runtime": results["runtime_seconds"],
            }
            all_results.append(row)

            update_live_dashboard(
                fig, ax_3d, ax_conv,
                mesh_data["nodes"], mesh_data["elements"],
                results["fixed_nodes"], results["load_nodes"],
                all_results,
            )

            sampled_txt = f"{row['sample_count']} / {row['sample_volume_mm3']:.1f}"
            print(
                f"{part_name:<8} | {m_size:<9.4f} | {row['nodes']:<7} | {row['elements']:<9} | "
                f"{row['max_load_lbs']:<14.4f} | {row['max_principal']:<17.4f} | {sampled_txt:<18}"
            )

    print("=" * 105)
    save_csv(all_results, CSV_OUTPUT_PATH)
    print(f"\nSaved results to {CSV_OUTPUT_PATH.resolve()}")
    print("Study complete! Close the Matplotlib window to exit.")
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()