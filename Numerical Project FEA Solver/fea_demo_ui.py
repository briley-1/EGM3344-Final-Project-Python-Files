import math
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from fea_geometry_demo import generate_bracket_mesh
from fea_solver_demo import DEFAULT_STRENGTH_MPA, run_fea_analysis

PLA_MATERIAL = {
    "E": 3000.0,
    "nu": 0.35,
}

PLA_STRENGTH_MPA = DEFAULT_STRENGTH_MPA
LOAD_DIRECTION = (0.0, -1.0, 0.0)
LOAD_SCALE_FACTOR = 0.550
N_TO_LBS = 0.224808943870961

# Fixed coarse demo sweep (resolution is not adjustable in demo mode)
DEMO_MESH_SWEEP = [3.00, 2.75, 2.50, 2.25, 2.00]
MAX_PHYSICAL_FILLET_MM = 26.0


def get_exterior_surface_triangles(elements):
    f0 = elements[:, [0, 1, 2]]
    f1 = elements[:, [0, 1, 3]]
    f2 = elements[:, [1, 2, 3]]
    f3 = elements[:, [0, 2, 3]]

    all_faces = np.vstack((f0, f1, f2, f3))
    sorted_faces = np.sort(all_faces, axis=1)
    _, unique_idx, counts = np.unique(sorted_faces, axis=0, return_index=True, return_counts=True)
    return all_faces[unique_idx[counts == 1]]


class FEADemoApp:
    """Interactive single-part FEA class demo UI that loops until closed."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("3D FEA Bracket Solver — Class Demo")
        self.root.geometry("1380x760")

        self._is_running = False
        self._cancel_requested = False
        self._model_drawn = False
        self._results = []

        self._build_controls()
        self._build_plots()
        self._reset_plots()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_controls(self) -> None:
        ctrl = ttk.LabelFrame(self.root, text="Demo Controls", padding=10)
        ctrl.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(8, 4))

        row = ttk.Frame(ctrl)
        row.pack(fill=tk.X)

        ttk.Label(row, text="Fillet Radius (mm):").pack(side=tk.LEFT, padx=(0, 6))
        self.radius_var = tk.StringVar(value="7.5")
        self.radius_entry = ttk.Entry(row, textvariable=self.radius_var, width=12)
        self.radius_entry.pack(side=tk.LEFT, padx=(0, 14))
        self.radius_entry.bind("<Return>", lambda _e: self.start_run())

        self.run_btn = ttk.Button(row, text="Run FEA Demo", command=self.start_run)
        self.run_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.reset_btn = ttk.Button(row, text="Reset", command=self.reset_demo)
        self.reset_btn.pack(side=tk.LEFT, padx=(0, 16))

        ttk.Label(
            row,
            text="Coarse Sweep (fixed): 3.00 → 2.75 → 2.50 → 2.25 → 2.00 mm",
            foreground="#444444",
        ).pack(side=tk.LEFT)

        self.status_var = tk.StringVar(
            value="Enter a fillet radius (mm) and click Run FEA Demo."
        )
        self.status_lbl = ttk.Label(ctrl, textvariable=self.status_var, foreground="#1f4e78")
        self.status_lbl.pack(fill=tk.X, pady=(6, 0))

    def _build_plots(self) -> None:
        frame = ttk.Frame(self.root)
        frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(4, 10))

        self.fig = plt.figure(figsize=(13.5, 6.0), dpi=100)
        self.ax_3d = self.fig.add_subplot(121, projection="3d")
        self.ax_conv = self.fig.add_subplot(122)
        self.ax_3d.view_init(elev=25, azim=-45)

        self.canvas = FigureCanvasTkAgg(self.fig, master=frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _reset_plots(self) -> None:
        self._model_drawn = False
        self.ax_3d.cla()
        self.ax_3d.set_xlabel("X (mm)")
        self.ax_3d.set_ylabel("Y (mm)")
        self.ax_3d.set_zlabel("Z (mm)")
        self.ax_3d.set_title("3D Bracket Mesh & Boundary Nodes (Pass 1 Preview)", fontsize=10, fontweight="bold")
        self.ax_3d.view_init(elev=25, azim=-45)

        self.ax_conv.cla()
        self.ax_conv.set_xlabel("Total Tetrahedral Elements", fontweight="bold")
        self.ax_conv.set_ylabel("Predicted Max Load (lbs)", fontweight="bold")
        self.ax_conv.grid(True, linestyle="--", alpha=0.5)
        self.ax_conv.set_title("Predicted Max Load vs. Element Count", fontsize=10, fontweight="bold")

        self.fig.tight_layout()
        self.canvas.draw_idle()

    def reset_demo(self) -> None:
        """Stops any active run and resets both the 3D model and convergence graph."""
        self._cancel_requested = True
        self._is_running = False
        self._results = []
        self.run_btn.configure(state=tk.NORMAL)
        self.status_var.set("Reset complete. Enter a fillet radius (mm) and click Run FEA Demo.")
        self.status_lbl.configure(foreground="#1f4e78")
        self._reset_plots()

    def _parse_radius(self):
        raw = self.radius_var.get().strip()
        try:
            val = float(raw)
        except ValueError:
            messagebox.showerror("Invalid Input", f"'{raw}' is not a valid number.")
            return None

        if not math.isfinite(val) or val < 0.0:
            messagebox.showerror("Invalid Input", "Fillet radius must be 0 or greater (in mm).")
            return None

        if val > MAX_PHYSICAL_FILLET_MM:
            messagebox.showwarning(
                "Large Fillet Radius",
                f"{val:g} mm exceeds the 26 mm bracket slot clearance and may fail boolean geometry creation.",
            )
        return val

    def start_run(self) -> None:
        if self._is_running:
            return

        fillet_mm = self._parse_radius()
        if fillet_mm is None:
            return

        self._is_running = True
        self._cancel_requested = False
        self._results = []
        self.run_btn.configure(state=tk.DISABLED)
        self._reset_plots()

        self.status_var.set(f"Running {fillet_mm:g} mm fillet across {len(DEMO_MESH_SWEEP)} coarse passes...")
        self.status_lbl.configure(foreground="#1f4e78")

        worker = threading.Thread(
            target=self._run_sweep_worker,
            args=(fillet_mm,),
            daemon=True,
        )
        worker.start()

    def _run_sweep_worker(self, fillet_mm: float) -> None:
        try:
            for step_idx, m_size in enumerate(DEMO_MESH_SWEEP):
                if self._cancel_requested:
                    return

                mesh_data = generate_bracket_mesh(
                    fillet_radius_mm=fillet_mm,
                    mesh_size=m_size,
                )
                results = run_fea_analysis(
                    mesh_data,
                    PLA_MATERIAL,
                    reference_load_n=100.0,
                    pla_uts_mpa=PLA_STRENGTH_MPA,
                    load_direction=LOAD_DIRECTION,
                    load_scale_factor=LOAD_SCALE_FACTOR,
                    fillet_radius_mm=fillet_mm,
                )

                max_load_lbs = results["max_load_failure_n"] * N_TO_LBS
                row = {
                    "part": f"{fillet_mm:g}mm",
                    "fillet_mm": fillet_mm,
                    "mesh_size": m_size,
                    "nodes": results["num_nodes"],
                    "elements": results["num_elements"],
                    "max_load_lbs": max_load_lbs,
                    "max_principal": results["max_principal_stress_mpa"],
                    "sample_centroids": results["sample_centroids"],
                    "sample_stresses": results["sample_stresses"],
                    "runtime": results["runtime_seconds"],
                }

                # Only pass heavy mesh arrays on the very first pass (3.00 mm)
                first_pass_payload = (
                    (mesh_data["nodes"], mesh_data["elements"], results["fixed_nodes"], results["load_nodes"])
                    if step_idx == 0
                    else None
                )

                self.root.after(0, self._on_pass_complete, row, first_pass_payload)

            self.root.after(0, self._on_run_finished, fillet_mm)

        except Exception as exc:
            self.root.after(0, self._on_run_error, str(exc))

    def _on_pass_complete(self, row: dict, first_pass_payload) -> None:
        if self._cancel_requested:
            return

        self._results.append(row)

        # Draw the 3D model ONLY on the first pass (3.00 mm) and keep it static afterward
        if first_pass_payload is not None and not self._model_drawn:
            nodes, elements, fixed_nodes, load_nodes = first_pass_payload
            self.ax_3d.cla()

            boundary_faces = get_exterior_surface_triangles(elements)
            verts = nodes[boundary_faces]
            mesh_poly = Poly3DCollection(
                verts, alpha=0.35, facecolor="#4A90E2", edgecolor="#1B365D", linewidth=0.25
            )
            self.ax_3d.add_collection3d(mesh_poly)

            if len(fixed_nodes) > 0:
                self.ax_3d.scatter(
                    nodes[fixed_nodes, 0], nodes[fixed_nodes, 1], nodes[fixed_nodes, 2],
                    color="blue", s=16, label="Fixed Supports (M8 Washers)", zorder=5,
                )
            if len(load_nodes) > 0:
                self.ax_3d.scatter(
                    nodes[load_nodes, 0], nodes[load_nodes, 1], nodes[load_nodes, 2],
                    color="#E8569B", s=16, label="Load Nodes (Rope Slot Strip)", zorder=5,
                )

            sample_xyz = row["sample_centroids"]
            sample_stress = row["sample_stresses"]
            mean_stress = row["max_principal"]
            if len(sample_xyz) > 0:
                above_mean = sample_stress >= mean_stress
                self.ax_3d.scatter(
                    sample_xyz[~above_mean, 0], sample_xyz[~above_mean, 1], sample_xyz[~above_mean, 2],
                    color="#2E8B57", alpha=0.35, s=14, zorder=6,
                )
                self.ax_3d.scatter(
                    sample_xyz[above_mean, 0], sample_xyz[above_mean, 1], sample_xyz[above_mean, 2],
                    color="#8B0000", alpha=0.45, s=16,
                    label=f"Sample Region (Green < Top-10 Mean {mean_stress:.2f} MPa <= Red)",
                    zorder=7,
                )

            self.ax_3d.set_xlim(nodes[:, 0].min() - 5, nodes[:, 0].max() + 5)
            self.ax_3d.set_ylim(nodes[:, 1].min() - 5, nodes[:, 1].max() + 5)
            self.ax_3d.set_zlim(nodes[:, 2].min() - 5, nodes[:, 2].max() + 5)
            self.ax_3d.set_box_aspect([
                np.ptp(nodes[:, 0]) + 10,
                np.ptp(nodes[:, 1]) + 10,
                np.ptp(nodes[:, 2]) + 10,
            ])
            self.ax_3d.set_xlabel("X (mm)")
            self.ax_3d.set_ylabel("Y (mm)")
            self.ax_3d.set_zlabel("Z (mm)")
            self.ax_3d.set_title(
                f"{row['part']} | Pass 1 Mesh ({row['mesh_size']:.2f} mm) | Nodes: {row['nodes']:,}",
                fontsize=10,
                fontweight="bold",
            )
            self.ax_3d.legend(loc="upper right", fontsize=8)
            self._model_drawn = True

        # Update right-side convergence curve on every pass
        self.ax_conv.cla()
        elems = [r["elements"] for r in self._results]
        loads = [r["max_load_lbs"] for r in self._results]

        self.ax_conv.plot(
            elems,
            loads,
            marker="o",
            color="#1f77b4",
            linewidth=2,
            label=f"{row['part']} Max Load (lbs)",
        )
        for r in self._results:
            self.ax_conv.annotate(
                f"{r['mesh_size']:.2f}mm\n({r['max_load_lbs']:.1f} lbs)",
                (r["elements"], r["max_load_lbs"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=7.5,
            )

        self.ax_conv.set_xlabel("Total Tetrahedral Elements", fontweight="bold")
        self.ax_conv.set_ylabel("Predicted Max Load (lbs)", fontweight="bold")
        self.ax_conv.grid(True, linestyle="--", alpha=0.5)
        self.ax_conv.set_title(
            f"Predicted Max Load — {row['part']} Fillet ({len(self._results)}/{len(DEMO_MESH_SWEEP)} Passes)",
            fontsize=10,
            fontweight="bold",
        )
        self.ax_conv.legend(loc="best", fontsize=8.5)

        self.fig.tight_layout()
        self.canvas.draw_idle()

        self.status_var.set(
            f"Pass {len(self._results)}/{len(DEMO_MESH_SWEEP)} ({row['mesh_size']:.2f} mm): "
            f"{row['elements']:,} elements | Predicted Max Load = {row['max_load_lbs']:.2f} lbs"
        )

    def _on_run_finished(self, fillet_mm: float) -> None:
        self._is_running = False
        self.run_btn.configure(state=tk.NORMAL)
        final_lbs = self._results[-1]["max_load_lbs"] if self._results else 0.0
        self.status_var.set(
            f"Complete for {fillet_mm:g} mm fillet — Final Predicted Max Load: {final_lbs:.2f} lbs. "
            "Enter another radius or click Reset."
        )
        self.status_lbl.configure(foreground="#1b5e20")

    def _on_run_error(self, err_msg: str) -> None:
        self._is_running = False
        self.run_btn.configure(state=tk.NORMAL)
        self.status_var.set(f"Error: {err_msg} — Click Reset or try a smaller radius.")
        self.status_lbl.configure(foreground="#b71c1c")

    def _on_close(self) -> None:
        self._cancel_requested = True
        plt.close("all")
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    FEADemoApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()