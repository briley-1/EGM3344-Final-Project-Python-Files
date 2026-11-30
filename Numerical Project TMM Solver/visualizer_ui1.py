"""
visualizer_ui.py
----------------
Interactive Tkinter + Matplotlib UI for the TMM L-bracket resolution sweep.
Includes:
- Input controls for 1 to 3 corner radii (mm) and resolution tier
  (Low, Medium [default], High, Extra High).
- Warnings for 0 mm (approaching-zero surrogate as N increases) and large
  radii (still allowed to run for inaccuracy/ill-conditioning demos).
- Run and Reset controls, with raw unfiltered outputs plotted directly.
- Left plot: 1D segment slicing visualization (no fillet-radius labels).
- Right plot: Max Load (lbf) vs. Resolution (N) with dynamic legend & lines.
- On-screen output table/log matching terminal output.
"""

import csv
import math
from pathlib import Path
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Tuple

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
import numpy as np

from tmm_solver import TMMRunResult, run_tmm_analysis

MEDIUM_SWEEP: List[int] = [
    10,
    25,
    50,
    100,
    250,
    500,
    1000,
    2500,
    5000,
    10000,
]

RESOLUTION_TIERS: Dict[str, List[int]] = {
    "Low": [10, 25, 50, 100, 250, 500],
    "Medium": MEDIUM_SWEEP,
    "High": MEDIUM_SWEEP + [25000, 50000],
    "Extra High": MEDIUM_SWEEP + [25000, 50000, 100000, 250000],
}

SERIES_PALETTE: List[str] = ["#1f77b4", "#ff7f0e", "#2ca02c"]
ALT_SLICE_COLORS: List[str] = ["#1b9e77", "#d95f02"]
LARGE_RADIUS_WARN_MM: float = 28.0


def _surrogate_for_zero_mm(num_segments: int) -> float:
    """
    Returns a near-0 surrogate radius (in mm) that approaches 0 rapidly as
    segment resolution N increases.
    """
    n_val = max(int(num_segments), 1)
    return max(1e-12, 1e-2 / (n_val ** 2))


class TMMInteractiveApp:
    """Full interactive UI managing inputs, live plots, output log, and sweep execution."""

    def __init__(
        self,
        root: tk.Tk,
        default_radii_mm: Optional[List[float]] = None,
        default_tier: str = "Medium",
        output_csv_path: Path = Path("tmm_sweep_results.csv"),
    ) -> None:
        self.root = root
        self.root.title("TMM Solver — Interactive Corner Radius & Resolution Sweep")
        self.root.geometry("1340x820")

        self.output_csv_path = output_csv_path
        self.default_radii_mm = default_radii_mm if default_radii_mm else [0.0, 7.5, 15.0]
        self.default_tier = default_tier if default_tier in RESOLUTION_TIERS else "Medium"

        self._is_running: bool = False
        self._paused_on_error: bool = False
        self._cancel_requested: bool = False
        self._active_radii: List[float] = []
        self._results: List[TMMRunResult] = []
        self._series_n: Dict[int, List[int]] = {}
        self._series_load: Dict[int, List[float]] = {}
        self._series_lines: Dict[int, object] = {}

        self._build_controls_ui()
        self._build_plots_ui()
        self._build_output_ui()

        self._on_count_changed()
        self._reset_plots_only()

    def _build_controls_ui(self) -> None:
        ctrl_frame = ttk.LabelFrame(self.root, text="Simulation Inputs & Controls", padding=10)
        ctrl_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(8, 4))

        top_row = ttk.Frame(ctrl_frame)
        top_row.pack(fill=tk.X)

        # Number of radii selector (1 to 3)
        ttk.Label(top_row, text="Number of Radii (max 3):").pack(side=tk.LEFT, padx=(0, 6))
        self.count_var = tk.IntVar(value=3)
        for cnt in (1, 2, 3):
            rb = ttk.Radiobutton(
                top_row,
                text=str(cnt),
                value=cnt,
                variable=self.count_var,
                command=self._on_count_changed,
            )
            rb.pack(side=tk.LEFT, padx=4)

        ttk.Separator(top_row, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=14)

        # Resolution tier bubble/radio buttons (Medium default)
        ttk.Label(top_row, text="Resolution:").pack(side=tk.LEFT, padx=(0, 6))
        self.tier_var = tk.StringVar(value=self.default_tier)
        for tier_name in ("Low", "Medium", "High", "Extra High"):
            rb = ttk.Radiobutton(
                top_row,
                text=tier_name,
                value=tier_name,
                variable=self.tier_var,
            )
            rb.pack(side=tk.LEFT, padx=4)

        # Run & Reset buttons on right
        btn_box = ttk.Frame(top_row)
        btn_box.pack(side=tk.RIGHT)

        self.run_btn = ttk.Button(btn_box, text="Run Sweep", command=self.start_sweep)
        self.run_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.reset_btn = ttk.Button(btn_box, text="Reset", command=self.reset_all)
        self.reset_btn.pack(side=tk.LEFT)

        # Dynamic radius input boxes row
        rad_row = ttk.Frame(ctrl_frame)
        rad_row.pack(fill=tk.X, pady=(8, 0))

        self.radius_vars: List[tk.StringVar] = []
        self.radius_entries: List[ttk.Entry] = []
        self.radius_labels: List[ttk.Label] = []

        for i in range(3):
            default_val = (
                f"{self.default_radii_mm[i]:g}" if i < len(self.default_radii_mm) else "7.5"
            )
            lbl = ttk.Label(rad_row, text=f"Radius {i + 1} (mm):")
            var = tk.StringVar(value=default_val)
            ent = ttk.Entry(rad_row, textvariable=var, width=10)
            self.radius_labels.append(lbl)
            self.radius_vars.append(var)
            self.radius_entries.append(ent)

        # Notice / warning banner
        self.notice_var = tk.StringVar(
            value="Ready. Medium tier runs 10 to 10,000 segments; High and Extra High add higher-N steps."
        )
        self.notice_label = ttk.Label(
            ctrl_frame,
            textvariable=self.notice_var,
            foreground="#1f4e78",
            wraplength=1280,
        )
        self.notice_label.pack(fill=tk.X, pady=(6, 0))

    def _on_count_changed(self) -> None:
        count = self.count_var.get()
        for i in range(3):
            if i < count:
                self.radius_labels[i].pack(side=tk.LEFT, padx=(0 if i == 0 else 12, 4))
                self.radius_entries[i].pack(side=tk.LEFT)
            else:
                self.radius_labels[i].pack_forget()
                self.radius_entries[i].pack_forget()

    def _build_plots_ui(self) -> None:
        plot_frame = ttk.Frame(self.root)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=4)

        self.fig, (self.ax_geom, self.ax_load) = plt.subplots(
            1, 2, figsize=(12.4, 4.4), dpi=100
        )

        # Left subplot: slicing demonstration only (no fillet-radius labels)
        self.ax_geom.set_title("1D Segment Slicing Visualization")
        self.ax_geom.set_xlabel("X Position (mm)")
        self.ax_geom.set_ylabel("Y Position (mm)")
        self.ax_geom.set_aspect("equal", adjustable="box")
        self.ax_geom.set_xlim(25.0, 82.0)
        self.ax_geom.set_ylim(0.0, 56.0)
        self.ax_geom.grid(True, linestyle="--", alpha=0.35)

        self.line_collection = LineCollection([], linewidths=5.0)
        self.ax_geom.add_collection(self.line_collection)

        self.geom_status_text = self.ax_geom.text(
            0.03,
            0.96,
            "",
            transform=self.ax_geom.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.88),
        )

        # Right subplot: Max Load vs. Resolution (N)
        self.ax_load.set_title("Estimated Max Load vs. Resolution (N)")
        self.ax_load.set_xlabel("Number of Segments (N)")
        self.ax_load.set_ylabel("Max Load Estimate (lbf)")
        self.ax_load.grid(True, linestyle="--", alpha=0.35)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.fig.tight_layout()

    def _build_output_ui(self) -> None:
        out_frame = ttk.LabelFrame(self.root, text="Console / Sweep Output", padding=8)
        out_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=False, padx=10, pady=(4, 8))

        self.output_text = tk.Text(
            out_frame,
            height=10,
            font=("Consolas", 9),
            state=tk.DISABLED,
            wrap=tk.NONE,
        )
        y_scroll = ttk.Scrollbar(out_frame, orient=tk.VERTICAL, command=self.output_text.yview)
        self.output_text.configure(yscrollcommand=y_scroll.set)

        self.output_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        y_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def _append_output(self, line: str) -> None:
        self.output_text.configure(state=tk.NORMAL)
        self.output_text.insert(tk.END, line + "\n")
        self.output_text.see(tk.END)
        self.output_text.configure(state=tk.DISABLED)

    def _clear_output(self) -> None:
        self.output_text.configure(state=tk.NORMAL)
        self.output_text.delete("1.0", tk.END)
        self.output_text.configure(state=tk.DISABLED)

    def _reset_plots_only(self, radii_mm: Optional[List[float]] = None) -> None:
        self.line_collection.set_segments([])
        self.geom_status_text.set_text("")

        self.ax_load.cla()
        self.ax_load.set_title("Estimated Max Load vs. Resolution (N)")
        self.ax_load.set_xlabel("Number of Segments (N)")
        self.ax_load.set_ylabel("Max Load Estimate (lbf)")
        self.ax_load.grid(True, linestyle="--", alpha=0.35)

        active = radii_mm if radii_mm is not None else []
        self._series_n = {idx: [] for idx in range(len(active))}
        self._series_load = {idx: [] for idx in range(len(active))}
        self._series_lines = {}

        for idx, r_val in enumerate(active):
            color = SERIES_PALETTE[idx % len(SERIES_PALETTE)]
            label = f"{r_val:g} mm"
            (line,) = self.ax_load.plot(
                [],
                [],
                marker="o",
                markersize=5,
                linewidth=1.8,
                color=color,
                label=label,
            )
            self._series_lines[idx] = line

        if active:
            self.ax_load.legend(loc="best", fontsize=8.5)

        self.fig.tight_layout()
        self.canvas.draw_idle()

    def reset_all(self) -> None:
        """Clears pause/error state, resets plots and output, and re-enables Run."""
        self._cancel_requested = True
        self._paused_on_error = False
        self._results = []
        self._active_radii = []
        self.run_btn.configure(state=tk.NORMAL)
        self.notice_var.set("Reset complete. Enter radii and resolution, then click Run Sweep.")
        self.notice_label.configure(foreground="#1f4e78")
        self._clear_output()
        self._reset_plots_only([])

    def _parse_radii_inputs(self) -> Tuple[Optional[List[float]], List[str]]:
        count = self.count_var.get()
        radii: List[float] = []
        warnings: List[str] = []

        for i in range(count):
            raw = self.radius_vars[i].get().strip()
            try:
                val = float(raw)
            except ValueError:
                messagebox.showerror(
                    "Invalid Input",
                    f"Radius {i + 1} ('{raw}') is not a valid number.",
                )
                return None, []

            if not math.isfinite(val) or val < 0.0:
                messagebox.showerror(
                    "Invalid Input",
                    f"Radius {i + 1} must be a finite non-negative number.",
                )
                return None, []

            if math.isclose(val, 0.0, abs_tol=1e-12):
                warnings.append(
                    "A true 0mm calculation is impossible due to DivideByZero errors. "
                    "A 0mm input will instead use a near 0 estimation that approaches 0 as "
                    "a pass's resolution increases."
                )
                val = 0.0
            elif val > LARGE_RADIUS_WARN_MM:
                warnings.append(
                    f"Warning: {val:g} mm is large for the bracket geometry and may cause "
                    "inaccuracy or numerical ill-conditioning (running anyway)."
                )

            radii.append(val)

        return radii, warnings

    def start_sweep(self) -> None:
        if self._is_running:
            return

        radii, warnings = self._parse_radii_inputs()
        if radii is None:
            return

        tier = self.tier_var.get()
        sweep_n = RESOLUTION_TIERS[tier]

        self._is_running = True
        self._paused_on_error = False
        self._cancel_requested = False
        self._active_radii = radii
        self._results = []
        self.run_btn.configure(state=tk.DISABLED)

        self._clear_output()
        self._reset_plots_only(radii)

        if warnings:
            combined_warn = " | ".join(dict.fromkeys(warnings))
            self.notice_var.set(combined_warn)
            self.notice_label.configure(foreground="#9c4221")
            messagebox.showwarning("Input Notice", "\n\n".join(dict.fromkeys(warnings)))
        else:
            self.notice_var.set(f"Running {tier} sweep ({len(sweep_n)} steps per radius)...")
            self.notice_label.configure(foreground="#1f4e78")

        self._append_output(
            f"{'Fillet (mm)':>12} | {'Segments (N)':>12} | {'Max Load (lbf)':>15} | {'Runtime (s)':>12}"
        )
        self._append_output("-" * 60)

        worker = threading.Thread(
            target=self._run_worker,
            args=(radii, sweep_n),
            daemon=True,
        )
        worker.start()

    def _run_worker(self, radii: List[float], sweep_n: List[int]) -> None:
        try:
            for r_idx, r_mm in enumerate(radii):
                for n_seg in sweep_n:
                    if self._cancel_requested:
                        return

                    res = run_tmm_analysis(
                        fillet_radius_mm=r_mm,
                        num_segments=n_seg,
                        zero_fillet_surrogate_mm=0.05,
                    )

                    if res is None:
                        raise RuntimeError("run_tmm_analysis returned None.")

                    self.root.after(0, self._on_step_complete, r_idx, r_mm, res)

            self.root.after(0, self._on_sweep_finished)

        except Exception as exc:
            self.root.after(0, self._on_sweep_error, str(exc))

    def _on_step_complete(self, r_idx: int, r_mm: float, res: TMMRunResult) -> None:
        if self._paused_on_error:
            return

        self._results.append(res)

        # Update left-side slicing diagram (no fillet-radius text shown)
        coords = []
        colors = []
        for idx, seg in enumerate(res.segments):
            x0, y0 = seg.p_start[0] * 1e3, seg.p_start[1] * 1e3
            x1, y1 = seg.p_end[0] * 1e3, seg.p_end[1] * 1e3
            coords.append([(x0, y0), (x1, y1)])
            colors.append(ALT_SLICE_COLORS[idx % 2])

        self.line_collection.set_segments(coords)
        self.line_collection.set_color(colors)
        lw = max(1.8, min(5.5, 45.0 / np.sqrt(max(res.num_segments, 1))))
        self.line_collection.set_linewidths(lw)

        mean_ds_mm = float(np.mean([s.length * 1e3 for s in res.segments]))
        self.geom_status_text.set_text(
            f"Run #{r_idx + 1}\n"
            f"Segments N: {res.num_segments}\n"
            f"Avg ds: {mean_ds_mm:.3f} mm\n"
            f"Max Load: {res.max_load_lbf:.2f} lbf\n"
            f"Runtime: {res.runtime_s * 1e3:.2f} ms"
        )

        # Update right-side Max Load vs. Resolution curve with raw unfiltered values
        if r_idx in self._series_lines:
            self._series_n[r_idx].append(res.num_segments)
            self._series_load[r_idx].append(res.max_load_lbf)
            self._series_lines[r_idx].set_data(self._series_n[r_idx], self._series_load[r_idx])
            self.ax_load.relim()
            self.ax_load.autoscale_view()

        self.canvas.draw()
        self.canvas.flush_events()

        # Append matching console row
        self._append_output(
            f"{r_mm:12.1f} | {res.num_segments:12d} | {res.max_load_lbf:15.4f} | {res.runtime_s:12.6f}"
        )

    def _on_sweep_finished(self) -> None:
        self._is_running = False
        self.run_btn.configure(state=tk.NORMAL)
        if self._results:
            self._write_csv(self._results, self.output_csv_path)
            self._append_output("-" * 60)
            self._append_output(f"Saved sweep data to {self.output_csv_path.resolve()}")
        self.notice_var.set("Sweep complete. Click Reset or adjust inputs to run again.")
        self.notice_label.configure(foreground="#1b5e20")

    def _on_sweep_error(self, err_msg: str) -> None:
        self._is_running = False
        self._paused_on_error = True
        self.run_btn.configure(state=tk.NORMAL)
        self._append_output("-" * 60)
        self._append_output(f"PAUSED ON ERROR: {err_msg}")
        self.notice_var.set(f"Paused on error: {err_msg} — Click Reset to clear and try again.")
        self.notice_label.configure(foreground="#b71c1c")

    @staticmethod
    def _write_csv(results: List[TMMRunResult], csv_path: Path) -> None:
        fieldnames = [
            "fillet_radius_mm",
            "num_segments",
            "max_load_lbf",
            "runtime_s",
            "condition_number",
            "peak_stress_pa_per_n",
            "max_segment_stress_pa",
        ]
        with csv_path.open(mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                writer.writerow(
                    {
                        "fillet_radius_mm": r.fillet_radius_mm,
                        "num_segments": r.num_segments,
                        "max_load_lbf": f"{r.max_load_lbf:.6f}",
                        "runtime_s": f"{r.runtime_s:.8f}",
                        "condition_number": f"{r.condition_number:.6e}",
                        "peak_stress_pa_per_n": f"{r.peak_stress_pa_per_n:.6e}",
                        "max_segment_stress_pa": f"{r.max_segment_stress_pa:.6e}",
                    }
                )