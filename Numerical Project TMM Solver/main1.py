"""
main.py
-------
Entry point for the interactive TMM resolution sweep UI.
"""

from pathlib import Path
import tkinter as tk
from typing import List

from visualizer_ui1 import TMMInteractiveApp

DEFAULT_RADII_MM: List[float] = [0.0, 7.5, 15.0]
DEFAULT_TIER: str = "Medium"
OUTPUT_CSV_PATH: Path = Path("tmm_sweep_results.csv")


def main() -> None:
    root = tk.Tk()
    TMMInteractiveApp(
        root=root,
        default_radii_mm=DEFAULT_RADII_MM,
        default_tier=DEFAULT_TIER,
        output_csv_path=OUTPUT_CSV_PATH,
    )
    root.mainloop()


if __name__ == "__main__":
    main()