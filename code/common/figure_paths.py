"""Locate the frozen CSV for each main-text or supplementary figure panel.

Inputs: final panel CSV paths. Outputs: validated source paths. Seed: none. Runtime: <1 s.
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def panel_csv(name):
    figure = re.match(r"Figure_(S?\d+)", name)[1]
    group = "supporting_information" if figure.startswith("S") else "main_text"
    path = RESULTS / group / f"Figure_{figure}" / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path

