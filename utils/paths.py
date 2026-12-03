"""Repository paths (independent of the working directory)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"            # measured CSVs (exps/vlm_bench.py)
RESULTS = ROOT / "results"      # intermediate results of the experiments
PAPER = ROOT / "paper"          # LaTeX source; figs/, tables/, generated/ are written by exps/
