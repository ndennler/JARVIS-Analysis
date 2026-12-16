"""Regenerate every figure and statistic into output/ from the CSVs in data/:  python run_all.py"""
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent / "code"
SCRIPTS = [*[f"fig{i}" for i in range(1, 8)], "fig_engineering_vs_weekly", "figA1", "figA2", "stats_teams",
           "stats_agreement"]

for name in SCRIPTS:
    print(f"\n=== {name}", flush=True)
    subprocess.run([sys.executable, str(CODE / f"{name}.py")], check=True)
