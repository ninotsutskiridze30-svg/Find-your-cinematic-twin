"""Run each reproducible pipeline stage in order, failing on the first error."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, ensure_directories

STEPS = (
    "00_download.py",
    "01_prepare_data.py",
    "02_poster_features.py",
    "03_genre_profiles.py",
    "04_spline_profiles.py",
    "05_user_clustering.py",
    "06_twin_similarity.py",
    "07_ridge_solver.py",
    "08_outputs_and_analysis.py",
)


def main() -> None:
    ensure_directories()
    started = time.perf_counter()
    for script in STEPS:
        path = Path(__file__).resolve().parent / script
        print(f"\n=== {script} ===", flush=True)
        subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)
    print(f"\nComplete pipeline finished in {time.perf_counter() - started:.1f} seconds.")


if __name__ == "__main__":
    main()
