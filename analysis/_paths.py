"""Shared paths for analysis scripts launched from the repository."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.util.paths import GRID_TAG, WINDOW_TAG, load_paths, repo_root

PATHS = load_paths()
OUT = str(PATHS["out_root"])          # grid runs of the load model (large .nc files)
RES = str(PATHS["results_root"])      # post-processing results (default <repo>/results)
REPO = str(repo_root())
INPUTS = str(repo_root() / "data/processed")
AR6 = str(PATHS["ar6_dir"])


def work(subdir):
    """Switch to <results_root>/<subdir> (created if needed); return its absolute Path."""
    destination = Path(RES) / subdir
    destination.mkdir(parents=True, exist_ok=True)
    os.chdir(destination)
    return destination
