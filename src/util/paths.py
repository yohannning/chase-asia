"""External paths; relative YAML values are relative to the YAML folder."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REQUIRED = ("out_root", "climate_root", "gpkg", "rho_nc")
OPTIONAL = ("population_dir", "ar6_dir", "results_root")

# File-name tags of the grid runs used in the manuscript (``--tag`` of
# scripts/run_model.py loads). The large grid files stay under out_root with
# these suffixes; every other result is written under results_root.
GRID_TAG = "r1106"          # main load runs (11 envelopes x 24/26/28 C x 4 SSPs)
WINDOW_TAG = "r1111w"       # window-only retrofit runs (S3W/S4W/S3WN/S4WN)
HELP = "Copy config/paths.example.yaml to config/paths.local.yaml and edit its paths."


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_paths(path=None) -> dict[str, Path]:
    """Explicit YAML > ADVCCR_PATHS > local YAML; ADVCCR_OUT overrides output.

    results_root (post-processing results) defaults to <repo>/results;
    ADVCCR_RESULTS overrides it.

    ADV_OUT is the legacy fallback when ADVCCR_OUT is unset.
    Output overrides are relative to the caller's working directory.
    """
    selected = path if path is not None else os.environ.get("ADVCCR_PATHS")
    source = Path(selected).expanduser() if selected is not None else (
        repo_root() / "config/paths.local.yaml"
    )
    source = source.resolve()
    try:
        with source.open(encoding="utf-8") as stream:
            values = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read paths YAML {source}: {exc}. {HELP}") from exc
    if not isinstance(values, dict):
        raise ValueError(f"Paths YAML {source} must be a mapping. {HELP}")
    missing = [key for key in REQUIRED if not values.get(key)]
    if missing:
        raise ValueError(f"Paths YAML {source} is missing required keys: "
                         f"{', '.join(missing)}. {HELP}")
    result = {}
    for key in REQUIRED + OPTIONAL:
        value = values.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Path '{key}' in {source} must be a nonempty string. {HELP}")
        value = Path(value).expanduser()
        result[key] = (value if value.is_absolute() else source.parent / value).resolve()
    # Default AR6 input: the Asian subset shipped in data/processed/ar6_asia.
    result.setdefault("ar6_dir", repo_root() / "data/processed/ar6_asia")
    result.setdefault("results_root", repo_root() / "results")
    if os.environ.get("ADVCCR_RESULTS"):
        result["results_root"] = Path(os.environ["ADVCCR_RESULTS"]).expanduser().resolve()
    override = os.environ.get("ADVCCR_OUT") or os.environ.get("ADV_OUT")
    if override:
        result["out_root"] = Path(override).expanduser().resolve()
    return result
