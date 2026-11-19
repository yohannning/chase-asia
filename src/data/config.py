"""Load model assumptions and resolve country-specific parameters."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

import yaml


def load_assumptions(path: str | PathLike[str]) -> dict:
    """Load YAML assumptions, requiring lifetime and renovation sections."""
    with Path(path).open(encoding="utf-8") as stream:
        assumptions = yaml.safe_load(stream)

    if not isinstance(assumptions, dict):
        raise ValueError("Assumptions must be a top-level YAML mapping.")

    missing = {"lifetime", "renovation"} - assumptions.keys()
    if missing:
        raise ValueError(
            f"Missing required assumptions keys: {', '.join(sorted(missing))}."
        )
    return assumptions


def lifetime_for(assumptions: dict, iso3: str) -> float:
    """Resolve a country lifetime from configured overrides and default."""
    settings = assumptions["lifetime"]
    return float(settings.get("overrides", {}).get(iso3, settings["default"]))


def renovation_params(
    assumptions: dict,
    scenario: str,
    iso3: str,
) -> tuple[float, float]:
    """Return annual renovation rate and maximum demolition recovery fraction."""
    scenarios = assumptions["renovation"]["scenarios"]
    if scenario not in scenarios:
        available = ", ".join(sorted(scenarios)) or "(none)"
        raise KeyError(
            f"Unknown renovation scenario {scenario!r}. Available: {available}."
        )

    settings = scenarios[scenario]
    params = dict(settings.get("default", settings))
    params.update(settings.get("overrides", {}).get(iso3, {}))
    return float(params["rr_annual"]), float(params["alpha_max"])


def load_constants(path: str | PathLike[str]) -> dict:
    """Load YAML constants, requiring air, building, and cooling sections."""
    with Path(path).open(encoding="utf-8") as stream:
        constants = yaml.safe_load(stream)

    if not isinstance(constants, dict):
        raise ValueError("Constants must be a top-level YAML mapping.")

    missing = {"air", "building", "cooling"} - constants.keys()
    if missing:
        raise ValueError(
            f"Missing required constants keys: {', '.join(sorted(missing))}."
        )
    return constants
