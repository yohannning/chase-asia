"""Scalar envelope vectors and pure component-wise retrofit rules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple


class Performance(NamedTuple):
    u_wall: float
    u_roof: float
    u_window: float
    u_floor: float
    shgc: float
    f_shade: float
    n50: float
    alpha_roof: float


PACKAGE_MASKS = {
    "P1": ("u_window", "shgc", "f_shade"),
    "P2": ("u_window", "shgc", "f_shade", "u_roof", "alpha_roof"),
    "P3": ("u_window", "shgc", "f_shade", "u_roof", "alpha_roof", "u_wall", "n50"),
    # P2 plus airtightness: cooling-dominated retrofits when enabled by
    # scenario.cooling_dominated_n50_retrofit (config/assumptions.yaml).
    "P2N": ("u_window", "shgc", "f_shade", "u_roof", "alpha_roof", "n50"),
}


def apply_package(x_before: Performance, x_target: Performance, package: str,
                  ht: str, overrides: Mapping[str, float | bool]) -> Performance:
    """Apply a mask and resolved numeric overrides without worsening U/n50.

    Cooling-dominated P3 is restricted to P2. Wall/n50 limits are floors
    on the target, never reasons to worsen an already better component.
    """
    if package not in PACKAGE_MASKS or ht not in ("single", "multi"):
        raise ValueError("Unknown retrofit package or housing type.")
    if package == "P3" and overrides.get("cooling_dominated", False):
        package = "P2"
    target = x_target._asdict()
    if ht == "multi" and "internal_wall_mf" in overrides:
        target["u_wall"] = max(target["u_wall"], overrides["internal_wall_mf"])
    if "n50_cap" in overrides:
        target["n50"] = max(target["n50"], overrides["n50_cap"])
    updates = {}
    for name in PACKAGE_MASKS[package]:
        value = target[name]
        updates[name] = min(getattr(x_before, name), value) if (
            name.startswith("u_") or name == "n50"
        ) else value
    return x_before._replace(**updates)
