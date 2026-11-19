"""Tests for floor-area targets read from the precomputed table."""

from __future__ import annotations

import pandas as pd
import pytest

from src.run.stock_dynamic import floor_area_targets


def _drivers(years: list[int], floor: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "iso3": "KOR", "ssp": "SSP2", "year": years,
        "pop": [5.0e7] * len(years), "floor_m2": floor,
    })


def test_floor_area_targets_returns_table_values() -> None:
    drivers = _drivers([2020, 2025, 2030], [1.5e9, 1.6e9, 1.7e9])
    targets = floor_area_targets(drivers, None, None, [2030, 2020, 2025])
    assert list(targets) == [2020, 2025, 2030]
    assert targets == {2020: 1.5e9, 2025: 1.6e9, 2030: 1.7e9}
    assert all(isinstance(value, float) for value in targets.values())


def test_floor_area_targets_ignores_land_and_gamma() -> None:
    drivers = _drivers([2020, 2025], [1.0e9, 1.1e9])
    land = pd.DataFrame({"year": [2020], "urban_land_km2": [1.0]})
    assert floor_area_targets(drivers, land, 3.0, [2020, 2025]) == (
        floor_area_targets(drivers, None, None, [2020, 2025])
    )


def test_floor_area_targets_subset_of_years() -> None:
    drivers = _drivers([2020, 2025, 2030], [1.5e9, 1.6e9, 1.7e9])
    assert floor_area_targets(drivers, None, None, [2025]) == {2025: 1.6e9}


def test_floor_area_targets_missing_year() -> None:
    drivers = _drivers([2020, 2025], [1.5e9, 1.6e9])
    with pytest.raises(ValueError, match=r"Missing floor-area inputs for years: \[2030\]"):
        floor_area_targets(drivers, None, None, [2020, 2030])


def test_floor_area_targets_missing_value() -> None:
    drivers = _drivers([2020, 2025], [1.5e9, float("nan")])
    with pytest.raises(ValueError, match="2025"):
        floor_area_targets(drivers, None, None, [2020, 2025])


def test_floor_area_targets_duplicate_year() -> None:
    drivers = _drivers([2020, 2020, 2025], [1.5e9, 1.5e9, 1.6e9])
    with pytest.raises(ValueError, match="Duplicate years in drivers"):
        floor_area_targets(drivers, None, None, [2020, 2025])


def test_floor_area_targets_empty_request() -> None:
    assert floor_area_targets(_drivers([2020], [1.0e9]), None, None, []) == {}
