"""Tests for the precomputed floor-area and population table loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.urban import load_ssp_drivers, load_urban_land

TABLE = Path(__file__).resolve().parents[2] / "data/processed/floor_area_pop.csv"


def test_table_columns_and_coverage() -> None:
    frame = load_ssp_drivers(TABLE)
    assert frame.columns.tolist() == ["iso3", "ssp", "year", "pop", "floor_m2"]
    assert set(frame["ssp"]) == {"SSP1", "SSP2", "SSP3", "SSP5"}
    assert frame["year"].min() == 2020 and frame["year"].max() == 2100
    assert frame.groupby(["iso3", "ssp"]).size().eq(81).all()
    assert (frame[["pop", "floor_m2"]] > 0).all().all()


def test_filters_and_ignored_compat_arguments() -> None:
    frame = load_ssp_drivers(
        TABLE, symbols=("population",), iso3="KOR", ssp=["SSP2"],
        supplement_path="ignored.csv",
    )
    assert set(frame["iso3"]) == {"KOR"} and set(frame["ssp"]) == {"SSP2"}


def test_unknown_filters_listed() -> None:
    with pytest.raises(ValueError, match="Unknown iso3 entries: YYY, ZZZ."):
        load_ssp_drivers(TABLE, iso3=["KOR", "ZZZ", "YYY"])
    with pytest.raises(ValueError, match="Unknown ssp entries: SSP9."):
        load_ssp_drivers(TABLE, ssp="SSP9")


def test_urban_land_loader_is_a_documented_stub() -> None:
    with pytest.raises(NotImplementedError, match="Supplementary Note S2"):
        load_urban_land("unused.csv")
