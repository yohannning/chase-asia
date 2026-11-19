"""Splicing, interpolation, and filter tests for internal-gain data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.internal_gains import (
    countries_without_ssp,
    load_light_app_intensity,
)


@pytest.fixture
def csv_path(tmp_path: Path) -> Path:
    path = tmp_path / "internal_gains.csv"
    path.write_text(
        "ISO3_CODE,SCENARIO,SOURCE_YEAR,LIGHTS_W.m2,APPLIANCES_W.m2\n"
        "AAA,Historic,2019,0,10\n"
        "AAA,Historic,2020,1,12\n"
        "AAA,Historic,2021,2,14\n"
        "AAA,SSP1,2025,6,24\n"
        "AAA,SSP1,2030,16,44\n"
        "AAA,SSP2,2025,10,30\n"
        "AAA,SSP2,2030,15,40\n"
        "BBB,Historic,2019,100,200\n"
        "BBB,Historic,2020,110,210\n"
        "BBB,Historic,2021,120,220\n",
        encoding="utf-8",
    )
    return path


def test_historic_rows_spliced_into_each_ssp(csv_path: Path) -> None:
    result = load_light_app_intensity(csv_path, annual=False)

    assert list(result.columns) == [
        "iso3", "ssp", "year", "g_light", "g_app"
    ]
    assert set(result["ssp"]) == {"SSP1", "SSP2"}
    assert not result.duplicated(["iso3", "ssp", "year"]).any()

    for scenario in ("SSP1", "SSP2"):
        historic = result.loc[
            result["ssp"].eq(scenario) & result["year"].le(2021)
        ]
        assert historic["iso3"].tolist() == ["AAA"] * 3
        assert historic["year"].tolist() == [2019, 2020, 2021]
        assert historic["g_light"].tolist() == [0.0, 1.0, 2.0]
        assert historic["g_app"].tolist() == [10.0, 12.0, 14.0]


@pytest.mark.parametrize(
    ("scenario", "expected_light", "expected_app"),
    [
        (
            "SSP1",
            [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16],
            [10, 12, 14, 16.5, 19, 21.5, 24, 28, 32, 36, 40, 44],
        ),
        (
            "SSP2",
            [0, 1, 2, 4, 6, 8, 10, 11, 12, 13, 14, 15],
            [10, 12, 14, 18, 22, 26, 30, 32, 34, 36, 38, 40],
        ),
    ],
)
def test_annual_interpolation(
    csv_path: Path,
    scenario: str,
    expected_light: list[float],
    expected_app: list[float],
) -> None:
    result = load_light_app_intensity(csv_path, ssp=scenario)

    # SSP1 bridge slopes: (6 - 2) / 4 = 1; (24 - 14) / 4 = 2.5.
    # SSP1 later slopes: (16 - 6) / 5 = 2; (44 - 24) / 5 = 4.
    # SSP2 bridge slopes: 2 and 4; later slopes: 1 and 2.
    assert result["year"].tolist() == list(range(2019, 2031))
    assert result["g_light"].tolist() == pytest.approx(expected_light)
    assert result["g_app"].tolist() == pytest.approx(expected_app)
    assert not result.isna().any().any()


def test_annual_preserves_observed_values(csv_path: Path) -> None:
    observed = load_light_app_intensity(csv_path, annual=False)
    annual = load_light_app_intensity(csv_path)
    keys = ["iso3", "ssp", "year"]

    expected = observed.set_index(keys)
    actual = annual.set_index(keys).loc[expected.index]
    pd.testing.assert_frame_equal(actual, expected)


def test_historic_only_country_excluded_and_reported(csv_path: Path) -> None:
    result = load_light_app_intensity(csv_path)

    assert set(result["iso3"]) == {"AAA"}
    assert countries_without_ssp(csv_path) == ["BBB"]
    assert load_light_app_intensity(csv_path, iso3="BBB").empty


@pytest.mark.parametrize(
    ("ssp", "iso3", "expected_ssps"),
    [
        ("SSP2", "AAA", {"SSP2"}),
        (["SSP1"], ["AAA"], {"SSP1"}),
        (["SSP1", "SSP2"], ["AAA", "BBB"], {"SSP1", "SSP2"}),
        (None, "AAA", {"SSP1", "SSP2"}),
        ("SSP1", None, {"SSP1"}),
    ],
)
def test_filters(
    csv_path: Path,
    ssp: str | list[str] | None,
    iso3: str | list[str] | None,
    expected_ssps: set[str],
) -> None:
    result = load_light_app_intensity(csv_path, ssp=ssp, iso3=iso3)

    assert set(result["ssp"]) == expected_ssps
    assert set(result["iso3"]) == {"AAA"}
    assert len(result) == 12 * len(expected_ssps)


@pytest.mark.parametrize(
    ("ssp", "iso3", "unknown"),
    [
        ("SSP9", None, ["SSP9"]),
        (["SSP1", "SSP8", "SSP9"], None, ["SSP8", "SSP9"]),
        ("SSP3", None, ["SSP3"]),
        ("Historic", None, ["Historic"]),
        (None, "ZZZ", ["ZZZ"]),
        (None, ["AAA", "YYY", "ZZZ"], ["YYY", "ZZZ"]),
    ],
)
def test_unknown_filters(
    csv_path: Path,
    ssp: str | list[str] | None,
    iso3: str | list[str] | None,
    unknown: list[str],
) -> None:
    with pytest.raises(ValueError) as exc_info:
        load_light_app_intensity(csv_path, ssp=ssp, iso3=iso3)

    for entry in unknown:
        assert entry in str(exc_info.value)


def test_annual_false_returns_only_observed_years(csv_path: Path) -> None:
    result = load_light_app_intensity(csv_path, annual=False)

    assert len(result) == 10
    for scenario in ("SSP1", "SSP2"):
        selected = result.loc[result["ssp"].eq(scenario)]
        assert selected["year"].tolist() == [2019, 2020, 2021, 2025, 2030]


@pytest.mark.parametrize(
    ("ssp", "iso3"),
    [([], None), (None, []), ("SSP1", "BBB")],
)
def test_empty_selection_retains_schema(
    csv_path: Path,
    ssp: str | list[str] | None,
    iso3: str | list[str] | None,
) -> None:
    result = load_light_app_intensity(csv_path, ssp=ssp, iso3=iso3)

    assert result.empty
    assert list(result.columns) == [
        "iso3", "ssp", "year", "g_light", "g_app"
    ]
