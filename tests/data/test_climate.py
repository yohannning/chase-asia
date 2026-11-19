"""Synthetic ISIMIP3b discovery, lazy loading, and country aggregation tests."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.data.climate import (
    country_daily_mean,
    country_mask,
    find_climate_files,
    load_climate,
)


_GCM = "gfdl-esm4"
_SCENARIO = "ssp245"
_LAT = [30.0, 20.0, 10.0, 0.0, -10.0]
_LON = [-20.0, -10.0, 0.0, 10.0, 20.0]


def _filename(start: int, end: int, var: str = "tas") -> str:
    return (
        f"{_GCM}_r1i1p1f1_w5e5_{_SCENARIO}_{var}"
        f"_global_daily_{start}_{end}.nc"
    )


@pytest.fixture
def climate_root(tmp_path: Path) -> Path:
    root = tmp_path / "climate"
    directory = root / _GCM / _SCENARIO / "tas"
    directory.mkdir(parents=True)
    # Create the later file first to avoid relying on creation order.
    for start, end, temperature in (
        (2017, 2018, 282.15),
        (2015, 2016, 280.15),
    ):
        time = pd.date_range(f"{start}-01-01", f"{end}-12-31", freq="D")
        ds = xr.Dataset(
            {
                "tas": (
                    ("time", "lat", "lon"),
                    np.full((len(time), len(_LAT), len(_LON)), temperature),
                    {"units": "K", "long_name": "Near-surface air temperature"},
                )
            },
            coords={"time": time, "lat": _LAT, "lon": _LON},
        )
        ds.to_netcdf(directory / _filename(start, end))
        ds.close()
    return root


@pytest.fixture
def boundaries_path(tmp_path: Path) -> Path:
    # Padding AAA by 0.5 degrees brings lat=20 and lon=+/-10 into the crop.
    gdf = gpd.GeoDataFrame(
        {"GID_0": ["AAA", "BBB"]},
        geometry=gpd.GeoSeries.from_wkt(
            [
                "POLYGON ((-9.6 -0.4, 9.6 -0.4, 9.6 19.6, "
                "-9.6 19.6, -9.6 -0.4))",
                "POLYGON ((19 29, 21 29, 21 31, 19 31, 19 29))",
            ],
            crs="EPSG:4326",
        ),
    )
    path = tmp_path / "countries.gpkg"
    gdf.to_file(path, layer="ADM_0", driver="GPKG", index=False)
    return path


def test_find_pattern_and_sort(climate_root: Path) -> None:
    directory = climate_root / _GCM / _SCENARIO / "tas"
    for name in (
        # Any ensemble member is accepted (ukesm uses r1i1p1f2), so an
        # alternate member with a distinct year range must be INCLUDED.
        _filename(2019, 2020).replace("r1i1p1f1", "r2i1p1f1"),
        _filename(2019, 2020, "huss"),
        _filename(2019, 2020).replace("2019_2020", "2019_bad"),
        _filename(2019, 2020) + ".bak",
        _filename(2021, 2022).replace("w5e5", "x5e5"),
    ):
        (directory / name).touch()

    result = find_climate_files(climate_root, _GCM, _SCENARIO, "tas")

    assert result == [
        directory / _filename(2015, 2016),
        directory / _filename(2017, 2018),
        directory / _filename(2019, 2020).replace("r1i1p1f1", "r2i1p1f1"),
    ]
    assert all(isinstance(path, Path) for path in result)


@pytest.mark.parametrize(
    ("years", "expected"),
    [
        ((2014, 2015), [(2015, 2016)]),
        ((2016, 2016), [(2015, 2016)]),
        ((2016, 2017), [(2015, 2016), (2017, 2018)]),
        ((2018, 2019), [(2017, 2018)]),
    ],
)
def test_find_year_overlap(
    climate_root: Path,
    years: tuple[int, int],
    expected: list[tuple[int, int]],
) -> None:
    result = find_climate_files(
        climate_root, _GCM, _SCENARIO, "tas", years=years,
    )

    assert [path.name for path in result] == [
        _filename(start, end) for start, end in expected
    ]


def test_find_no_matches(climate_root: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_climate_files(climate_root, _GCM, _SCENARIO, "tas", (2020, 2021))
    with pytest.raises(FileNotFoundError):
        find_climate_files(climate_root, _GCM, _SCENARIO, "huss")
    with pytest.raises(FileNotFoundError):
        find_climate_files(climate_root / "missing", _GCM, _SCENARIO, "tas")


def test_find_reversed_years(climate_root: Path) -> None:
    with pytest.raises(ValueError, match="years"):
        find_climate_files(climate_root, _GCM, _SCENARIO, "tas", (2018, 2015))


def test_load_concat_conversion_and_laziness(climate_root: Path) -> None:
    with load_climate(climate_root, _GCM, _SCENARIO, "tas") as ds:
        expected_time = pd.date_range("2015-01-01", "2018-12-31")
        np.testing.assert_array_equal(ds.time.values, expected_time.values)
        assert ds.chunks is not None
        assert ds.tas.chunks is not None
        assert max(ds.chunks["time"]) <= 365
        assert ds.tas.attrs["units"] == "degC"
        assert ds.tas.attrs["long_name"] == "Near-surface air temperature"
        assert {key: ds.attrs[key] for key in ("gcm", "scenario", "var")} == {
            "gcm": _GCM, "scenario": _SCENARIO, "var": "tas",
        }
        sample = ds.tas.sel(
            time=["2015-01-01", "2017-01-01"]
        ).isel(lat=0, lon=0).compute()
        np.testing.assert_allclose(sample.values, [7.0, 9.0])


def test_load_year_slice_and_chunk_override(climate_root: Path) -> None:
    with load_climate(
        climate_root, _GCM, _SCENARIO, "tas",
        years=(2016, 2017), chunks={"time": 17},
    ) as ds:
        expected_time = pd.date_range("2016-01-01", "2017-12-31")
        np.testing.assert_array_equal(ds.time.values, expected_time.values)
        assert ds.tas.chunks is not None
        assert max(ds.chunks["time"]) <= 17


@pytest.mark.parametrize("iso3", ["AAA", ["AAA"]])
def test_load_country_bbox(
    climate_root: Path,
    boundaries_path: Path,
    iso3: str | list[str],
) -> None:
    with load_climate(
        climate_root, _GCM, _SCENARIO, "tas",
        iso3=iso3, boundaries=boundaries_path,
    ) as ds:
        np.testing.assert_array_equal(ds.lat.values, [20.0, 10.0, 0.0])
        np.testing.assert_array_equal(ds.lon.values, [-10.0, 0.0, 10.0])
        assert ds.sizes["lat"] < len(_LAT)
        assert ds.sizes["lon"] < len(_LON)
        assert ds.tas.chunks is not None
        # Bbox cropping retains cells outside the precise country polygon.
        edge = ds.tas.isel(time=0, lat=0, lon=0).compute().item()
        assert edge == pytest.approx(7.0)


def test_load_requires_boundaries(climate_root: Path) -> None:
    with pytest.raises(ValueError, match="boundaries"):
        load_climate(climate_root, _GCM, _SCENARIO, "tas", iso3="AAA")


@pytest.mark.parametrize(("var", "units", "value"), [
    ("huss", "kg/kg", 0.012),
    ("rsds", "W/m2", 150.0),
])
def test_load_other_units_unchanged(
    tmp_path: Path, var: str, units: str, value: float,
) -> None:
    directory = tmp_path / _GCM / _SCENARIO / var
    directory.mkdir(parents=True)
    source = xr.Dataset(
        {
            var: (
                ("time", "lat", "lon"),
                np.full((2, 2, 2), value),
                {"units": units},
            )
        },
        coords={
            "time": pd.date_range("2015-01-01", periods=2),
            "lat": [10.0, 0.0],
            "lon": [0.0, 10.0],
        },
    )
    source.to_netcdf(directory / _filename(2015, 2015, var))
    source.close()

    with load_climate(tmp_path, _GCM, _SCENARIO, var) as ds:
        assert ds[var].attrs["units"] == units
        assert ds[var].chunks is not None
        np.testing.assert_allclose(ds[var].compute().values, value)


@pytest.fixture
def mask_countries() -> gpd.GeoDataFrame:
    gdf = gpd.GeoDataFrame(
        {"GID_0": ["AAA", "BBB"]},
        geometry=gpd.GeoSeries.from_wkt(
            [
                "POLYGON ((-0.4 -0.4, 0.4 -0.4, 0.4 60.4, "
                "-0.4 60.4, -0.4 -0.4))",
                "POLYGON ((0.6 59.6, 1.4 59.6, 1.4 60.4, "
                "0.6 60.4, 0.6 59.6))",
            ],
            crs="EPSG:4326",
        ),
    )
    gdf.index = [19, 7]
    return gdf


@pytest.mark.parametrize("ascending", [False, True])
def test_country_mask(
    mask_countries: gpd.GeoDataFrame, ascending: bool,
) -> None:
    lat = [0.0, 60.0] if ascending else [60.0, 0.0]
    result = country_mask(mask_countries, lat, [0.0, 1.0, 2.0])
    expected = np.array([[1, 2, 0], [1, 0, 0]])

    assert result.dims == ("lat", "lon")
    assert np.issubdtype(result.dtype, np.integer)
    assert result.attrs["iso3_order"] == ["AAA", "BBB"]
    np.testing.assert_array_equal(result.lat.values, lat)
    np.testing.assert_array_equal(
        result.values, expected[::-1] if ascending else expected,
    )


@pytest.fixture
def daily_data() -> xr.DataArray:
    return xr.DataArray(
        [
            [[10.0, 50.0, 999.0], [20.0, 999.0, 999.0]],
            [[30.0, np.nan, 999.0], [60.0, 999.0, 999.0]],
        ],
        dims=("time", "lat", "lon"),
        coords={
            "time": pd.date_range("2015-01-01", periods=2),
            "lat": [60.0, 0.0],
            "lon": [0.0, 1.0, 2.0],
        },
        name="tas",
    ).chunk({"time": 1})


@pytest.mark.parametrize("as_dataset", [False, True])
@pytest.mark.parametrize("weight_by_area", [False, True])
def test_country_daily_mean(
    mask_countries: gpd.GeoDataFrame,
    daily_data: xr.DataArray,
    as_dataset: bool,
    weight_by_area: bool,
) -> None:
    mask = country_mask(mask_countries, daily_data.lat, daily_data.lon)
    data = daily_data.to_dataset() if as_dataset else daily_data
    result = country_daily_mean(
        data, mask, ["AAA", "BBB", "CCC"],
        weight_by_area=weight_by_area,
    )
    # cos(60)=0.5 and cos(0)=1; AAA has one cell at each latitude.
    aaa = [50.0 / 3.0, 50.0] if weight_by_area else [15.0, 45.0]
    expected = pd.DataFrame(
        {
            "iso3": ["AAA", "AAA", "BBB", "BBB", "CCC", "CCC"],
            "time": list(daily_data.time.values) * 3,
            "value": [*aaa, 50.0, np.nan, np.nan, np.nan],
        }
    )

    pd.testing.assert_frame_equal(result, expected)
    # Reuse the same spatial mask with a different climate variable.
    reused = country_daily_mean(
        (daily_data + 2).rename("rsds"), mask, ["AAA", "BBB", "CCC"],
        var="rsds", weight_by_area=weight_by_area,
    )
    np.testing.assert_allclose(
        reused["value"], result["value"] + 2, equal_nan=True,
    )


def test_country_daily_mean_variable_selection(
    mask_countries: gpd.GeoDataFrame, daily_data: xr.DataArray,
) -> None:
    mask = country_mask(mask_countries, daily_data.lat, daily_data.lon)
    ds = xr.Dataset({"tas": daily_data, "rsds": daily_data + 100})

    with pytest.raises(ValueError, match="Specify var"):
        country_daily_mean(ds, mask, ["AAA", "BBB"])
    with pytest.raises(ValueError, match="Unknown climate variable"):
        country_daily_mean(ds, mask, ["AAA", "BBB"], var="huss")

    result = country_daily_mean(ds, mask, ["AAA", "BBB"], var="rsds")
    expected = country_daily_mean(daily_data, mask, ["AAA", "BBB"])
    np.testing.assert_allclose(
        result["value"], expected["value"] + 100, equal_nan=True,
    )


def test_country_daily_mean_rejects_different_grid(
    mask_countries: gpd.GeoDataFrame, daily_data: xr.DataArray,
) -> None:
    mask = country_mask(mask_countries, daily_data.lat, daily_data.lon)
    mask = mask.assign_coords(lon=[0.1, 1.1, 2.1])

    with pytest.raises(ValueError):
        country_daily_mean(daily_data, mask, ["AAA", "BBB"])



@pytest.fixture
def in_memory_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> gpd.GeoDataFrame:
    def unexpected_read(*args, **kwargs):
        pytest.fail("GeoDataFrame boundaries must not trigger a gpkg read.")

    monkeypatch.setattr(gpd, "read_file", unexpected_read)
    return gpd.GeoDataFrame(
        {"GID_0": ["AAA", "BBB"]},
        geometry=gpd.GeoSeries.from_wkt(
            [
                "POLYGON ((-9.6 -0.4, 9.6 -0.4, 9.6 19.6, "
                "-9.6 19.6, -9.6 -0.4))",
                "POLYGON ((19 29, 21 29, 21 31, 19 31, 19 29))",
            ],
            crs="EPSG:4326",
        ),
    )


@pytest.mark.parametrize("iso3", ["AAA", ["AAA"]])
def test_load_country_bbox_geodataframe(
    climate_root: Path,
    in_memory_boundaries: gpd.GeoDataFrame,
    iso3: str | list[str],
) -> None:
    with load_climate(
        climate_root, _GCM, _SCENARIO, "tas",
        iso3=iso3, boundaries=in_memory_boundaries,
    ) as ds:
        # Same padded crop as test_load_country_bbox's path input.
        np.testing.assert_array_equal(ds.lat.values, [20.0, 10.0, 0.0])
        np.testing.assert_array_equal(ds.lon.values, [-10.0, 0.0, 10.0])
        assert ds.sizes["lat"] < len(_LAT)
        assert ds.sizes["lon"] < len(_LON)
        assert ds.tas.chunks is not None
        edge = ds.tas.isel(time=0, lat=0, lon=0).compute().item()
        assert edge == pytest.approx(7.0)

    assert in_memory_boundaries["GID_0"].tolist() == ["AAA", "BBB"]


@pytest.mark.parametrize(
    ("iso3", "message"),
    [
        ("ZZZ", "Unknown ISO3 codes: ZZZ"),
        (["ZZZ", "AAA", "CCC", "ZZZ"], "Unknown ISO3 codes: CCC, ZZZ"),
    ],
)
def test_load_unknown_iso3_geodataframe(
    climate_root: Path,
    in_memory_boundaries: gpd.GeoDataFrame,
    iso3: str | list[str],
    message: str,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        load_climate(
            climate_root, _GCM, _SCENARIO, "tas",
            iso3=iso3, boundaries=in_memory_boundaries,
        )

    assert str(exc_info.value) == message
