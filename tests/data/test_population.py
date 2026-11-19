"""Population aggregation, country normalization and interpolation tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from rasterio.transform import Affine, from_origin

from src.data.population import (
    build_population_0p5,
    interp_population_years,
    load_population,
    population_weights,
)


def _write_tif(
    path: Path,
    values: np.ndarray,
    crs: str,
    transform: Affine,
) -> None:
    import rasterio

    ny, nx = values.shape
    with rasterio.open(
        path, "w", driver="GTiff", height=ny, width=nx, count=1,
        dtype="float32", crs=crs, transform=transform, nodata=np.nan,
    ) as dst:
        dst.write(values.astype(np.float32), 1)


def test_build_population_global_grid_and_sums(tmp_path: Path) -> None:
    values = np.arange(1, 65, dtype=np.float32).reshape(8, 8)
    values[0, 0] = np.nan
    values[3, 4] = np.nan
    baseline = tmp_path / "2020.tif"
    future_dir = tmp_path / "ssp"
    future_dir.mkdir()

    _write_tif(
        baseline, values, "EPSG:4326",
        from_origin(10.1, 10.3, 1.0 / 120.0, 1.0 / 120.0),
    )
    _write_tif(
        future_dir / "2030.tif", values * 2.0, "EPSG:6933",
        from_origin(1_000_000.0, 1_000_000.0, 1000.0, 1000.0),
    )
    output = tmp_path / "processed" / "population.nc"
    assert build_population_0p5(
        baseline, future_dir, output, decades=[2030],
    ) == output

    with load_population(output, chunks={"year": 1}) as result:
        assert result["pop"].dims == ("year", "lat", "lon")
        assert result["pop"].shape == (2, 360, 720)
        assert result["pop"].dtype == np.float32
        assert result["pop"].attrs["units"] == "persons per cell"
        np.testing.assert_array_equal(result.year, [2020, 2030])
        np.testing.assert_array_equal(
            result.lat, 89.75 - 0.5 * np.arange(360),
        )
        np.testing.assert_array_equal(
            result.lon, -179.75 + 0.5 * np.arange(720),
        )
        np.testing.assert_allclose(
            result["pop"].sum(("lat", "lon")).compute(),
            [np.nansum(values), 2.0 * np.nansum(values)],
            rtol=0.005,
        )
        assert bool(result["pop"].notnull().all().compute().item())
        assert float(result["pop"].sel(year=2020, lat=89.75, lon=-179.75)) == 0.0
        assert result["pop"].encoding["zlib"]
        assert result["pop"].encoding["complevel"] == 4


def test_population_weights_normalize_and_fall_back() -> None:
    coords = {"lat": [0.5, 0.0], "lon": [100.0, 100.5, 101.0]}
    pop = xr.DataArray(
        [[10.0, 30.0, 1000.0], [0.0, 0.0, 9000.0]],
        dims=("lat", "lon"),
        coords=coords,
    )
    mask = xr.DataArray(
        [[1, 1, 0], [2, 2, 0]],
        dims=("lat", "lon"),
        coords=coords,
        attrs={"iso3_order": ["AAA", "BBB"]},
    )
    result = population_weights(pop.chunk({"lat": 1}), mask).compute()
    assert result.dims == ("lat", "lon")
    assert result.attrs["iso3_order"] == ["AAA", "BBB"]
    for country_id in (1, 2):
        assert float(result.where(mask == country_id).sum()) == pytest.approx(1.0)
    np.testing.assert_allclose(result.values[:, :2], [[0.25, 0.75], [0.5, 0.5]])
    assert bool(result.isel(lon=2).isnull().all())


def test_population_weights_reject_misaligned_coordinates() -> None:
    pop = xr.DataArray(
        [[1.0]], dims=("lat", "lon"), coords={"lat": [0.0], "lon": [1.0]},
    )
    mask = xr.DataArray(
        [[1]], dims=("lat", "lon"), coords={"lat": [0.5], "lon": [1.0]},
        attrs={"iso3_order": ["AAA"]},
    )
    with pytest.raises(ValueError):
        population_weights(pop, mask)


def test_interp_population_midpoint_and_clamping() -> None:
    ds = xr.Dataset(
        {"pop": (
            ("year", "lat", "lon"),
            np.asarray([[[10.0, 20.0]], [[30.0, 60.0]]], dtype=np.float32),
            {"units": "persons per cell"},
        )},
        coords={"year": [2020, 2030], "lat": [0.0], "lon": [1.0, 1.5]},
    )
    midpoint = interp_population_years(ds, 2025)
    assert midpoint.dims == ("lat", "lon")
    np.testing.assert_allclose(midpoint, [[20.0, 40.0]])
    assert midpoint.attrs["units"] == "persons per cell"
    xr.testing.assert_identical(interp_population_years(ds, 1900), ds["pop"][0])
    xr.testing.assert_identical(interp_population_years(ds, 2200), ds["pop"][-1])
    xr.testing.assert_identical(
        interp_population_years(ds.isel(year=[0]), 2025),
        ds["pop"][0],
    )
