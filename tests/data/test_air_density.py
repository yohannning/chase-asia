"""Small-grid tests for chunked density aggregation and orientation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from src.data.air_density import build_rho_0p5, load_rho


@pytest.mark.parametrize("ascending_lat", [True, False])
@pytest.mark.parametrize("descending_lon", [True, False])
def test_coarsen_nan_handling_and_orientation(
    tmp_path: Path,
    ascending_lat: bool,
    descending_lon: bool,
) -> None:
    values = np.arange(128, dtype=np.float64).reshape(8, 16) / 1000.0 + 1.0
    values[0:4, 0:4] = np.nan
    values[4:6, 4:8] = np.nan
    latitude = 10.0 + (np.arange(8) + 0.5) / 240.0
    longitude = 20.0 + (np.arange(16) + 0.5) / 240.0
    source = xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={"lat": latitude, "lon": longitude},
        name="rho_dry_air",
        attrs={"units": "kg/m3", "source": "synthetic", "note": "original"},
    )
    if not ascending_lat:
        source = source.sortby("lat", ascending=False)
    if descending_lon:
        source = source.sortby("lon", ascending=False)
    src_path = tmp_path / "source.nc"
    out_path = tmp_path / "result.nc"
    source.to_dataset().to_netcdf(src_path)

    assert build_rho_0p5(src_path, out_path, factor=4) == out_path
    expected = np.empty((2, 4))
    for row in range(2):
        for col in range(4):
            block = values[row * 4:(row + 1) * 4, col * 4:(col + 1) * 4]
            expected[1 - row, col] = (
                np.nan if np.isnan(block).all() else np.nanmean(block)
            )

    result = load_rho(out_path)
    try:
        assert result.name == "rho_dry_air"
        assert result.dims == ("lat", "lon")
        assert result.shape == (2, 4)
        np.testing.assert_allclose(result, expected, equal_nan=True)
        assert np.all(np.diff(result.lat.values) < 0)
        assert np.all(np.diff(result.lon.values) > 0)
        np.testing.assert_allclose(
            result.lat, latitude.reshape(2, 4).mean(axis=1)[::-1],
        )
        np.testing.assert_allclose(
            result.lon, longitude.reshape(4, 4).mean(axis=1),
        )
        assert np.isnan(result.values[1, 0])
        assert result.values[0, 1] == pytest.approx(
            values[6:8, 4:8].mean(),
        )
        assert result.attrs["units"] == "kg/m3"
        assert result.attrs["source"] == "synthetic"
        assert result.attrs["note"] == (
            "original; aggregated to 0.5 deg cell mean over land cells"
        )
        assert result.encoding["zlib"]
        assert result.encoding["complevel"] == 4
    finally:
        result.close()

    filled = load_rho(out_path, fill_value=1.225)
    try:
        assert float(filled[1, 0]) == pytest.approx(1.225)
        assert bool(filled.notnull().all())
    finally:
        filled.close()


def test_coarsen_requires_exact_blocks(tmp_path: Path) -> None:
    source = xr.Dataset(
        {"rho_dry_air": (("lat", "lon"), np.ones((7, 16)))},
        coords={"lat": np.arange(7), "lon": np.arange(16)},
    )
    src_path = tmp_path / "source.nc"
    source.to_netcdf(src_path)
    with pytest.raises(ValueError, match="divisible"):
        build_rho_0p5(src_path, tmp_path / "result.nc", factor=4)
