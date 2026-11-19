import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from shapely.geometry import box

from src.util.raster import clip_to_country, open_raster, zonal_stat


def grid():
    return xr.DataArray(
        [[2.0, 4.0], [10.0, 14.0]],
        dims=("lat", "lon"), coords={"lat": [0.0, 60.0], "lon": [0.5, 1.5]},
        name="sample",
    ).rio.write_crs("EPSG:4326")


def test_longitude_normalization(monkeypatch):
    source = xr.Dataset(
        {"sample": (("time", "lat", "lon"), np.arange(8).reshape(1, 2, 4))},
        coords={"time": [0], "lat": [-45, 45], "lon": [0, 90, 180, 270]},
    )
    closed = []
    source.set_close(lambda: closed.append(True))

    def open_dataset(path, **kwargs):
        assert str(path) == "unused.nc"
        assert kwargs["decode_coords"] == "all"
        return source

    monkeypatch.setattr(xr, "open_dataset", open_dataset)
    result = open_raster("unused.nc")
    try:
        np.testing.assert_array_equal(result.lon, [-180, -90, 0, 90])
        np.testing.assert_array_equal(
            result["sample"], source["sample"].isel(lon=[2, 3, 0, 1]),
        )
        assert result.rio.crs.to_epsg() == 4326
        assert result.rio.x_dim == "lon"
    finally:
        result.close()
    assert closed == [True]


def test_clip_square():
    da = xr.DataArray(
        np.arange(16, dtype=float).reshape(4, 4),
        dims=("lat", "lon"),
        coords={"lat": [0.5, 1.5, 2.5, 3.5], "lon": [0.5, 1.5, 2.5, 3.5]},
        name="sample",
    ).rio.write_crs("EPSG:4326")
    geometry = box(1, 1, 3, 3)
    result = clip_to_country(da, geometry)
    np.testing.assert_array_equal(result, [[5, 6], [9, 10]])
    result_ds = clip_to_country(da.to_dataset(), geometry)
    assert isinstance(result_ds, xr.Dataset)
    xr.testing.assert_equal(result_ds["sample"], result)
    small = box(0.9, 0.9, 1.1, 1.1)
    touched = clip_to_country(da, small, all_touched=True)
    assert touched.shape == (2, 2)


def test_zonal_weighted_mean():
    gdf = gpd.GeoDataFrame(
        {"GID_0": ["AAA", "BBB"]},
        geometry=[box(0, -30, 2, 89), box(20, 0, 22, 2)], crs="EPSG:4326",
    )
    da = grid()
    result = zonal_stat(da, gdf)
    # cos(0) = 1, cos(60) = 0.5.
    expected = (2 + 4 + 0.5 * (10 + 14)) / (2 + 2 * 0.5)
    assert result.index.name == "GID_0"
    assert result.loc["AAA", "value"] == pytest.approx(expected)
    assert np.isnan(result.loc["BBB", "value"])
    assert zonal_stat(da, gdf, weight_by_area=False).loc["AAA", "value"] == 7.5
    assert zonal_stat(da, gdf, stat="sum").loc["AAA", "value"] == 30.0
    ds = xr.Dataset({"sample": da, "other": da * 2})
    with pytest.raises(ValueError, match="Specify var"):
        zonal_stat(ds, gdf)
    assert zonal_stat(ds, gdf, var="sample").loc["AAA", "value"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="stat"):
        zonal_stat(da, gdf, stat="median")


def test_missing_values():
    gdf = gpd.GeoDataFrame(
        {"GID_0": ["AAA"]}, geometry=[box(0, -30, 2, 89)], crs="EPSG:4326",
    )
    da = grid()
    da.values[0, 0] = -9999
    da = da.rio.write_nodata(-9999)
    expected = (4 + 0.5 * (10 + 14)) / (1 + 2 * 0.5)
    assert zonal_stat(da, gdf).loc["AAA", "value"] == pytest.approx(expected)
    da.values[:] = -9999
    assert np.isnan(zonal_stat(da, gdf).loc["AAA", "value"])
    assert np.isnan(zonal_stat(da, gdf, stat="sum").loc["AAA", "value"])
