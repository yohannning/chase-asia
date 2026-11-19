"""Open, clip, and aggregate rectilinear rasters."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray  # Registers the xarray rio accessor.
import xarray as xr
from rioxarray.exceptions import NoDataInBounds
from shapely.geometry.base import BaseGeometry

from .boundaries import country_geometry


def _spatial(obj: xr.DataArray | xr.Dataset) -> xr.DataArray | xr.Dataset:
    for x, y in (("lon", "lat"), ("longitude", "latitude"), ("x", "y")):
        if x in obj.dims and y in obj.dims:
            if any(c not in obj.coords or obj[c].dims != (c,) for c in (x, y)):
                raise ValueError("Spatial coordinates must be one-dimensional.")
            return obj.rio.set_spatial_dims(x_dim=x, y_dim=y)
    raise ValueError("Expected lon/lat, longitude/latitude, or x/y dimensions.")


def _variable(obj: xr.DataArray | xr.Dataset, var: str | None) -> xr.DataArray:
    if isinstance(obj, xr.DataArray):
        if var is not None and var != obj.name:
            raise ValueError(f"DataArray is not named {var!r}.")
        return obj
    if var is None:
        if len(obj.data_vars) != 1:
            raise ValueError("Specify var for a Dataset with multiple variables.")
        var = next(iter(obj.data_vars))
    if var not in obj.data_vars:
        raise ValueError(f"Unknown raster variable: {var!r}")
    return obj[var]


def open_raster(path: str | Path) -> xr.DataArray | xr.Dataset:
    """Open a GeoTIFF or NetCDF; the caller must close the returned object.

    NetCDF must have a regular rectilinear grid. Missing NetCDF CRS defaults
    to EPSG:4326. Geographic longitude is wrapped to [-180, 180) and sorted.
    GeoTIFFs must already declare a CRS. Nodata values are decoded as NaN.
    """
    suffix = Path(path).suffix.lower()
    if suffix in {".tif", ".tiff"}:
        source = rioxarray.open_rasterio(path, masked=True)
    elif suffix == ".nc":
        source = xr.open_dataset(path, decode_coords="all")
    else:
        raise ValueError(f"Unsupported raster extension: {suffix}")
    try:
        obj = _spatial(source)
        if obj.rio.crs is None:
            if suffix != ".nc":
                raise ValueError("GeoTIFF has no CRS.")
            obj = obj.rio.write_crs("EPSG:4326")
        x, y = obj.rio.x_dim, obj.rio.y_dim
        if suffix == ".nc" and obj.rio.crs.is_geographic:
            attrs = dict(obj[x].attrs)
            obj = obj.assign_coords({x: ((obj[x] + 180) % 360) - 180}).sortby(x)
            obj[x].attrs = attrs
            if obj.get_index(x).has_duplicates:
                raise ValueError("Longitude wrapping produced duplicate coordinates.")
            obj = obj.rio.set_spatial_dims(x_dim=x, y_dim=y)
            obj = obj.rio.write_transform(obj.rio.transform(recalc=True))
        if obj is not source:
            obj.set_close(source.close)
        return obj
    except Exception:
        source.close()
        raise


def clip_to_country(
    da: xr.DataArray | xr.Dataset,
    geometry: BaseGeometry,
    *,
    all_touched: bool = False,
    var: str | None = None,
) -> xr.DataArray | xr.Dataset:
    """Clip to an EPSG:4326 geometry, preserving DataArray/Dataset type.

    A Dataset returns only the selected variable; var may be omitted when
    there is exactly one data variable. No overlapping cells raises
    NoDataInBounds. The raster must have a CRS.
    """
    selected = _variable(da, var)
    obj = da[[selected.name]] if isinstance(da, xr.Dataset) else selected
    obj = _spatial(obj)
    if obj.rio.crs is None:
        raise ValueError("Raster must have a CRS.")
    return obj.rio.clip(
        [geometry.__geo_interface__], crs="EPSG:4326",
        all_touched=all_touched, drop=True,
    )


def zonal_stat(
    da: xr.DataArray | xr.Dataset,
    gdf: gpd.GeoDataFrame,
    stat: Literal["mean", "sum"] = "mean",
    weight_by_area: bool = True,
    *,
    var: str | None = None,
) -> pd.DataFrame:
    """Return a 'value' column indexed by GID_0, reducing ALL raster dimensions.

    Means on regular geographic grids use approximate cos(latitude) weights.
    Sums are unweighted cell totals. NaNs/nodata are ignored; empty or entirely
    missing zones return NaN. Boundaries are reprojected from their declared
    CRS. Repeated country rows are combined before clipping.
    """
    if stat not in {"mean", "sum"}:
        raise ValueError("stat must be 'mean' or 'sum'.")
    if "GID_0" not in gdf.columns or gdf.crs is None:
        raise ValueError("Boundaries require GID_0 and a CRS.")
    data = _spatial(_variable(da, var))
    if data.rio.crs is None:
        raise ValueError("Raster must have a CRS.")
    nodata = data.rio.nodata
    data = data.astype(float)
    if nodata is not None:
        data = data.where(data != nodata).rio.write_nodata(np.nan)
    boundaries = gdf.to_crs("EPSG:4326")
    codes = boundaries["GID_0"].drop_duplicates().tolist()
    values = []
    for code in codes:
        geometry = country_geometry(boundaries, code)
        if geometry.is_empty:
            values.append(np.nan)
            continue
        try:
            clipped = clip_to_country(data, geometry)
        except NoDataInBounds:
            values.append(np.nan)
            continue
        if stat == "sum":
            result = clipped.sum(skipna=True, min_count=1)
        elif weight_by_area and clipped.rio.crs.is_geographic:
            weights = np.cos(np.deg2rad(clipped[clipped.rio.y_dim])).clip(min=0)
            result = clipped.weighted(weights).mean(skipna=True)
        else:
            result = clipped.mean(skipna=True)
        values.append(float(result.compute().item()))
    return pd.DataFrame({"value": values}, index=pd.Index(codes, name="GID_0"))
