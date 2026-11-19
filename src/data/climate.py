"""Lazy ISIMIP3b climate loading and reusable country aggregation."""

from __future__ import annotations

from pathlib import Path
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from rasterio.features import rasterize
from rasterio.transform import Affine

from src.util.boundaries import load_country_boundaries


def find_climate_files(
    root: str | Path,
    gcm: str,
    scenario: str,
    var: str,
    years: tuple[int, int] | None = None,
) -> list[Path]:
    """Find matching files, sorted by start year, with inclusive overlap."""
    if years is not None and years[0] > years[1]:
        raise ValueError("years must be ordered (start, end).")
    directory = Path(root) / gcm / scenario / var
    # Ensemble member varies by GCM (e.g. ukesm1-0-ll uses r1i1p1f2).
    pattern = re.compile(
        re.escape(gcm) + r"_r\d+i\d+p\d+f\d+_w5e5_"
        + re.escape(f"{scenario}_{var}_global_daily_") + r"(\d{4})_(\d{4})\.nc"
    )
    matches: list[tuple[int, int, Path]] = []
    for path in directory.glob(f"{gcm}_*.nc"):
        match = pattern.fullmatch(path.name)
        if match is None or not path.is_file():
            continue
        start, end = map(int, match.groups())
        if start > end:
            continue
        if years is None or (start <= years[1] and end >= years[0]):
            matches.append((start, end, path))
    if not matches:
        raise FileNotFoundError(
            f"No climate files for {gcm}/{scenario}/{var}, years={years}, "
            f"under {root}."
        )
    return [path for _, _, path in sorted(matches)]


def load_climate(
    root: str | Path,
    gcm: str,
    scenario: str,
    var: str,
    years: tuple[int, int] | None = None,
    iso3: str | list[str] | None = None,
    boundaries: str | Path | gpd.GeoDataFrame | None = None,
    chunks: dict[str, int] | int | str | None = None,
) -> xr.Dataset:
    """Open daily climate lazily; the caller must close the returned Dataset.

    Country selection crops to the requested countries' combined geographic
    bounding box, padded by 0.5 degrees. It does not mask polygons. Build a
    country_mask on the cropped grid and reuse it for matching grids.
    boundaries accepts a path or an already-loaded GeoDataFrame with GID_0
    and a CRS. When also building a country_mask, load the gpkg once with
    load_country_boundaries and pass that GeoDataFrame to both functions.
    Temperature is returned in degC; huss and rsds retain their source units.
    Year strings preserve CF calendar semantics, including nonstandard years.
    """
    bounds = None
    if iso3 is not None:
        if boundaries is None:
            raise ValueError("boundaries is required when iso3 is given.")
        if isinstance(boundaries, gpd.GeoDataFrame):
            if "GID_0" not in boundaries.columns:
                raise ValueError("Boundaries must contain a GID_0 column.")
            codes = [iso3] if isinstance(iso3, str) else iso3
            missing = sorted(set(codes) - set(boundaries["GID_0"]))
            if missing:
                raise ValueError(f"Unknown ISO3 codes: {', '.join(missing)}")
            gdf = boundaries.loc[boundaries["GID_0"].isin(codes)]
        else:
            gdf = load_country_boundaries(boundaries, iso3=iso3)
        if gdf.empty or gdf.crs is None:
            raise ValueError("Selected boundaries must be nonempty with a CRS.")
        bounds = gdf.to_crs("EPSG:4326").total_bounds
        if not np.isfinite(bounds).all():
            raise ValueError("Selected boundaries have no finite bounds.")

    files = find_climate_files(root, gcm, scenario, var, years)
    source = xr.open_mfdataset(
        files,
        chunks={"time": 365} if chunks is None else chunks,
        combine="by_coords",
    )
    try:
        ds = source
        if bounds is not None:
            west, south, east, north = bounds
            lat_bounds = (south - 0.5, north + 0.5)
            lon_bounds = (west - 0.5, east + 0.5)
            if ds.get_index("lat").is_monotonic_decreasing:
                lat_bounds = lat_bounds[::-1]
            if ds.get_index("lon").is_monotonic_decreasing:
                lon_bounds = lon_bounds[::-1]
            ds = ds.sel(lat=slice(*lat_bounds), lon=slice(*lon_bounds))
        if years is not None:
            ds = ds.sel(time=slice(str(years[0]), str(years[1])))
        if var == "tas":
            attrs = dict(ds[var].attrs)
            ds = ds.assign({var: ds[var] - 273.15})
            ds[var].attrs = {**attrs, "units": "degC"}
        ds.attrs = {**ds.attrs, "gcm": gcm, "scenario": scenario, "var": var}
        if ds is not source:
            ds.set_close(source.close)
        return ds
    except Exception:
        source.close()
        raise


def _grid_axis(
    coord: xr.DataArray | np.ndarray | list[float],
    name: str,
) -> tuple[np.ndarray, float]:
    """Read only coordinates; singleton axes use the native 0.5-degree step."""
    values = np.asarray(coord, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a nonempty finite 1-D coordinate.")
    step = (-0.5 if name == "lat" else 0.5)
    if values.size > 1:
        differences = np.diff(values)
        step = float(differences[0])
        if step == 0 or not np.allclose(differences, step):
            raise ValueError(f"{name} must be regularly spaced and monotonic.")
    return values, step


def country_mask(
    gdf: gpd.GeoDataFrame,
    lat: xr.DataArray | np.ndarray | list[float],
    lon: xr.DataArray | np.ndarray | list[float],
) -> xr.DataArray:
    """Rasterize once using cell centers on a regular geographic grid.

    Values are row positions plus one, independent of gdf.index; zero means
    no country. attrs["iso3_order"][i] maps value i+1 to gdf.GID_0.iloc[i].
    Pass that order to country_daily_mean. Later rows win polygon overlaps.
    Boundaries require a CRS and are reprojected to EPSG:4326. Singleton
    axes assume native 0.5-degree cells. Reuse only on identical coordinates.
    """
    if "GID_0" not in gdf.columns or gdf.crs is None:
        raise ValueError("Boundaries require GID_0 and a CRS.")
    latitude, dy = _grid_axis(lat, "lat")
    longitude, dx = _grid_axis(lon, "lon")
    transform = Affine(
        dx, 0, longitude[0] - dx / 2,
        0, dy, latitude[0] - dy / 2,
    )
    boundaries = gdf.to_crs("EPSG:4326")
    shapes = [
        (geometry, i + 1)
        for i, geometry in enumerate(boundaries.geometry)
        if geometry is not None and not geometry.is_empty
    ]
    values = np.zeros((latitude.size, longitude.size), dtype=np.int32)
    if shapes:
        rasterize(
            shapes, out=values, transform=transform,
            fill=0, all_touched=False,
        )
    return xr.DataArray(
        values, dims=("lat", "lon"),
        coords={"lat": latitude, "lon": longitude},
        name="country_id",
        attrs={"iso3_order": boundaries["GID_0"].tolist()},
    )


def country_daily_mean(
    ds_or_da: xr.Dataset | xr.DataArray,
    mask: xr.DataArray,
    iso3_order: list[str],
    var: str | None = None,
    weight_by_area: bool = True,
) -> pd.DataFrame:
    """Return iso3, time, value, ordered by country then input time.

    iso3_order[i] labels mask value i+1. Missing cells and NaNs are ignored;
    countries with no valid cells remain present with NaN values. Spatial
    coordinates must match exactly. All days stay vectorized, and the
    reduced country series are computed together at this aggregation boundary.
    """
    data = ds_or_da
    if isinstance(data, xr.Dataset):
        if var is None:
            if len(data.data_vars) != 1:
                raise ValueError("Specify var for a Dataset with multiple variables.")
            var = next(iter(data.data_vars))
        if var not in data.data_vars:
            raise ValueError(f"Unknown climate variable: {var!r}")
        data = data[var]
    elif var is not None and var != data.name:
        raise ValueError(f"DataArray is not named {var!r}.")
    if set(data.dims) != {"time", "lat", "lon"}:
        raise ValueError("Climate data must have time, lat, lon dimensions.")
    if mask.dims != ("lat", "lon"):
        raise ValueError("mask must have dimensions (lat, lon).")
    data, mask = xr.align(data, mask, join="exact")
    if not iso3_order:
        return pd.DataFrame(columns=["iso3", "time", "value"])
    weights = (
        np.cos(np.deg2rad(data["lat"])).clip(min=0)
        if weight_by_area else xr.ones_like(data["lat"], dtype=float)
    )
    means = [
        data.where(mask == i + 1).weighted(weights).mean(
            dim=("lat", "lon"), skipna=True,
        )
        for i in range(len(iso3_order))
    ]
    result = xr.concat(means, dim=pd.Index(iso3_order, name="iso3")).compute()
    return result.to_dataframe(name="value").reset_index()[["iso3", "time", "value"]]
