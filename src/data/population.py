"""Population counts on the global 0.5-degree ISIMIP grid."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Union

import numpy as np
import rasterio
import xarray as xr
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject


PathInput = Union[str, Path]

_TRANSFORM = from_origin(-180.0, 90.0, 0.5, 0.5)
_LAT = 89.75 - 0.5 * np.arange(360)
_LON = -179.75 + 0.5 * np.arange(720)


def _aggregate_population(path: Path, expected_epsg: int) -> np.ndarray:
    """Warp directly from a disk-backed band without loading the source."""
    destination = np.full((360, 720), np.nan, dtype=np.float64)
    with rasterio.open(path) as source:
        if source.count != 1:
            raise ValueError(f"Expected one population band: {path}")
        expected_crs = rasterio.crs.CRS.from_epsg(expected_epsg)
        if source.crs != expected_crs:
            raise ValueError(f"Expected EPSG:{expected_epsg}: {path}")

        nodata = source.nodata
        if nodata is None and np.issubdtype(
            np.dtype(source.dtypes[0]), np.floating,
        ):
            nodata = np.nan

        reproject(
            source=rasterio.band(source, 1),
            destination=destination,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=nodata,
            dst_transform=_TRANSFORM,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.sum,
            init_dest_nodata=True,
            warp_mem_limit=256,
        )

    # Nodata never participates in the sum. Fill uncovered target cells only.
    destination[np.isnan(destination)] = 0.0
    return destination.astype(np.float32)


def build_population_0p5(
    tif_2020: PathInput,
    ssp_dir: PathInput,
    out_nc: PathInput,
    decades: Iterable[int] = range(2030, 2101, 10),
) -> Path:
    """Aggregate 2020 and SSP decade counts to the fixed global ISIMIP grid."""
    future = list(decades)
    if any(
        not isinstance(year, (int, np.integer))
        or year <= 2020
        or year % 10 != 0
        for year in future
    ):
        raise ValueError("decades must contain integer decade years after 2020.")
    if len(set(future)) != len(future):
        raise ValueError("decades must not contain duplicate years.")

    years = [2020, *sorted(int(year) for year in future)]
    layers = [_aggregate_population(Path(tif_2020), 4326)]
    layers.extend(
        _aggregate_population(Path(ssp_dir) / f"{year}.tif", 6933)
        for year in years[1:]
    )
    ds = xr.Dataset(
        {
            "pop": (
                ("year", "lat", "lon"),
                np.stack(layers),
                {"units": "persons per cell"},
            ),
        },
        coords={
            "year": np.asarray(years, dtype=np.int32),
            "lat": _LAT,
            "lon": _LON,
        },
        attrs={"crs": "EPSG:4326"},
    )
    ds.lat.attrs["units"] = "degrees_north"
    ds.lon.attrs["units"] = "degrees_east"
    output = Path(out_nc)
    output.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(
        output,
        engine="netcdf4",
        encoding={"pop": {
            "dtype": "float32",
            "zlib": True,
            "complevel": 4,
        }},
    )
    return output


def load_population(
    nc_path: PathInput,
    chunks: Any = None,
) -> xr.Dataset:
    """Open population lazily; the caller must close the returned Dataset."""
    return xr.open_dataset(nc_path, chunks=chunks)


def population_weights(
    pop: xr.DataArray,
    mask: xr.DataArray,
) -> xr.DataArray:
    """Normalize counts within country IDs 1..len(iso3_order).

    Missing population counts contribute zero. A country with no positive
    population receives uniform weights over its rasterized cells.
    """
    if pop.dims != ("lat", "lon") or mask.dims != ("lat", "lon"):
        raise ValueError("pop and mask must have dimensions (lat, lon).")
    pop, mask = xr.align(pop, mask, join="exact")
    order = list(mask.attrs["iso3_order"])
    valid = pop.isnull() | (np.isfinite(pop) & (pop >= 0.0))
    if not bool(valid.all().compute().item()):
        raise ValueError("Population must be nonnegative and finite or NaN.")

    counts = pop.fillna(0.0).astype(np.float64)
    weights = xr.full_like(counts, np.nan)
    for country_id in range(1, len(order) + 1):
        cells = mask == country_id
        total = counts.where(cells, 0.0).sum(dim=("lat", "lon"))
        number = cells.sum(dim=("lat", "lon"))
        normalized = counts / total.where(total > 0.0, 1.0)
        uniform = 1.0 / number.where(number > 0, 1)
        weights = xr.where(
            cells,
            xr.where(total > 0.0, normalized, uniform),
            weights,
        )

    weights = weights.transpose("lat", "lon").rename("population_weight")
    weights.attrs = {"iso3_order": order, "units": "1"}
    return weights


def interp_population_years(ds: xr.Dataset, year: float) -> xr.DataArray:
    """Linearly interpolate population, clamping to available endpoints."""
    if not np.isfinite(year):
        raise ValueError("year must be finite.")
    pop = ds["pop"].sortby("year")
    years = np.asarray(pop.year.values, dtype=float)
    if (
        years.size == 0
        or not np.isfinite(years).all()
        or np.any(np.diff(years) <= 0.0)
    ):
        raise ValueError("Population years must be finite and unique.")
    if year <= years[0]:
        return pop.isel(year=0)
    if year >= years[-1]:
        return pop.isel(year=-1)
    result = pop.interp(year=float(year))
    result.attrs = dict(pop.attrs)
    return result
