"""Aggregate dry-air density to land-cell means on the ISIMIP grid."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import xarray as xr


PathInput = Union[str, Path]


def build_rho_0p5(
    src_nc: PathInput,
    out_nc: PathInput,
    factor: int = 120,
) -> Path:
    """Coarsen density lazily, preserving geographic cell-center coordinates.

    The production 43200 x 86400 grid with factor=120 becomes 360 x 720.
    Smaller regional grids and factors retain their actual geographic extent,
    allowing the same aggregation logic to be tested without global fixtures.
    """
    if (
        not isinstance(factor, (int, np.integer))
        or isinstance(factor, bool)
        or factor <= 0
    ):
        raise ValueError("factor must be a positive integer.")

    output = Path(out_nc)
    with xr.open_dataset(
        src_nc,
        chunks={"lat": factor * 8, "lon": factor * 8},
    ) as source:
        rho = source["rho_dry_air"]
        if set(rho.dims) != {"lat", "lon"}:
            raise ValueError("rho_dry_air must have lat and lon dimensions.")
        if any(rho.sizes[axis] % factor for axis in ("lat", "lon")):
            raise ValueError("Both spatial dimensions must be divisible by factor.")

        for axis in ("lat", "lon"):
            values = np.asarray(rho[axis].values, dtype=float)
            if (
                values.size == 0
                or not np.isfinite(values).all()
                or np.unique(values).size != values.size
            ):
                raise ValueError(f"{axis} must contain finite, unique coordinates.")

        # Normalize longitude before grouping, so no block crosses the dateline.
        rho = rho.assign_coords(lon=((rho.lon + 180.0) % 360.0) - 180.0)
        rho = rho.sortby("lat", ascending=False).sortby("lon")
        result = rho.coarsen(
            lat=factor, lon=factor, boundary="exact",
        ).mean(skipna=True, keep_attrs=True)

        # Remove floating-point averaging residue from global cell centers.
        result = result.assign_coords(
            lat=np.round(result.lat.values, 10),
            lon=np.round(result.lon.values, 10),
        ).transpose("lat", "lon")
        result.name = "rho_dry_air"
        note = "aggregated to 0.5 deg cell mean over land cells"
        previous = str(result.attrs.get("note", "")).strip()
        result.attrs["note"] = f"{previous}; {note}" if previous else note
        result.lat.attrs = dict(source.lat.attrs)
        result.lon.attrs = dict(source.lon.attrs)

        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_dataset().to_netcdf(
            output,
            engine="netcdf4",
            encoding={"rho_dry_air": {"zlib": True, "complevel": 4}},
        )
    return output


def load_rho(
    nc_path: PathInput,
    *,
    fill_value: Optional[float] = None,
) -> xr.DataArray:
    """Open density lazily; call close() on the returned DataArray when done."""
    source = xr.open_dataset(nc_path)
    try:
        rho = source["rho_dry_air"]
        if fill_value is not None:
            rho = rho.fillna(fill_value)
        rho.set_close(source.close)
        return rho
    except Exception:
        source.close()
        raise
