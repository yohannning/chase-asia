"""Load and select country boundaries."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.geometry.base import BaseGeometry


def load_country_boundaries(
    gpkg_path: str | Path,
    layer: str = "ADM_0",
    iso3: str | list[str] | None = None,
) -> gpd.GeoDataFrame:
    """Read boundaries and optionally filter by GID_0, preserving source order."""
    gdf = gpd.read_file(gpkg_path, layer=layer)
    if "GID_0" not in gdf.columns:
        raise ValueError("Boundaries must contain a GID_0 column.")
    if iso3 is None:
        return gdf
    codes = [iso3] if isinstance(iso3, str) else iso3
    missing = sorted(set(codes) - set(gdf["GID_0"]))
    if missing:
        raise ValueError(f"Unknown ISO3 codes: {', '.join(missing)}")
    return gdf.loc[gdf["GID_0"].isin(codes)].copy()


def country_geometry(gdf: gpd.GeoDataFrame, iso3: str) -> BaseGeometry:
    """Return a country's combined geometry in the GeoDataFrame's CRS."""
    if "GID_0" not in gdf.columns:
        raise ValueError("Boundaries must contain a GID_0 column.")
    selected = gdf.loc[gdf["GID_0"] == iso3, "geometry"]
    if selected.empty:
        raise ValueError(f"Unknown ISO3 codes: {iso3}")
    return selected.unary_union
