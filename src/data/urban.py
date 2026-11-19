"""SSP population and floor-area table, and stubs of the urban-land inputs.

The model reads precomputed floor area and population from
data/processed/floor_area_pop.csv. The urban-density inputs (World Bank
urban population, Gao & O'Neill (2021) urban land) that produced it are not
distributed; their loaders are kept as documented stubs. See Supplementary
Note S2 for the estimation procedure.
"""

from __future__ import annotations

from os import PathLike

import pandas as pd


_STUB = (
    "Floor-area projections are supplied precomputed in "
    "data/processed/floor_area_pop.csv; see Supplementary Note S2."
)


def _filter_iso3(
    frame: pd.DataFrame, iso3: str | list[str] | None
) -> pd.DataFrame:
    """Normalize a country filter and report all unknown codes."""
    if iso3 is None:
        return frame
    selected = [iso3] if isinstance(iso3, str) else list(iso3)
    unknown = sorted(set(selected) - set(frame["iso3"]))
    if unknown:
        raise ValueError(f"Unknown iso3 entries: {', '.join(unknown)}.")
    return frame.loc[frame["iso3"].isin(selected)]


def load_wb_series(
    csv_path: str | PathLike[str],
    series_code: str,
    iso3: str | list[str] | None = None,
) -> pd.DataFrame:
    """Load a World Bank WDI series as iso3, year, value.

    Used for urban population (SP.URB.TOTL, persons) and urban land
    (AG.LND.TOTL.UR.K2, km2) in the floor-area estimation.
    """
    raise NotImplementedError(_STUB)


def load_ssp_urbanization(
    csv_path: str | PathLike[str],
    iso3: str | list[str] | None = None,
) -> pd.DataFrame:
    """Load iso3, ssp, year, pop (persons), urb_rate (fraction 0-1)."""
    raise NotImplementedError(_STUB)


def load_ssp_drivers(
    csv_path: str | PathLike[str],
    symbols: tuple[str, ...] | list[str] | None = None,
    iso3: str | list[str] | None = None,
    ssp: str | list[str] | None = None,
    supplement_path: str | PathLike[str] | None = None,
) -> pd.DataFrame:
    """Return iso3, ssp, year, pop (persons), floor_m2 (m2) from the table.

    csv_path is the wide table data/processed/floor_area_pop.csv
    (precomputed residential floor area and SSP population, 2020-2100
    annual). ``symbols`` and ``supplement_path`` are accepted for
    compatibility and ignored. Filters accept a string or a list and raise
    ValueError listing unknown entries.
    """
    columns = ["iso3", "ssp", "year", "pop", "floor_m2"]
    raw = pd.read_csv(
        csv_path, usecols=columns, dtype={"iso3": str, "ssp": str},
        float_precision="round_trip",
    ).dropna(subset=["iso3", "ssp", "year"])
    if ssp is not None:
        selected = [ssp] if isinstance(ssp, str) else list(ssp)
        unknown = sorted(set(selected) - set(raw["ssp"]))
        if unknown:
            raise ValueError(f"Unknown ssp entries: {', '.join(unknown)}.")
    raw = _filter_iso3(raw, iso3)
    if ssp is not None:
        raw = raw.loc[raw["ssp"].isin(selected)]
    if raw.duplicated(["iso3", "ssp", "year"]).any():
        raise ValueError("Floor-area table has duplicate iso3/ssp/year rows.")
    result = raw.dropna(subset=["pop", "floor_m2"]).astype(
        {"year": "int64", "pop": "float64", "floor_m2": "float64"}
    )[columns]
    return result.sort_values(["iso3", "ssp", "year"]).reset_index(drop=True)


def extend_urban_population(
    wb: pd.DataFrame,
    ssp: pd.DataFrame,
    anchor_year: int | None = None,
) -> pd.DataFrame:
    """Return iso3, ssp, year, urban_pop (persons).

    WB history is kept through the anchor year A (last common year by
    default); later values are WB(A) * (pop * urb_rate)(t) / (pop * urb_rate)(A)
    with SSP population and urbanization rate.
    """
    raise NotImplementedError(_STUB)


def countries_without_ssp_urban_land(
    csv_path: str | PathLike[str],
) -> list[str]:
    """Return historical country codes lacking SSP1-SSP5 urban-land rows."""
    raise NotImplementedError(_STUB)


def load_urban_land(
    csv_path: str | PathLike[str],
    ssp: str | list[str] | None = None,
    iso3: str | list[str] | None = None,
    annual: bool = True,
    supplement_path: str | PathLike[str] | None = None,
) -> pd.DataFrame:
    """Load Gao & O'Neill (2021) SSP urban land as iso3, ssp, year, urban_land_km2.

    The year-2000 historical value is prepended to each SSP path; with
    annual=True values are linearly interpolated between observed years.
    """
    raise NotImplementedError(_STUB)
