"""Residential lighting and appliance intensities from Rodrigues et al. (2026).

Source: projected residential end-use power intensities, Asian rows of the
original AvgHousehold_InternalGains_1960_2100.csv in
data/processed/internal_gains_asia.csv (see README.md, section 3.4).
LIGHTS_W.m2 and APPLIANCES_W.m2 supply annual-average power densities in
W/m2 floor.

For each country with rows for a given SSP1-SSP5 scenario, prepend its
Historic observations through 2021, relabeled with that scenario.
Annual interpolation bridges Historic and SSP observations and fills
the five-year SSP intervals without extrapolating beyond observed endpoints.
"""

from __future__ import annotations

from os import PathLike

import pandas as pd

from src.data.supplements import append_supplement


_SCENARIOS = ("SSP1", "SSP2", "SSP3", "SSP4", "SSP5")
_COLUMN_MAP = {
    "ISO3_CODE": "iso3",
    "SCENARIO": "ssp",
    "SOURCE_YEAR": "year",
    "LIGHTS_W.m2": "g_light",
    "APPLIANCES_W.m2": "g_app",
}
_COLUMNS = ["iso3", "ssp", "year", "g_light", "g_app"]
_INTENSITIES = ["g_light", "g_app"]


def _read_intensities(csv_path: str | PathLike[str]) -> pd.DataFrame:
    """Read the required columns without modifying the source."""
    return pd.read_csv(
        csv_path,
        usecols=list(_COLUMN_MAP),
        dtype={
            "ISO3_CODE": str,
            "SCENARIO": str,
            "SOURCE_YEAR": "int64",
            "LIGHTS_W.m2": "float64",
            "APPLIANCES_W.m2": "float64",
        },
    ).rename(columns=_COLUMN_MAP)[_COLUMNS]


def _validate_filter(
    value: str | list[str] | None,
    available: set[str],
    name: str,
) -> list[str] | None:
    """Normalize a filter and report all unknown entries."""
    if value is None:
        return None
    selected = [value] if isinstance(value, str) else list(value)
    unknown = sorted(set(selected) - available)
    if unknown:
        raise ValueError(f"Unknown {name} entries: {', '.join(unknown)}.")
    return selected


def countries_without_ssp(csv_path: str | PathLike[str]) -> list[str]:
    """Return sorted Historic country codes lacking all SSP1-SSP5 rows."""
    raw = _read_intensities(csv_path)
    historic = raw.loc[
        raw["ssp"].eq("Historic") & raw["year"].le(2021), "iso3"
    ]
    projected = raw.loc[raw["ssp"].isin(_SCENARIOS), "iso3"]
    return sorted(set(historic) - set(projected))


def load_light_app_intensity(
    csv_path: str | PathLike[str],
    ssp: str | list[str] | None = None,
    iso3: str | list[str] | None = None,
    annual: bool = True,
    supplement_path: str | PathLike[str] | None = None,
) -> pd.DataFrame:
    """Load tidy residential lighting and appliance power intensities.

    The Rodrigues et al. (2026) dataset supplies projected residential
    end-use power intensities. Returned columns are iso3, ssp, year,
    g_light, and g_app; both intensities are in W/m2 floor.

    For each observed (country, SSP1-SSP5) pair, Historic years <= 2021
    are relabeled with that SSP and prepended to its projected rows.
    Countries lacking rows for a scenario are excluded from that scenario.

    With annual=True, interpolate linearly by year between each pair's
    first and last observations. Complete source series span 1960-2100;
    shorter series retain their observed endpoints without extrapolation.
    With annual=False, return only observed Historic and projected years.

    Filters accept a string or list of strings. Validate independently
    against source country codes and available SSP1-SSP5 labels, raising
    ValueError with unknown entries. Known Historic-only countries and
    valid filters with no matching pairs return an empty tidy DataFrame.
    Results are sorted by iso3, ssp, and year.
    """
    raw = _read_intensities(csv_path)
    if supplement_path is not None:
        raw = append_supplement(
            raw, _read_intensities(supplement_path), ["iso3", "ssp", "year"],
        )
    projected = raw.loc[raw["ssp"].isin(_SCENARIOS)]

    selected_ssps = _validate_filter(ssp, set(projected["ssp"]), "ssp")
    selected_countries = _validate_filter(iso3, set(raw["iso3"]), "iso3")

    if selected_ssps is not None:
        projected = projected.loc[projected["ssp"].isin(selected_ssps)]
    if selected_countries is not None:
        projected = projected.loc[
            projected["iso3"].isin(selected_countries)
        ]

    pairs = projected[["iso3", "ssp"]].drop_duplicates()
    historic = raw.loc[
        raw["ssp"].eq("Historic") & raw["year"].le(2021)
    ].drop(columns="ssp")
    spliced_history = historic.merge(pairs, on="iso3", how="inner")

    observed = pd.concat(
        [spliced_history, projected], ignore_index=True
    )[_COLUMNS].sort_values(["iso3", "ssp", "year"]).reset_index(drop=True)

    if observed.empty or not annual:
        return observed

    parts: list[pd.DataFrame] = []
    for (country, scenario), group in observed.groupby(
        ["iso3", "ssp"], sort=True
    ):
        values = group.set_index("year")[_INTENSITIES].sort_index()
        years = pd.RangeIndex(
            start=int(values.index.min()),
            stop=int(values.index.max()) + 1,
            name="year",
        )
        interpolated = values.reindex(years).interpolate(
            method="index", limit_area="inside"
        )
        part = interpolated.reset_index()
        part["iso3"] = country
        part["ssp"] = scenario
        parts.append(part[_COLUMNS])

    return pd.concat(parts, ignore_index=True)
