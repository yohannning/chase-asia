"""Load residential vintage shares and initialize the 2020 stock."""

from __future__ import annotations

from math import isfinite
from os import PathLike
from typing import TextIO

import pandas as pd

from src.data.supplements import append_supplement


CsvSource = "str | PathLike[str] | TextIO"
Iso3Filter = "str | list[str] | None"

_VINTAGES = [
    "before1970", "1970s", "1980s", "1990s", "2000s", "2010s",
]


def _filter_iso3(frame: pd.DataFrame, iso3: Iso3Filter) -> pd.DataFrame:
    """Validate requested country codes before filtering."""
    if iso3 is None:
        return frame.copy()
    selected = [iso3] if isinstance(iso3, str) else list(iso3)
    unknown = sorted(set(selected) - set(frame["iso3"]))
    if unknown:
        raise ValueError(f"Unknown iso3 codes: {', '.join(unknown)}.")
    return frame.loc[frame["iso3"].isin(selected)].copy()


def load_vintage_shares(
    csv_path: CsvSource,
    iso3: Iso3Filter = None,
    supplement_path: str | PathLike[str] | None = None,
) -> pd.DataFrame:
    """Return iso3, vintage, share; normalize source percentages by country."""
    raw = pd.read_csv(
        csv_path,
        usecols=["country", *_VINTAGES],
        dtype={"country": str},
    ).rename(columns={"country": "iso3"})
    if supplement_path is not None:
        supplement = pd.read_csv(
            supplement_path, usecols=["country", *_VINTAGES],
            dtype={"country": str},
        ).rename(columns={"country": "iso3"})
        raw = append_supplement(raw, supplement, ["iso3"])
    raw = _filter_iso3(raw, iso3)
    if raw["iso3"].isna().any() or raw["iso3"].duplicated().any():
        raise ValueError("Vintage shares require one row per country.")

    records: list[dict] = []
    for row in raw[["iso3", *_VINTAGES]].itertuples(index=False, name=None):
        country, *values = row
        percentages = [float(value) for value in values]
        if any(not isfinite(value) or value < 0.0 for value in percentages):
            raise ValueError(f"Invalid vintage shares for {country}.")
        total = sum(percentages)
        if not total > 0.0:
            raise ValueError(f"Vintage shares must have positive total for {country}.")
        fractions = [value / total for value in percentages]
        # Absorb floating-point normalization residue into the largest share.
        largest = max(range(len(fractions)), key=fractions.__getitem__)
        fractions[largest] += 1.0 - sum(fractions)
        records.extend(
            {"iso3": country, "vintage": vintage, "share": share}
            for vintage, share in zip(_VINTAGES, fractions)
        )

    return pd.DataFrame({
        "iso3": pd.Series([r["iso3"] for r in records], dtype="object"),
        "vintage": pd.Series([r["vintage"] for r in records], dtype="object"),
        "share": pd.Series([r["share"] for r in records], dtype="float64"),
    })


def load_gamma(
    csv_path: CsvSource,
    iso3: Iso3Filter = None,
    building_type: str = "res",
    supplement_path: str | PathLike[str] | None = None,
) -> pd.Series:
    """Return the floor-area calibration term gamma_r indexed by iso3.

    gamma_r is the country intercept of the floor-per-capita regression
    (Supplementary Note S2). Not distributed.
    """
    raise NotImplementedError(
        "Floor-area projections are supplied precomputed in "
        "data/processed/floor_area_pop.csv; see Supplementary Note S2."
    )


def initial_stock(
    shares: pd.DataFrame,
    f_tot_2020: float,
) -> dict[str, float]:
    """Multiply one country's normalized vintage shares by initial floor area."""
    if shares.empty:
        raise ValueError("shares must not be empty.")
    if not isfinite(f_tot_2020) or not f_tot_2020 > 0.0:
        raise ValueError("f_tot_2020 must be positive and finite.")
    if shares["iso3"].nunique(dropna=False) != 1:
        raise ValueError("shares must contain exactly one country.")
    if shares["vintage"].duplicated().any():
        raise ValueError("shares must contain unique vintages.")
    values = pd.to_numeric(shares["share"], errors="raise")
    if not values.map(isfinite).all() or (values < 0.0).any():
        raise ValueError("shares must be finite and nonnegative.")
    return {
        str(vintage): float(share * f_tot_2020)
        for vintage, share in zip(shares["vintage"], values)
    }
