"""Vintage-resolved residential AC refrigerant bank and emissions model."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

GROUP = ["ssp", "building_scenario", "iso3"]
RATES = ["initial_leak_rate", "annual_operational_leak_rate", "eol_remaining_fraction"]


def compute_households(population, household_size):
    if (pd.Series(household_size) <= 0).any():
        raise ValueError("household_size must be positive")
    return pd.Series(population, dtype=float) / pd.Series(household_size, dtype=float)


def compute_ac_stock(households, penetration, units_per_owning_household):
    if ((pd.Series(penetration) < 0) | (pd.Series(penetration) > 1)).any():
        raise ValueError("ac_penetration must be in [0, 1]")
    if (pd.Series(units_per_owning_household) < 0).any():
        raise ValueError("units_per_owning_household must be non-negative")
    return (pd.Series(households, dtype=float) * pd.Series(penetration, dtype=float)
            * pd.Series(units_per_owning_household, dtype=float))


def weibull_scale_for_mean(mean_lifetime: float, shape: float) -> float:
    if mean_lifetime <= 0 or shape <= 0:
        raise ValueError("Weibull mean and shape must be positive")
    return mean_lifetime / math.gamma(1.0 + 1.0 / shape)


def survival(age: float, mean_lifetime: float, shape: float) -> float:
    if age < 0:
        return 1.0
    scale = weibull_scale_for_mean(mean_lifetime, shape)
    return math.exp(-((age / scale) ** shape))


def infer_new_sales(target_stock: float, past_sales: dict[int, float], year: int,
                    mean_lifetime: float, shape: float) -> float:
    surviving = sum(units * survival(year-vintage, mean_lifetime, shape)
                    for vintage, units in past_sales.items())
    return max(0.0, target_stock-surviving)


def _validate(inputs: pd.DataFrame, technology: pd.DataFrame,
              shares: pd.DataFrame, recovery: pd.DataFrame) -> None:
    required_input = {*GROUP, "year", "population", "household_size",
                      "ac_penetration", "units_per_owning_household"}
    required_tech = {"refrigerant", "charge_kg_per_unit", "mean_lifetime_years",
                     "weibull_shape", *RATES, "gwp100"}
    required_share = {"iso3", "year", "refrigerant", "new_sales_share"}
    required_recovery = {"iso3", "year", "recovery_rate"}
    for name, frame, required in [("inputs", inputs, required_input),
                                  ("technology", technology, required_tech),
                                  ("shares", shares, required_share),
                                  ("recovery", recovery, required_recovery)]:
        missing = required-set(frame.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {sorted(missing)}")
    if inputs.duplicated(GROUP+["year"]).any():
        raise ValueError("duplicate country-year-scenario AC input")
    for _, years in inputs.groupby(GROUP).year:
        ordered = sorted(years.astype(int).tolist())
        if any(b-a != 1 for a, b in zip(ordered, ordered[1:])):
            raise ValueError("refrigerant turnover requires consecutive annual input years")
    for column in ["population", "household_size", "units_per_owning_household"]:
        if (inputs[column] < 0).any():
            raise ValueError(f"{column} must be non-negative")
    if technology.refrigerant.duplicated().any():
        raise ValueError("duplicate refrigerant technology row")
    for column in RATES:
        if ((technology[column] < 0) | (technology[column] > 1)).any():
            raise ValueError(f"{column} must be in [0, 1]")
    for column in ["charge_kg_per_unit", "mean_lifetime_years", "weibull_shape", "gwp100"]:
        if (technology[column] < 0).any():
            raise ValueError(f"{column} must be non-negative")
    if ((shares.new_sales_share < 0) | (shares.new_sales_share > 1)).any():
        raise ValueError("new_sales_share must be in [0, 1]")
    totals = shares.groupby(["iso3", "year"]).new_sales_share.sum()
    if not ((totals-1).abs() < 1e-6).all():
        raise ValueError("refrigerant shares must sum to one by country-year")
    if ((recovery.recovery_rate < 0) | (recovery.recovery_rate > 1)).any():
        raise ValueError("recovery_rate must be in [0, 1]")


def run_model(inputs: pd.DataFrame, technology: pd.DataFrame,
              shares: pd.DataFrame, recovery: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return refrigerant-resolved and country-year aggregate results.

    Accounting convention A is used: servicing maintains nominal charge and
    EOL remaining charge is exogenous. The first input year is an initial-stock
    seed vintage unless earlier target-stock years are supplied.
    """
    inputs, technology, shares, recovery = [x.copy() for x in (inputs, technology, shares, recovery)]
    _validate(inputs, technology, shares, recovery)
    inputs["households"] = compute_households(inputs.population, inputs.household_size).values
    inputs["target_ac_stock_units"] = compute_ac_stock(
        inputs.households, inputs.ac_penetration, inputs.units_per_owning_household).values
    tech = technology.set_index("refrigerant").to_dict("index")
    share_lookup = shares.set_index(["iso3", "year", "refrigerant"]).new_sales_share.to_dict()
    recovery_lookup = recovery.set_index(["iso3", "year"]).recovery_rate.to_dict()
    detail_rows = []
    for keys, path in inputs.sort_values("year").groupby(GROUP, sort=False):
        iso3 = keys[2]
        sales: dict[str, dict[int, float]] = {k: {} for k in tech}
        for row in path.itertuples(index=False):
            # A common equipment survival curve is necessary to infer total
            # sales. Refrigerant-specific curves remain supported downstream.
            means = {round(v["mean_lifetime_years"], 10) for v in tech.values()}
            shapes = {round(v["weibull_shape"], 10) for v in tech.values()}
            if len(means) != 1 or len(shapes) != 1:
                raise ValueError("baseline sales inversion requires a common lifetime and Weibull shape")
            mean, shape = next(iter(means)), next(iter(shapes))
            total_past = {v: sum(s[v] for s in sales.values() if v in s)
                          for v in {x for s in sales.values() for x in s}}
            new_total = infer_new_sales(row.target_ac_stock_units, total_past, row.year, mean, shape)
            shares_now = {k: share_lookup.get((iso3, row.year, k)) for k in tech}
            if any(value is None for value in shares_now.values()):
                raise ValueError(f"missing refrigerant shares for {iso3} {row.year}")
            for refrigerant, spec in tech.items():
                new_units = new_total*shares_now[refrigerant]
                sales[refrigerant][row.year] = new_units
                active = sum(units*survival(row.year-v, spec["mean_lifetime_years"], spec["weibull_shape"])
                             for v, units in sales[refrigerant].items())
                retired = sum(units*(survival(row.year-v-1, spec["mean_lifetime_years"], spec["weibull_shape"])
                                      - survival(row.year-v, spec["mean_lifetime_years"], spec["weibull_shape"]))
                                      for v, units in sales[refrigerant].items() if v < row.year)
                charge = spec["charge_kg_per_unit"]
                bank = active*charge
                init = new_units*charge*spec["initial_leak_rate"]
                op = bank*spec["annual_operational_leak_rate"]
                rr = recovery_lookup.get((iso3, row.year))
                if rr is None:
                    raise ValueError(f"missing recovery rate for {iso3} {row.year}")
                eol = retired*charge*spec["eol_remaining_fraction"]*(1-rr)
                leak = init+op+eol
                tco2 = leak*spec["gwp100"]/1000.0
                detail_rows.append(dict(zip(GROUP, keys), year=row.year, refrigerant=refrigerant,
                    target_ac_stock_units=row.target_ac_stock_units, ac_stock_units=active,
                    new_ac_units=new_units, retired_ac_units=retired, refrigerant_bank_kg=bank,
                    installation_leakage_kg=init, operational_leakage_kg=op,
                    eol_leakage_kg=eol, total_leakage_kg=leak,
                    refrigerant_emissions_tco2eq=tco2,
                    refrigerant_emissions_mtco2eq=tco2/1e6))
    detail = pd.DataFrame(detail_rows)
    aggregate = detail.groupby(GROUP+["year"], as_index=False).agg(
        target_ac_stock_units=("target_ac_stock_units", "first"),
        total_ac_stock_units=("ac_stock_units", "sum"),
        total_refrigerant_bank_kg=("refrigerant_bank_kg", "sum"),
        installation_leakage_kg=("installation_leakage_kg", "sum"),
        operational_leakage_kg=("operational_leakage_kg", "sum"),
        eol_leakage_kg=("eol_leakage_kg", "sum"),
        total_refrigerant_emissions_mtco2eq=("refrigerant_emissions_mtco2eq", "sum"))
    total = aggregate.installation_leakage_kg+aggregate.operational_leakage_kg+aggregate.eol_leakage_kg
    aggregate["installation_share"] = aggregate.installation_leakage_kg/total.where(total > 0, 1)
    aggregate["annual_operational_share"] = aggregate.operational_leakage_kg/total.where(total > 0, 1)
    aggregate["eol_share"] = aggregate.eol_leakage_kg/total.where(total > 0, 1)
    aggregate["stock_gap_units"] = aggregate.total_ac_stock_units-aggregate.target_ac_stock_units
    aggregate["stock_gap_fraction"] = aggregate.stock_gap_units/aggregate.target_ac_stock_units.where(
        aggregate.target_ac_stock_units > 0, 1)
    return detail, aggregate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ac-input", type=Path, required=True)
    p.add_argument("--technology", type=Path, required=True)
    p.add_argument("--shares", type=Path, required=True)
    p.add_argument("--recovery", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("output/refrigerant_emissions"))
    a = p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)
    detail, aggregate = run_model(pd.read_csv(a.ac_input), pd.read_csv(a.technology),
                                  pd.read_csv(a.shares), pd.read_csv(a.recovery))
    detail.to_csv(a.output_dir/"refrigerant_emissions_detail.csv", index=False)
    aggregate.to_csv(a.output_dir/"refrigerant_emissions_country_year.csv", index=False)


if __name__ == "__main__":
    main()
