"""Couple stock dynamics to dry and humidity-adjusted cooling demand."""

from __future__ import annotations

from collections.abc import Mapping
from os import PathLike

import numpy as np
import pandas as pd

from src.core.cooling import g_int, g_lat as latent_gain, g_occ, indoor_humidity, occupant_heat
from src.core.envelope import (
    ach_inf,
    alpha_roof_sol,
    alpha_sol,
    h_inf,
    h_total,
    h_tr,
    lam as lam_coeff,
    q_lw_roof,
)
from src.data.building_stock import initial_stock
from src.data.config import lifetime_for, renovation_params
from src.data.envelope import (
    country_component_ratios,
    envelope_by_vintage,
    housing_type_shares,
    latest_code_performance,
    performance_for_state,
)
from src.run.stock_dynamic import Stock, floor_area_targets, simulate_stock


SSP_CLIMATE = {
    "SSP1": "ssp126",
    "SSP2": "ssp245",
    "SSP3": "ssp370",
    "SSP5": "ssp585",
}

CsvPath = "str | PathLike[str]"

_OUTPUT_COLUMNS = [
    "iso3",
    "ssp",
    "year",
    "floor_m2",
    "q_cool_dry_kwh_m2",
    "q_cool_hum_kwh_m2",
    "demand_dry_twh",
    "demand_hum_twh",
]


def state_coefficients(
    perf: Mapping[str, float] | pd.Series,
    geometry: Mapping[str, float] | pd.Series,
    constants: dict,
) -> dict[str, float]:
    """Calculate floor-normalized coefficients using scalar envelope functions.

    When present, constants["roof"] supplies r_se, eps_dr and alpha_roof.
    alpha_sol is the total window-plus-roof coefficient.
    """
    air = constants["air"]
    building = constants["building"]

    htr = h_tr(
        u_wall=float(perf["u_walls"]),
        u_win=float(perf["u_windows"]),
        u_roof=float(perf["u_roof"]),
        u_floor=float(perf["u_floor"]),
        r_wall=float(geometry["r_wall"]),
        r_win=float(geometry["r_win"]),
        r_roof_floor=float(geometry["r_roof_floor"]),
    )
    ach = ach_inf(float(perf["n50"]), building["n_div"])
    hinf = h_inf(air["rho"], air["cp"], ach, building["h_ceil"])
    latent = lam_coeff(
        air["rho"], air["h_fg"], ach, building["h_ceil"],
    )
    solar = alpha_sol(
        r_win=float(geometry["r_win"]),
        shgc=float(perf["shgc"]),
        f_shade=float(perf["f_shade"]),
        f_ori=constants["cooling"]["f_ori"],
    )
    # Old caller-supplied constants without roof parameters retain zero terms.
    roof = constants.get("roof", {"r_se": 0.0, "eps_dr": 0.0, "alpha_roof": 0.0})
    r_rf = float(geometry["r_roof_floor"])
    u_roof = float(perf["u_roof"])
    r_se = float(roof["r_se"])
    solar += alpha_roof_sol(
        r_rf, u_roof, float(perf["alpha_roof"] if "alpha_roof" in perf else roof["alpha_roof"]), r_se,
    )
    longwave = q_lw_roof(r_rf, u_roof, r_se, float(roof["eps_dr"]))
    return {
        "h_tr": htr,
        "ach": ach,
        "h_inf": hinf,
        "lam": latent,
        "h": h_total(htr, hinf),
        "alpha_sol": solar,
        "q_lw": longwave,
    }


def monthly_vdd(
    climate: pd.DataFrame,
    alpha_sol_val: float,
    g_int_val: float,
    h_val: float,
    lam_val: float,
    w_in: float,
    t_sp: float,
    *,
    q_lw: float = 0.0,
    g_lat: float = 0.0,
) -> pd.DataFrame:
    """Sum daily VDD by calendar month using daily balance-point temperatures.

    Each day's balance point uses that day's rsds directly. Arithmetic
    follows src.core.cooling, with array operations replacing scalar daily
    calls. Partial months are allowed; n_days counts supplied observations.
    The caller supplies one observation per climate day.
    """
    parameters = (
        alpha_sol_val, g_int_val, h_val, lam_val, w_in, t_sp, q_lw, g_lat,
    )
    if not np.isfinite(parameters).all():
        raise ValueError("VDD parameters must be finite.")
    if not h_val > 0.0:
        raise ValueError("h_val must be positive.")
    if not q_lw >= 0.0:
        raise ValueError("q_lw must be nonnegative.")
    if not g_lat >= 0.0:
        raise ValueError("g_lat must be nonnegative.")
    if not lam_val >= 0.0:
        raise ValueError("lam_val must be nonnegative.")
    if not w_in >= 0.0:
        raise ValueError("w_in must be nonnegative.")

    daily = climate[["time", "tas", "huss", "rsds"]].copy()
    daily["time"] = pd.to_datetime(daily["time"], errors="raise")
    if daily["time"].isna().any():
        raise ValueError("Climate time must not contain missing dates.")

    values = daily[["tas", "huss", "rsds"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Climate values must be finite.")
    tas, huss, rsds = values.T
    if not ((huss >= 0.0) & (huss < 1.0)).all():
        raise ValueError("huss must satisfy 0 <= huss < 1.")

    daily["year"] = daily["time"].dt.year
    daily["month"] = daily["time"].dt.month
    balance = t_sp - (alpha_sol_val * rsds + g_int_val - q_lw) / h_val

    humidity = huss / (1.0 - huss)
    increment = np.maximum(lam_val * (humidity - w_in) + g_lat, 0.0) / h_val
    effective = tas + increment
    daily["vdd_dry"] = np.maximum(tas - balance, 0.0)
    daily["vdd_hum"] = np.maximum(effective - balance, 0.0)

    return daily.groupby(["year", "month"], as_index=False, sort=True).agg(
        vdd_dry=("vdd_dry", "sum"),
        vdd_hum=("vdd_hum", "sum"),
        n_days=("time", "size"),
    )


def aggregate_performance_areas(stock: Stock) -> dict[tuple[str, str], float]:
    """Collapse structural/thermal vintages before evaluating climate kernels."""
    areas = {}
    for (_, _, ht, pid), area in stock.items():
        if area > 0.0:
            key = (ht, pid)
            areas[key] = areas.get(key, 0.0) + area
    return areas


def housing_stock_options(assumptions: dict, foong_csv: CsvPath, iso3: str) -> dict:
    """Resolve optional stock splits; null new-build shares use the snapshot."""
    settings = assumptions.get("building", {}).get("housing_type", {})
    if not settings.get("enabled", False):
        return {}
    return {
        "type_shares": housing_type_shares(foong_csv, iso3),
        "new_build_shares": settings.get("new_build_shares"),
    }


def _state_at(
    initial: dict[str, float],
    targets: dict[int, float],
    year: int,
    lifetime: float,
    rr_annual: float,
    alpha_max: float,
    assumptions: dict,
    **stock_options,
) -> Stock:
    """Recover a year's state by simulating from the original initialization."""
    renovation = assumptions["renovation"]
    _, state = simulate_stock(
        initial_f=initial,
        targets={t: area for t, area in targets.items() if t <= year},
        lifetime=lifetime,
        rr_annual=rr_annual,
        alpha_max=alpha_max,
        baseline=(assumptions["renovation"]["scenario_params"][stock_options["scenario_engine"].scenario]
                  if stock_options.get("scenario_engine") is not None
                  else renovation["default_scenario"]) == "Baseline",
        representative=assumptions["vintage"]["representative_year"],
        renovation_cycle=renovation["renovation_cycle"],
        step=renovation["step_years"],
        n_sd=assumptions["lifetime"]["n_sd"],
        **stock_options,
    )
    return state


def cooling_demand_country(
    iso3: str,
    ssp: str,
    stock_years: list[int],
    climate: pd.DataFrame,
    drivers: pd.DataFrame,
    urban_land: pd.DataFrame | None,
    gamma: float | None,
    vintage_shares: pd.DataFrame,
    envelope_paths: tuple[CsvPath, CsvPath, CsvPath, CsvPath],
    geometry_paths: tuple[CsvPath, CsvPath],
    constants: dict,
    assumptions: dict,
    gains: pd.DataFrame,
    scenario_engine=None,
) -> pd.DataFrame:
    """Return annual cooling thermal demand for one country and SSP.

    geometry_paths contains the typology CSV and the long-form Foong GFA CSV.
    Drivers (with floor_m2 from data/processed/floor_area_pop.csv) must
    already describe this country and SSP; urban_land and gamma are
    ignored and may be None.
    Climate is caller-built and must include daily data for every requested
    stock year. Annual totals cover the supplied days without extrapolation.

    Occupant gains use target floor area per capita. Demand and mean
    intensities use realized stock, which may exceed a declining target.
    """
    targets = floor_area_targets(drivers, urban_land, gamma, stock_years)
    if not targets:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    shares = vintage_shares.loc[vintage_shares["iso3"].eq(iso3)]
    initial = initial_stock(shares, targets[min(targets)])
    scenario = assumptions["renovation"]["default_scenario"]
    if scenario_engine is not None:
        scenario = assumptions["renovation"]["scenario_params"][scenario_engine.scenario]
    rr_annual, alpha_max = renovation_params(assumptions, scenario, iso3)
    lifetime = lifetime_for(assumptions, iso3)

    vintage_table = envelope_by_vintage(*envelope_paths, iso3=iso3)
    latest = latest_code_performance(*envelope_paths, iso3=iso3)
    stock_options = housing_stock_options(assumptions, geometry_paths[1], iso3)
    if scenario_engine is not None:
        if not stock_options:
            raise ValueError("scenario_engine requires the housing-type axis.")
        stock_options["scenario_engine"] = scenario_engine
    geometry = country_component_ratios(
        *geometry_paths,
        wwr_by_class=constants["building"]["wwr_by_class"],
        height="Gross",
        iso3=iso3, by_type=bool(stock_options),
    )
    geometry = geometry.set_index("housing_type") if stock_options else geometry.iloc[0]

    population = drivers.loc[
        drivers["year"].isin(targets), ["year", "pop"],
    ].set_index("year")["pop"]
    selected_gains = gains.loc[
        gains["iso3"].eq(iso3)
        & gains["ssp"].eq(ssp)
        & gains["year"].isin(targets),
        ["year", "g_light", "g_app"],
    ]
    if selected_gains["year"].duplicated().any():
        raise ValueError(f"Duplicate gains years for {iso3}, {ssp}.")
    selected_gains = selected_gains.set_index("year").reindex(list(targets))
    missing_gains = selected_gains.index[
        selected_gains.isna().any(axis=1)
    ].tolist()
    if missing_gains:
        raise ValueError(f"Missing internal gains for years: {missing_gains}.")

    daily = climate[["time", "tas", "huss", "rsds"]].copy()
    daily["time"] = pd.to_datetime(daily["time"], errors="raise")
    if daily["time"].isna().any():
        raise ValueError("Climate time must not contain missing dates.")
    climate_by_year = {
        int(year): frame
        for year, frame in daily.groupby(daily["time"].dt.year, sort=False)
    }
    missing_climate = sorted(set(targets) - set(climate_by_year))
    if missing_climate:
        raise ValueError(f"Missing climate for years: {missing_climate}.")

    cooling = constants["cooling"]
    t_sp = float(cooling["t_sp"])
    w_in = indoor_humidity(cooling)
    sensible_w, latent_w = occupant_heat(cooling)
    c_q = float(cooling["c_q"])

    rows: list[dict[str, str | int | float]] = []
    for year in sorted(targets):
        f_pc = targets[year] / float(population.loc[year])
        annual_gains = selected_gains.loc[year]
        internal = g_int(
            g_occ(sensible_w, f_pc),
            float(annual_gains["g_light"]),
            float(annual_gains["g_app"]),
        )
        state = _state_at(
            initial, targets, year, lifetime, rr_annual, alpha_max, assumptions,
            **stock_options,
        )
        total_floor = sum(area for area in state.values() if area > 0.0)
        if not total_floor > 0.0:
            raise ValueError(f"No positive realized floor area in {year}.")

        # Reset each year: weather and gains must never leak between years.
        cache: dict[
            tuple[float, float, float, float, float], tuple[float, float]
        ] = {}
        dry_kwh = 0.0
        humid_kwh = 0.0
        thermal_state = aggregate_performance_areas(state) if scenario_engine is not None else state
        for cell, area in thermal_state.items():
            vintage, renovation_vintage = cell[:2]
            ht = cell[0] if scenario_engine is not None else cell[2] if stock_options else None
            if area <= 0.0:
                continue
            perf = (scenario_engine.registry.performance(cell[1]) if scenario_engine is not None
                    else performance_for_state(
                        vintage_table, latest, iso3, vintage, renovation_vintage, ht=ht))
            coeffs = state_coefficients(
                perf, geometry.loc[ht] if ht else geometry, constants,
            )
            h_val = coeffs["h"]
            lam_val = coeffs["lam"]
            solar = coeffs["alpha_sol"]
            longwave = coeffs["q_lw"]
            key = tuple(
                round(value, 6)
                for value in (h_val, lam_val, solar, internal, longwave)
            )
            if stock_options:
                key = (h_val, lam_val, solar, internal, longwave)
            if scenario_engine is not None:
                key = cell  # One kernel per (ht, pid), after area aggregation.
            if key not in cache:
                monthly = monthly_vdd(
                    climate_by_year[year],
                    solar,
                    internal,
                    h_val,
                    lam_val,
                    w_in,
                    t_sp,
                    q_lw=longwave,
                    g_lat=latent_gain(latent_w, f_pc),
                )
                cache[key] = (
                    float(c_q * h_val * monthly["vdd_dry"].sum()),
                    float(c_q * h_val * monthly["vdd_hum"].sum()),
                )
            q_dry, q_hum = cache[key]
            dry_kwh += area * q_dry
            humid_kwh += area * q_hum

        rows.append({
            "iso3": iso3,
            "ssp": ssp,
            "year": year,
            "floor_m2": total_floor,
            "q_cool_dry_kwh_m2": dry_kwh / total_floor,
            "q_cool_hum_kwh_m2": humid_kwh / total_floor,
            "demand_dry_twh": dry_kwh / 1e9,
            "demand_hum_twh": humid_kwh / 1e9,
        })

    return pd.DataFrame(rows, columns=_OUTPUT_COLUMNS)



import xarray as xr


def grid_monthly_vdd(
    ds: xr.Dataset,
    alpha_sol_val: float | xr.DataArray,
    g_int_val: float | xr.DataArray,
    h_val: float | xr.DataArray,
    lam_val: float | xr.DataArray,
    w_in: float,
    t_sp: float,
    tas: str = "tas",
    huss: str = "huss",
    rsds: str = "rsds",
    *,
    q_lw: float | xr.DataArray = 0.0,
    g_lat: float | xr.DataArray = 0.0,
    decompose: bool = False,
) -> xr.Dataset:
    """Sum daily cell-level kernels from docs/cooling.md section 6.

    Climate dimensions are (time, lat, lon), with tas in degC, huss in
    kg/kg, and rsds in W/m2. Supply one observation per climate day.

    Spatial parameters are finite scalars or DataArrays with dimensions
    (lat, lon) and exactly matching coordinates. DataArrays may contain
    NaN; a missing parameter masks all five outputs at that cell.

    Each array parameter's domain and completeness checks use one computed
    spatial all() reduction. The huss domain check also computes one
    reduction. Kernel arithmetic and monthly sums preserve dask laziness.

    Output dimensions are (month_index, lat, lon), with month_index YYYYMM
    and integer year/month coordinates. Partial months and CF calendars
    are supported. Day counts retain integer dtype unless missing
    parameters require NaN output.

    With decompose=True, also return eight vdd_<combo> counterfactuals.
    H enables infiltration plus occupant latent; S/I enable solar/sensible
    internal gains; x disables that factor.
    Longwave stays on. Additional daily graphs are reduced one at a time;
    eager climate inputs are chunked only in this opt-in path.
    """
    if not np.isscalar(w_in) or not np.isscalar(t_sp):
        raise ValueError("w_in and t_sp must be scalars.")
    if not np.isfinite([w_in, t_sp]).all():
        raise ValueError("VDD parameters must be finite.")
    if not w_in >= 0.0:
        raise ValueError("w_in must be nonnegative.")

    missing = None
    for name, value in (
        ("alpha_sol_val", alpha_sol_val), ("g_int_val", g_int_val),
        ("h_val", h_val), ("lam_val", lam_val), ("q_lw", q_lw),
        ("g_lat", g_lat),
    ):
        if isinstance(value, xr.DataArray):
            if value.dims != ("lat", "lon"):
                raise ValueError(f"{name} must have dimensions (lat, lon).")
            for axis in ("lat", "lon"):
                if axis not in value.coords or not value[axis].equals(ds[axis]):
                    raise ValueError(
                        f"{name} must match climate {axis} coordinates."
                    )
            valid = np.isfinite(value)
            if name == "h_val":
                valid = valid & (value > 0.0)
            elif name in ("lam_val", "q_lw", "g_lat"):
                valid = valid & (value >= 0.0)
            valid = valid | value.isnull()
            summary = xr.concat(
                [valid, value.notnull()], dim="parameter_check",
            ).all(dim=("lat", "lon")).compute().values
            if not bool(summary[0]):
                raise ValueError(
                    f"Invalid {name}: finite values required, "
                    "h > 0, lam >= 0, q_lw >= 0, g_lat >= 0; NaN allowed."
                )
            if not bool(summary[1]):
                missing = (
                    value.isnull() if missing is None
                    else missing | value.isnull()
                )
        else:
            if not np.isscalar(value) or not np.isfinite(value):
                raise ValueError(
                    "VDD parameters must be finite scalars or grid DataArrays."
                )
            if name == "h_val" and not value > 0.0:
                raise ValueError("h_val must be positive.")
            if name in ("lam_val", "q_lw", "g_lat") and not value >= 0.0:
                raise ValueError(f"{name} must be nonnegative.")

    for name in (tas, huss, rsds):
        if set(ds[name].dims) != {"time", "lat", "lon"}:
            raise ValueError("Climate data must have time, lat, lon dimensions.")
    if ds.time.dims != ("time",) or bool(ds.time.isnull().any().item()):
        raise ValueError("Climate time must be one-dimensional and nonmissing.")

    if decompose:
        ds = ds.chunk({"time": 31})
    temperature = ds[tas]
    specific_humidity = ds[huss]
    radiation = ds[rsds]
    valid_humidity = (specific_humidity >= 0.0) & (specific_humidity < 1.0)
    if not bool(valid_humidity.all().compute().item()):
        raise ValueError("huss must satisfy 0 <= huss < 1.")

    balance = t_sp - (alpha_sol_val * radiation + g_int_val - q_lw) / h_val
    humidity = specific_humidity / (1.0 - specific_humidity)
    excess = (humidity - w_in).clip(min=0.0)
    effective = temperature + (lam_val * (humidity - w_in) + g_lat).clip(min=0.0) / h_val
    on_dry = temperature > balance
    on_hum = effective > balance
    daily = xr.Dataset({
        "vdd_dry": (temperature - balance).clip(min=0.0),
        "vdd_hum": (effective - balance).clip(min=0.0),
        "days_dry": on_dry.astype(np.int64),
        "days_hum": on_hum.astype(np.int64),
        "dw_on": excess.where(on_hum, 0.0),
    })
    month_index = (
        ds.time.dt.year * 100 + ds.time.dt.month
    ).rename("month_index")
    monthly = daily.groupby(month_index).sum(dim="time", skipna=False)
    if decompose:
        # Reuse the original reductions, including their operation order.
        monthly["vdd_HSI"] = monthly["vdd_hum"]
        monthly["vdd_xSI"] = monthly["vdd_dry"]
        for combo in ("HxI", "HSx", "xxI", "xSx", "Hxx", "xxx"):
            solar = alpha_sol_val * radiation if combo[1] == "S" else 0.0
            internal = g_int_val if combo[2] == "I" else 0.0
            combo_balance = t_sp - (solar + internal - q_lw) / h_val
            combo_temperature = effective if combo[0] == "H" else temperature
            monthly[f"vdd_{combo}"] = (
                (combo_temperature - combo_balance).clip(min=0.0)
                .groupby(month_index).sum(dim="time", skipna=False)
            )
    monthly = monthly.assign_coords(
        year=(monthly.month_index // 100).astype(np.int64),
        month=(monthly.month_index % 100).astype(np.int64),
    ).transpose("month_index", "lat", "lon")
    if missing is not None:
        monthly = monthly.where(~missing)
    for name, units in (
        ("vdd_dry", "K day"),
        ("vdd_hum", "K day"),
        ("days_dry", "count"),
        ("days_hum", "count"),
        ("dw_on", "kg/kg day"),
    ):
        monthly[name].attrs["units"] = units
    if decompose:
        for combo in ("HSI", "xSI", "HxI", "HSx", "xxI", "xSx", "Hxx", "xxx"):
            monthly[f"vdd_{combo}"].attrs["units"] = "K day"
    return monthly
