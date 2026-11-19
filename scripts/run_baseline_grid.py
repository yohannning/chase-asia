"""Asia-wide monthly baseline grids with stock parameters frozen at 2020."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Optional, Sequence

try:
    from scripts import run_grid_vdd as shared
except ModuleNotFoundError as exc:
    if exc.name != "scripts":
        raise
    import run_grid_vdd as shared


DOMAIN_COUNTRIES = (
    "CHN", "JPN", "KOR", "PRK", "MNG", "TWN",
    "BRN", "IDN", "KHM", "LAO", "MMR", "MYS", "PHL", "SGP", "THA",
    "TLS", "VNM",
    "AFG", "BGD", "BTN", "IND", "LKA", "MDV", "NPL", "PAK",
)
VARIABLE_UNITS = {
    "VDDwHum": "K day",
    "VDDwoHum": "K day",
    "DeltaHum": "kg/kg day",
    "ACdaywHum": "count",   # NOT "days": CF time unit would decode as timedelta
    "ACdaywoHum": "count",
    "Qcooling": "kWh/m2",
    "Qsensible": "kWh/m2",
    "Qlatent": "kWh/m2",
}
FIELD_NAMES = {
    "h": "H_field",
    "lam": "LAM_field",
    "alpha_sol": "ALPHA_field",
    "q_lw": "QLW_field",
    "g_int": "GINT_field",
    "g_lat": "GLAT_field",
}
Task = tuple[str, str, dict[str, Path]]


def build_parser() -> argparse.ArgumentParser:
    parser = shared.build_parser(
        scenario_labels=("baseline",), default_scenario_label="baseline",
    )
    parser.description = __doc__
    parser.set_defaults(countries=list(DOMAIN_COUNTRIES))
    parser.add_argument(
        "--proxy-csv", type=Path,
        help="Default: <repo-data>/raw/envelope/scenario_proxy_assignment.csv",
    )
    return parser


def build_tasks(
    args: argparse.Namespace, scenarios: Mapping[str, str],
) -> list[Task]:
    unknown = sorted(set(args.ssps) - set(scenarios))
    if unknown:
        raise ValueError(f"Unknown SSPs: {', '.join(unknown)}")
    if set(args.countries) != set(DOMAIN_COUNTRIES):
        raise ValueError(
            "Baseline uses the fixed Asia-wide DOMAIN_COUNTRIES; "
            "omit --countries."
        )
    return [
        (
            gcm, ssp,
            {
                name: args.out_root / "baseline" / scenarios[ssp]
                / f"{name}_Baseline_{scenarios[ssp]}_{gcm}{shared.filename_suffix(args)}.nc"
                for name in VARIABLE_UNITS
            },
        )
        for ssp in args.ssps
        for gcm in args.gcms
    ]


def frozen_coefficients(
    states: Sequence[shared.State],
    internal: float,
    constants: dict,
    rho: Any = None,
) -> dict[str, Any]:
    """Apply cell density to prepared envelopes before evaluating VDD.

    Property-first preparation supplies one envelope per country/year.
    Multiple coefficient states remain supported for existing callers.
    """
    import numpy as np

    areas = np.asarray([area for _, area, _ in states], dtype=float)
    total = float(areas.sum())
    if (
        not len(areas) or not np.isfinite(areas).all()
        or (areas <= 0.0).any() or not np.isfinite(total) or total <= 0.0
    ):
        raise ValueError("Frozen baseline requires positive finite stock areas.")
    if not np.isfinite(internal):
        raise ValueError("Frozen internal gains must be finite.")

    h_value = 0.0
    lam_value = 0.0
    solar = 0.0
    longwave = 0.0
    latent = 0.0
    for _, area, coefficients in states:
        weight = area / total
        h_state, lam_state = shared.effective_coefficients(
            coefficients, constants, rho,
        )
        h_value = h_value + weight * h_state
        lam_value = lam_value + weight * lam_state
        solar += weight * coefficients["alpha_sol"]
        longwave += weight * coefficients.get("q_lw", 0.0)
        latent += weight * coefficients.get("g_lat", 0.0)
    return {
        "h": h_value,
        "lam": lam_value,
        "alpha_sol": float(solar),
        "q_lw": float(longwave),
        "g_int": float(internal),
        "g_lat": float(latent),
    }


def prepare_frozen_inputs(
    args: argparse.Namespace, loaded: Sequence[str],
) -> tuple[dict, dict, dict, dict]:
    """Prepare each available country/SSP independently; report exclusions once."""
    import numpy as np
    import pandas as pd

    # Individual loaders reject unknown country filters. Load available rows
    # first, then intersect at country/SSP level without borrowing stock inputs.
    load_args = argparse.Namespace(**vars(args))
    load_args.countries = None
    inputs = shared.load_inputs(load_args)
    u_path = inputs["envelope_paths"][0]
    available = set(pd.read_csv(u_path, usecols=["iso3"])["iso3"].dropna())
    proxy_path = (
        args.proxy_csv
        or args.repo_data / "raw/envelope/scenario_proxy_assignment.csv"
    )
    proxies = pd.read_csv(proxy_path, dtype=str)
    if proxies["iso3"].duplicated().any():
        raise ValueError("Proxy assignments must have unique iso3 entries.")
    proxy_map = {
        row.iso3: row.proxy
        for row in proxies.itertuples(index=False)
        if isinstance(row.proxy, str)
        and re.fullmatch(r"[A-Z]{3}", row.proxy)
        and row.proxy in available
        and row.iso3 not in available
    }
    vintage_path = getattr(args, "vintage_envelope_proxy_csv", None)
    if vintage_path is None:
        default = args.repo_data / shared._DATA_DEFAULTS["vintage_envelope_proxy_csv"]
        vintage_path = default if default.exists() else None
    if vintage_path is not None:
        vintage = pd.read_csv(vintage_path, dtype=str)
        if vintage["iso3"].isna().any() or vintage["iso3"].duplicated().any():
            raise ValueError("Vintage envelope proxies require unique iso3 entries.")
        for row in vintage.itertuples(index=False):
            if not isinstance(row.proxy, str) or not re.fullmatch(r"[A-Z]{3}", row.proxy):
                raise ValueError(f"Invalid vintage envelope proxy for {row.iso3}.")
            if row.proxy not in available:
                raise ValueError(f"Unavailable vintage envelope proxy: {row.proxy}.")
            if row.iso3 not in available:
                proxy_map[row.iso3] = row.proxy
    inputs["envelope_proxies"] = proxy_map
    geometry_codes = set(
        pd.read_csv(inputs["geometry_paths"][0], usecols=["country"])["country"]
    )
    share_codes = set(inputs["shares"]["iso3"])
    floor_codes = set(inputs["drivers"]["iso3"])
    prepared: dict[str, dict] = {ssp: {} for ssp in args.ssps}
    excluded: dict[str, dict] = {ssp: {} for ssp in args.ssps}

    for ssp in args.ssps:
        for country in DOMAIN_COUNTRIES:
            reasons = []
            if country not in loaded:
                reasons.append("absent from GADM")
            if country not in share_codes:
                reasons.append("missing vintage shares")
            if country not in floor_codes:
                reasons.append("missing floor area")
            if country not in geometry_codes:
                reasons.append("missing geometry")
            if country not in available and country not in proxy_map:
                reasons.append("missing envelope/plain-ISO3 proxy")
            for name in ("drivers", "gains"):
                frame = inputs[name]
                rows = frame.loc[
                    frame["iso3"].eq(country) & frame["ssp"].eq(ssp)
                    & frame["year"].eq(2020)
                ]
                if rows.empty or rows.isna().any().any():
                    reasons.append(f"missing 2020 {name}")
            if reasons:
                excluded[ssp][country] = "; ".join(reasons)
                continue
            try:
                internal, states = prepare_frozen_country(
                    country, ssp, inputs,
                )
                for _, _, coefficients in states:
                    values = [
                        coefficients[key]
                        for key in ("h", "h_tr", "lam", "ach", "alpha_sol", "q_lw")
                    ]
                    if not np.isfinite(values).all():
                        raise ValueError("Nonfinite envelope coefficients.")
                    if coefficients["h"] <= 0 or min(
                        coefficients["lam"], coefficients["ach"],
                    ) < 0:
                        raise ValueError("Invalid heat-transfer coefficients.")
                frozen_coefficients(states, internal, inputs["constants"])
            except (ValueError, KeyError) as exc:
                excluded[ssp][country] = f"unusable 2020 inputs: {exc}"
                continue
            prepared[ssp][country] = (internal, states)

    print("Excluded countries by SSP: " + json.dumps(excluded, sort_keys=True))
    return inputs, prepared, excluded, proxy_map


def prepare_frozen_country(
    country: str, ssp: str, inputs: dict,
) -> tuple[float, list[shared.State]]:
    """Freeze the property-first envelope at 2020."""
    return prepare_property_mean_country(country, ssp, 2020, inputs)


def prepare_property_mean_country(
    country: str, ssp: str, year: int, inputs: dict,
) -> tuple[float, list[shared.State]]:
    """Area-average a year's raw stock properties, then derive coefficients."""
    import numpy as np

    from src.data.building_stock import initial_stock
    from src.data.config import lifetime_for, renovation_params
    from src.data.envelope import (
        country_component_ratios, envelope_by_vintage,
        latest_code_performance, performance_for_state,
    )
    from src.run.cooling import _state_at, housing_stock_options, state_coefficients
    from src.run.stock_dynamic import floor_area_targets

    def select(frame: Any) -> Any:
        return frame.loc[
            frame["iso3"].eq(country) & frame["ssp"].eq(ssp)
        ].copy()

    constants = inputs["constants"]
    assumptions = inputs["assumptions"]
    step = int(assumptions["renovation"]["step_years"])
    if step <= 0 or year < 2020 or (year - 2020) % step:
        raise ValueError(
            f"Requested years must lie on the stock model's {step}-year "
            "steps from 2020."
        )
    model_years = list(range(2020, year + 1, step))
    targets = floor_area_targets(select(inputs["drivers"]), None, None, model_years)
    shares = inputs["shares"].loc[inputs["shares"]["iso3"].eq(country)]
    initial = initial_stock(shares, targets[2020])
    scenario = assumptions["renovation"]["default_scenario"]
    rr, alpha_max = renovation_params(assumptions, scenario, country)
    stock_options = housing_stock_options(
        assumptions, inputs["geometry_paths"][1], country,
    ) if assumptions.get("building", {}).get("housing_type", {}).get("enabled") else {}
    stock = _state_at(
        initial, targets, year, lifetime_for(assumptions, country),
        rr, alpha_max, assumptions, **stock_options,
    )
    envelope_country = inputs.get("envelope_proxies", {}).get(country, country)
    vintage_table = envelope_by_vintage(
        *inputs["envelope_paths"], iso3=envelope_country,
    ).assign(iso3=country)
    latest = latest_code_performance(
        *inputs["envelope_paths"], iso3=envelope_country,
    ).assign(iso3=country)
    geometry = country_component_ratios(
        *inputs["geometry_paths"],
        wwr_by_class=constants["building"]["wwr_by_class"],
        height="Gross", iso3=country, by_type=bool(stock_options),
    )
    geometry = geometry.set_index("housing_type") if stock_options else geometry.iloc[0]
    properties = (
        "u_walls", "u_roof", "u_floor", "u_windows",
        "n50", "shgc", "f_shade",
    )
    states = []
    for ht in ("single", "multi") if stock_options else (None,):
        areas = []
        rows = []
        for cell, area in sorted(stock.items()):
            vintage, renovation_vintage = cell[:2]
            if ht is not None and cell[2] != ht:
                continue
            if area < 1e6:
                continue
            performance = performance_for_state(
                vintage_table, latest, country, vintage, renovation_vintage, ht=ht,
            )
            areas.append(float(area))
            rows.append([float(performance[key]) for key in properties])
        if not areas and ht is not None:
            continue
        areas = np.asarray(areas, dtype=float)
        total = float(areas.sum())
        if (
            not len(areas) or not np.isfinite(areas).all()
            or (areas <= 0).any() or not np.isfinite(total) or total <= 0
        ):
            raise ValueError("Frozen baseline requires positive finite stock areas.")
        values = np.asarray(rows, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite envelope properties.")
        averaged = dict(zip(properties, np.average(values, axis=0, weights=areas)))
        coefficients = state_coefficients(averaged, geometry.loc[ht] if ht else geometry, constants)
        label = f"{year}-property-mean" + (f"|{ht}" if ht else "")
        states.append((label, total, coefficients))
    if not states:
        raise ValueError("Frozen baseline requires positive finite stock areas.")
    internal = country_internal_gains(country, ssp, [year], inputs)[year]
    return internal, states


def country_internal_gains(
    country: str, ssp: str, years: Sequence[int], inputs: dict,
    *, latent: bool = False, components: bool = False,
) -> dict[int, float | tuple[float, float, float]]:
    """Use S1's floor-area and gain equations without evolving the envelope."""
    import numpy as np

    from src.core.cooling import g_int, g_lat, g_occ, occupant_heat
    from src.run.stock_dynamic import floor_area_targets

    step = int(inputs["assumptions"]["renovation"]["step_years"])
    if step <= 0 or any(year < 2020 or (year - 2020) % step for year in years):
        raise ValueError(
            f"Requested years must lie on the stock model's {step}-year "
            "steps from 2020."
        )

    def select(frame: Any) -> Any:
        return frame.loc[
            frame["iso3"].eq(country) & frame["ssp"].eq(ssp)
        ].copy()

    drivers = select(inputs["drivers"])
    targets = floor_area_targets(drivers, None, None, years)
    gains = select(inputs["gains"])
    if gains["year"].duplicated().any():
        raise ValueError(f"Duplicate internal gains for {country}/{ssp}.")
    gains = gains.set_index("year").reindex(list(years))
    if gains[["g_light", "g_app"]].isna().any().any():
        raise ValueError(f"Missing internal gains for {country}/{ssp}.")
    population = drivers.set_index("year")["pop"]
    sensible_w, latent_w = occupant_heat(inputs["constants"]["cooling"])
    result = {}
    for year in sorted(years):
        pop = float(population.loc[year])
        if not np.isfinite(pop) or pop <= 0:
            raise ValueError(f"Invalid population for {country}/{ssp}/{year}.")
        internal = float(g_int(
            g_occ(
                sensible_w,
                targets[year] / pop,
            ),
            float(gains.loc[year, "g_light"]),
            float(gains.loc[year, "g_app"]),
        ))
        if not np.isfinite(internal):
            raise ValueError(f"Nonfinite internal gains for {country}/{ssp}/{year}.")
        result[year] = ((targets[year] / pop, float(gains.loc[year, "g_light"]),
                         float(gains.loc[year, "g_app"])) if components else
                        g_lat(latent_w, targets[year] / pop) if latent else internal)
    return result


def build_baseline_fields(
    mask: Any, prepared: Mapping[str, tuple[float, Sequence[shared.State]]],
    ssp: str, years: Sequence[int], inputs: dict, rho: Any = None,
) -> dict[int, Any]:
    """Share frozen envelope arrays across yearly internal-gain mosaics."""
    import numpy as np
    import xarray as xr

    gains = {
        country: country_internal_gains(country, ssp, years, inputs)
        for country in prepared
    }
    latent_gains = {
        country: (country_internal_gains(country, ssp, years, inputs, latent=True)
                  if "occupant" in inputs["constants"]["cooling"]
                  else dict.fromkeys(years, 0.0))
        for country in prepared
    }
    envelope = build_parameter_mosaic(
        mask, prepared, inputs["constants"], rho,
        state_resolved=inputs["assumptions"].get("building", {}).get("housing_type", {}).get("enabled", False),
    ).drop_vars(["GINT_field", "GLAT_field"])
    result = {}
    for year in years:
        internal = xr.full_like(mask, np.nan, dtype=float).rename("GINT_field")
        latent = xr.full_like(mask, np.nan, dtype=float).rename("GLAT_field")
        for number, country in enumerate(mask.attrs["iso3_order"], start=1):
            if country in gains:
                internal = xr.where(mask == number, gains[country][year], internal)
                latent = xr.where(mask == number, latent_gains[country][year], latent)
        internal.attrs = {"units": "W/m2 floor", "year": year}
        fields = envelope.copy(deep=False)
        fields["GINT_field"] = internal
        latent.attrs = {"units": "W/m2 floor", "year": year}
        fields["GLAT_field"] = latent
        result[year] = fields
    return result


def build_parameter_mosaic(
    mask: Any, prepared: Mapping[str, tuple[float, Sequence[shared.State]]],
    constants: dict, rho: Any = None, *, state_resolved: bool = False,
) -> Any:
    """Fill country-id cells; all unmodeled and noncountry cells remain NaN."""
    import numpy as np
    import xarray as xr

    if state_resolved:
        labels = sorted({label for _, states in prepared.values()
                         for label, _, _ in states})
        parts = []
        for label in labels:
            selected = {}
            weights = xr.zeros_like(mask, dtype=float)
            for number, country in enumerate(mask.attrs["iso3_order"], start=1):
                if country not in prepared:
                    continue
                internal, states = prepared[country]
                total = sum(area for _, area, _ in states)
                chosen = [state for state in states if state[0] == label]
                if chosen:
                    selected[country] = (internal, chosen)
                    weights = xr.where(mask == number, chosen[0][1] / total, weights)
            part = build_parameter_mosaic(mask, selected, constants, rho)
            part["area_weight"] = weights
            parts.append(part.expand_dims(state=[label]))
        if not parts:
            empty = build_parameter_mosaic(mask, {}, constants, rho)
            empty["area_weight"] = xr.zeros_like(mask, dtype=float)
            parts = [empty.expand_dims(state=["empty"])]
        return xr.concat(parts, dim="state", join="exact")

    if mask.dims != ("lat", "lon"):
        raise ValueError("mask must have dimensions (lat, lon).")
    if rho is not None:
        if rho.dims != ("lat", "lon"):
            raise ValueError("rho must have dimensions (lat, lon).")
        xr.align(mask, rho, join="exact")
        if not bool(((np.isfinite(rho) & (rho > 0)) | rho.isnull()).all()):
            raise ValueError("rho must be positive finite or NaN.")
    order = mask.attrs["iso3_order"]
    unknown = sorted(set(prepared) - set(order))
    if unknown:
        raise ValueError(f"Prepared countries absent from mask: {unknown}")
    fields = {
        name: xr.full_like(mask, np.nan, dtype=float).rename(name)
        for name in FIELD_NAMES.values()
    }
    for number, country in enumerate(order, start=1):
        if country not in prepared:
            continue
        internal, states = prepared[country]
        parameters = frozen_coefficients(states, internal, constants, rho)
        for key, name in FIELD_NAMES.items():
            fields[name] = xr.where(mask == number, parameters[key], fields[name])
    result = xr.Dataset(fields).transpose("lat", "lon")
    for name, units in (
        ("H_field", "W/K per m2 floor"),
        ("LAM_field", "W/(kg/kg) per m2 floor"),
        ("ALPHA_field", "1"),
        ("QLW_field", "W/m2 floor"),
        ("GINT_field", "W/m2 floor"),
        ("GLAT_field", "W/m2 floor"),
    ):
        result[name].attrs = {"units": units, "stock_year": 2020}
    return result


def derive_variables(monthly: Any, fields: Any, c_q: float) -> Any:
    """Reconstruct monthly loads without clipping the sensible residual."""
    import numpy as np
    import xarray as xr

    if not np.isfinite(c_q) or c_q <= 0:
        raise ValueError("c_q must be positive and finite.")
    monthly, fields = xr.align(monthly, fields, join="exact")
    result = xr.Dataset({
        "VDDwHum": monthly["vdd_hum"],
        "VDDwoHum": monthly["vdd_dry"],
        "DeltaHum": monthly["dw_on"],
        "ACdaywHum": monthly["days_hum"].astype(float),
        "ACdaywoHum": monthly["days_dry"].astype(float),
    })
    result["Qcooling"] = c_q * fields["H_field"] * result["VDDwHum"]
    result["Qlatent"] = c_q * fields["H_field"] * (
        monthly["vdd_hum"] - monthly["vdd_dry"]
    )
    result["Qsensible"] = result["Qcooling"] - result["Qlatent"]
    valid = fields.to_array().notnull().all("variable")
    result = result.where(valid).transpose("month_index", "lat", "lon")
    for name, units in VARIABLE_UNITS.items():
        result[name].attrs = {"units": units}
    return result


def calculate_monthly(
    climate: Any, fields: Any, w_in: float, t_sp: float, c_q: float,
    *, derive=derive_variables, decompose: bool = False,
) -> Any:
    """Evaluate each envelope before area-weighting VDD and thermal demand."""
    from src.run.cooling import grid_monthly_vdd

    if "state" not in fields.dims:
        monthly = grid_monthly_vdd(
            climate, fields["ALPHA_field"], fields["GINT_field"],
            fields["H_field"], fields["LAM_field"], w_in, t_sp,
            q_lw=fields["QLW_field"],
            g_lat=fields.get("GLAT_field", 0.0),
            **({"decompose": True} if decompose else {}),
        )
        return derive(monthly, fields, c_q)
    result = None
    for index in range(fields.sizes["state"]):
        state = fields.isel(state=index, drop=True)
        weight = state["area_weight"]
        part = calculate_monthly(
            climate, state.drop_vars("area_weight"), w_in, t_sp, c_q,
            derive=derive,
            **({"decompose": True} if decompose else {}),
        )
        weighted = (part * weight).where(weight > 0, 0.0)
        result = weighted if result is None else result + weighted
    result = result.where(fields["area_weight"].sum("state") > 0)
    for name in result:
        result[name].attrs = part[name].attrs
    return result


def run_tasks(
    args: argparse.Namespace, tasks: Sequence[Task], scenarios: Mapping[str, str],
) -> None:
    import numpy as np
    import xarray as xr

    from src.core.cooling import indoor_humidity
    from src.data.air_density import load_rho
    from src.data.climate import country_mask, load_climate
    from src.util.boundaries import load_country_boundaries

    if not tasks:
        return
    boundaries = load_country_boundaries(args.gpkg)
    boundaries = boundaries.loc[
        boundaries["GID_0"].isin(DOMAIN_COUNTRIES)
    ].copy()
    if boundaries.empty or boundaries.crs is None:
        raise ValueError("The GADM Asia subset must be nonempty with a CRS.")
    boundaries = boundaries.to_crs("EPSG:4326")
    loaded = list(dict.fromkeys(boundaries["GID_0"]))
    west, south, east, north = boundaries.total_bounds
    bbox = [west - 0.5, south - 0.5, east + 0.5, north + 0.5]
    if not np.isfinite(bbox).all():
        raise ValueError("Asia boundaries must have finite total bounds.")

    inputs, prepared, excluded, proxies = prepare_frozen_inputs(args, loaded)
    constants = inputs["constants"]
    cooling = constants["cooling"]
    t_sp = float(cooling["t_sp"])
    w_in = indoor_humidity(cooling)
    c_q = float(cooling["c_q"])

    # Read only sample coordinates; load_climate applies the union bbox + pad.
    sample_gcm, sample_ssp, _ = tasks[0]
    sample_year = args.years[0]
    with load_climate(
        args.climate_root, sample_gcm, scenarios[sample_ssp], "tas",
        years=(sample_year, sample_year), iso3=loaded,
        boundaries=boundaries, chunks={"time": 31},
    ) as sample:
        mask = country_mask(boundaries, sample.lat, sample.lon)

    rho = None
    if args.rho_nc is not None:
        with load_rho(args.rho_nc) as source:
            rho = source.sel(
                lat=mask.lat, lon=mask.lon, method="nearest", tolerance=1e-6,
            ).assign_coords(lat=mask.lat, lon=mask.lon).transpose("lat", "lon").load()

    mosaics = {}
    for gcm, ssp, paths in tasks:
        missing = {
            name: path for name, path in paths.items()
            if args.overwrite or not path.exists()
        }
        if not missing:
            continue
        if ssp not in mosaics:
            mosaics[ssp] = build_baseline_fields(
                mask, prepared[ssp], ssp, args.years, inputs, rho,
            )
        parts = []
        for year in args.years:
            fields = mosaics[ssp][year]
            with ExitStack() as resources:
                sources = []
                for variable in ("tas", "huss", "rsds"):
                    source = load_climate(
                        args.climate_root, gcm, scenarios[ssp], variable,
                        years=(year, year), iso3=loaded,
                        boundaries=boundaries, chunks={"time": 31},
                    )
                    resources.callback(source.close)
                    sources.append(source[[variable]])
                climate = xr.merge(
                    sources, join="exact", compat="equals", combine_attrs="drop",
                )
                if any(climate.sizes[axis] == 0 for axis in ("time", "lat", "lon")):
                    raise ValueError(f"Empty climate selection: {gcm}/{ssp}/{year}")
                xr.align(climate, mask, join="exact")
                parts.append(calculate_monthly(
                    climate, fields, w_in, t_sp, c_q,
                ).compute())
            print(f"COMPUTED {gcm}/{ssp}/{year}")

        result = xr.concat(
            parts, dim="month_index", data_vars="all", coords="minimal",
            compat="equals", join="exact",
        ).sortby("month_index")
        if not result.get_index("month_index").is_unique:
            raise ValueError(f"Duplicate output months: {gcm}/{ssp}")
        provenance = (
            "2020 stock states retained at area >= 1e6 m2; u_walls, u_roof, "
            "u_floor, u_windows, n50, shgc and f_shade separately weighted "
            "by retained floor area, then coefficients computed once. "
            "Envelope frozen at 2020; g_int follows yearly S1 gains. "
            "With spatial rho, H=h_tr+rho*ACH*h_ceil*cp/3600 and "
            "Lambda=rho*ACH*h_ceil*h_fg/3600; no spatial averaging."
        )
        attrs = {
            "scenario": "Baseline",
            "scenario_label": "baseline",
            "ssp": ssp,
            "climate_scenario": scenarios[ssp],
            "gcm": gcm,
            "stock_year": 2020,
            "minimum_state_area_m2": 1e6,
            "frozen_parameter_provenance": provenance,
            "included_countries": ",".join(prepared[ssp]),
            "excluded_countries": ",".join(excluded[ssp]),
            "exclusion_reasons": json.dumps(excluded[ssp], sort_keys=True),
            "domain_countries": ",".join(DOMAIN_COUNTRIES),
            "loaded_countries": ",".join(loaded),
            "envelope_proxies": json.dumps({
                country: proxies[country] for country in prepared[ssp]
                if country in proxies
            }, sort_keys=True),
            "domain_bbox_west_south_east_north": json.dumps(bbox),
            "spatial_selection": "Union GADM bbox + 0.5 degrees; country mask",
            "rho_mode": "spatial" if rho is not None else "constant",
            "rho_source": str(args.rho_nc) if rho is not None else "constants.air.rho",
            "t_sp": t_sp,
            "w_in": w_in,
            "c_q": c_q,
            "requested_years": ",".join(map(str, args.years)),
            "renovation_scenario": inputs["assumptions"]["renovation"]["default_scenario"],
        }
        if inputs["assumptions"].get("building", {}).get("housing_type", {}).get("enabled"):
            attrs["housing_type_axis"] = 1
            attrs["frozen_parameter_provenance"] = (
                "2020 properties area-weighted within each housing type; "
                "type-specific roof and envelope coefficients; demand and VDD "
                "area-weighted after daily balance-point evaluation."
            )
        for name, path in missing.items():
            output = result[[name]].copy(deep=False)
            output.attrs = {**attrs, "units": VARIABLE_UNITS[name]}
            shared.write_output(output, path)
            print(f"WROTE {path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo = str(Path(__file__).resolve().parents[1])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.run.cooling import SSP_CLIMATE

    try:
        shared.configure_housing_axis(args)
        tasks = build_tasks(args, SSP_CLIMATE)
    except ValueError as exc:
        parser.error(str(exc))
    pending = [
        task for task in tasks
        if args.overwrite or any(not path.exists() for path in task[2].values())
    ]
    if args.dry_run:
        for gcm, ssp, paths in tasks:
            print(f"GROUP {gcm}/{ssp} years={args.years}")
            for path in paths.values():
                action = "WRITE" if args.overwrite or not path.exists() else "SKIP"
                print(f"  {action} {path}")
        print(
            f"Total: {len(tasks)} groups ({6 * len(tasks)} files); "
            f"to produce: {len(pending)} groups; "
            f"existing skipped: {len(tasks) - len(pending)} groups"
        )
        return 0
    print(
        f"Groups to produce: {len(pending)}; "
        f"existing skipped: {len(tasks) - len(pending)}"
    )
    run_tasks(args, pending, SSP_CLIMATE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
