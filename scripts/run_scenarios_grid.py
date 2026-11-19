"""Unified, resumable Asia-wide monthly scenario grids.

Climate files are opened once per block and shared by every scenario.
Parameter mosaics use the native ISIMIP 0.5-degree cell centers; climate
coordinates are checked against that grid before calculation.

SSP1/2/3/5 stock drivers map to ssp126/245/370/585 climate directories and
output names. S1-S4 use the housing-type scenario engine; Baseline retains
its frozen-envelope path. Engine runs require an explicit output --tag.

Checkpoint files assume a single writer per output path.
"""

from __future__ import annotations

import argparse
import gc
from itertools import groupby
from math import isfinite
from time import perf_counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Optional, Sequence

try:
    from scripts import run_baseline_grid as baseline
    from scripts import run_grid_vdd as shared
except ModuleNotFoundError as exc:
    if exc.name != "scripts":
        raise
    import run_baseline_grid as baseline
    import run_grid_vdd as shared


SCENARIO_FOLDERS = {
    "Baseline": "baseline",
    "S1": "S1",
    "S2": "S2",
    "S3": "S3",
    "S4": "S4",
    # Goal 2 variants (PROPOSE 2026-11-04): U-only (n50 frozen) and the
    # technical ceiling TC with its own U-only twin.
    "S1U": "S1U",
    "S2U": "S2U",
    "S3U": "S3U",
    "S4U": "S4U",
    "TC": "TC",
    "TCU": "TCU",
    # Policy-delay variants (2026-11-10): base scenario with every policy
    # start 10 years later; S1 until then (src/run/scenario.py).
    "S2D": "S2D",
    "S3D": "S3D",
    "S4D": "S4D",
    "TCD": "TCD",
    # Window retrofit variants (2026-11-11).
    "S3W": "S3W", "S4W": "S4W", "S3WN": "S3WN", "S4WN": "S4WN",
}
SCENARIO_VARIANTS = {
    "S1U": "u_only", "S2U": "u_only", "S3U": "u_only", "S4U": "u_only",
    "TC": "technical_ceiling", "TCU": "technical_ceiling_u_only",
    "S2D": "policy_delay_10y", "S3D": "policy_delay_10y", "S4D": "policy_delay_10y",
    "TCD": "technical_ceiling_policy_delay_10y",
    "S3W": "window_retrofit_p1", "S4W": "window_retrofit_p1",
    "S3WN": "window_retrofit_p1_partial_n50", "S4WN": "window_retrofit_p1_partial_n50",
}
VARIABLE_UNITS = {
    **baseline.VARIABLE_UNITS,
    "QcoolingwoHum": "kWh/m2",
}
DECOMPOSITION_COMBOS = ("HSI", "xSI", "HxI", "HSx", "xxI", "xSx", "Hxx", "xxx")
DECOMPOSITION_VARIABLES = {f"Q_{combo}" for combo in DECOMPOSITION_COMBOS}
Block = tuple[int, int, dict[str, Path]]


def _scenario_names(value: str) -> list[str]:
    names = shared._csv_items(value)
    unknown = sorted(set(names) - set(SCENARIO_FOLDERS))
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown scenarios: {', '.join(unknown)}"
        )
    return names


def _setpoints(value: str) -> list[float]:
    try:
        values = [float(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated set-points.") from exc
    if not values or any(not isfinite(t) for t in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Set-points must be finite and unique.")
    return values


def _odd_window(value: str) -> int:
    window = int(value)
    if window < 1 or window % 2 == 0:
        raise argparse.ArgumentTypeError("--climate-window must be an odd integer >= 1.")
    return window


def _span(value: str) -> tuple[int, int]:
    try:
        first, last = (int(part) for part in value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--climate-span must be FIRST:LAST.") from exc
    if first > last:
        raise argparse.ArgumentTypeError("--climate-span FIRST must not exceed LAST.")
    return first, last


def window_years(
    year: int, window: int, span: tuple[int, int],
) -> list[int]:
    """Climate years averaged for one stock year, clipped to the data span."""
    half = (window - 1) // 2
    years = [y for y in range(year - half, year + half + 1)
             if span[0] <= y <= span[1]]
    if not years:
        raise ValueError(f"No climate years within {span} for stock year {year}.")
    return years


def climate_years_for(year: int, args: Any) -> list[int]:
    """Climate years used for one stock year (fixed-climate runs map all years to one)."""
    window = getattr(args, "climate_window", 1)
    span = getattr(args, "climate_span", (2015, 2100))
    fixed = getattr(args, "climate_fixed_year", None)
    base = year if fixed is None else fixed
    return window_years(base, window, span) if (window > 1 or fixed is not None) else [year]


def relabel_months(monthly: Any, year: int) -> Any:
    """Move one climate year's YYYYMM labels onto the stock year."""
    import numpy as np

    months = np.asarray(monthly.month_index.values) % 100
    return monthly.assign_coords(
        month_index=year * 100 + months,
        year=("month_index", np.full(months.shape, year, dtype=np.int64)),
        month=("month_index", months.astype(np.int64)),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--climate-root", required=True, type=Path)
    parser.add_argument("--gpkg", required=True, type=Path)
    parser.add_argument("--repo-data", type=Path, default=Path("data"))
    parser.add_argument(
        "--gcms", type=shared._csv_items,
        default=(
            "gfdl-esm4,ipsl-cm6a-lr,mpi-esm1-2-hr,"
            "mri-esm2-0,ukesm1-0-ll"
        ),
    )
    parser.add_argument(
        "--ssps", type=shared._csv_items, default="SSP1,SSP2,SSP3,SSP5",
    )
    parser.add_argument(
        "--scenarios", type=_scenario_names, default="Baseline,S1",
    )
    parser.add_argument("--setpoints", type=_setpoints,
                        help="Comma-separated temperatures; default: constants t_sp.")
    parser.add_argument("--years", type=shared._years, default="2020:2100:5")
    parser.add_argument(
        "--alpha-roof", type=float,
        help="Single roof absorptivity; default: shared CSV stock value (0.7).",
    )
    parser.add_argument("--housing-type-axis", action="store_true",
                        help="Resolve single/multi housing; also enabled by config.")
    parser.add_argument(
        "--decompose-load", action="store_true",
        help="Write a separate Baseline 24 C factorial load checkpoint.",
    )
    parser.add_argument(
        "--decompose-scenarios", type=shared._csv_items, default="Baseline",
        help="Scenarios that get the 24 C factorial checkpoint with --decompose-load "
             "(default Baseline; e.g. Baseline,S1,S2,S3,S4,TC).",
    )
    parser.add_argument("--tag", default="", help="Append a tag to output filenames.")
    parser.add_argument("--countries", type=shared._csv_items,
                        default=list(baseline.DOMAIN_COUNTRIES))
    parser.add_argument("--rho-nc", type=Path)
    parser.add_argument(
        "--climate-window", type=_odd_window, default=1,
        help="Average each stock year over N centred climate years (odd; "
             "default 1 = single year, unchanged path). Adds _w{N} to names.",
    )
    parser.add_argument(
        "--climate-span", type=_span, default=(2015, 2100),
        help="First:last climate years available to windows (default 2015:2100).",
    )
    parser.add_argument(
        "--climate-fixed-year", type=int, default=None,
        help="Use the climate of this year (with --climate-window) for every "
             "stock year: socioeconomic-only counterfactual. Adds _cf{Y} to names.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Ignore existing checkpoints and recompute requested years.",
    )
    for name, relative in shared._DATA_DEFAULTS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"), type=Path,
            help=f"Default: <repo-data>/{relative}",
        )
    parser.add_argument(
        "--constants-yaml", type=Path,
        help="Default: <repo-data>/../config/constants.yaml",
    )
    parser.add_argument(
        "--assumptions-yaml", type=Path,
        help="Default: <repo-data>/../config/assumptions.yaml",
    )
    parser.add_argument(
        "--proxy-csv", type=Path,
        help="Default: <repo-data>/raw/envelope/scenario_proxy_assignment.csv",
    )
    for name in ("performance_levels", "diffusion", "retrofit_overrides"):
        parser.add_argument(
            "--" + name.replace("_", "-") + "-csv", type=Path,
            help=f"Default: <repo-data>/raw/envelope/scenario_{name}.csv",
        )
    parser.set_defaults(countries=list(baseline.DOMAIN_COUNTRIES))
    return parser


def existing_years(path: Path, *, decompose: bool = False) -> set[int]:
    """Read checkpoint years; missing, unreadable or invalid files return set()."""
    import numpy as np
    import xarray as xr

    try:
        with xr.open_dataset(path, decode_times=False) as source:
            if decompose and not (DECOMPOSITION_VARIABLES | {"Qcooling"}).issubset(source.data_vars):
                return set()
            if "year" not in source.coords:
                return set()
            values = np.asarray(source.year.values).ravel()
            if not np.isfinite(values).all():
                return set()
            if not np.equal(values, np.floor(values)).all():
                return set()
            return {int(value) for value in values}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return set()


def atomic_merge(
    path: Path, batch: Any, *, overwrite: bool = False,
) -> None:
    """Merge months, prefer new duplicates, then atomically publish the result.

    overwrite discards the old output only when the replacement is ready.
    Call it only for the first checkpoint of an overwrite run.
    """
    import numpy as np
    import xarray as xr

    path = Path(path)
    batch = batch.load()
    if not batch.sizes.get("month_index", 0):
        raise ValueError("Cannot checkpoint an empty month batch.")

    parts = []
    if path.exists() and not overwrite:
        try:
            with xr.open_dataset(path, decode_times=False) as source:
                old = source.load()
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            print(f"REBUILD unreadable checkpoint {path}: {exc}")
        else:
            if "year" not in old.coords or "month_index" not in old.dims:
                print(f"REBUILD checkpoint without year/month coordinates: {path}")
            elif batch.attrs.get("load_decomposition") == 1 and not (
                (DECOMPOSITION_VARIABLES | {"Qcooling"}).issubset(old.data_vars)
            ):
                # Planning marks every requested year missing in this case.
                # Drop the incompatible old schema only once a batch is ready.
                print(f"REBUILD checkpoint without load decomposition: {path}")
            else:
                if set(old.data_vars) != set(batch.data_vars):
                    raise ValueError(
                        f"Checkpoint variables differ at {path}; use --overwrite."
                    )
                parts.append(old)
    parts.append(batch)

    merged = xr.concat(
        parts, dim="month_index", data_vars="all", coords="minimal",
        compat="equals", join="exact", combine_attrs="override",
    )
    keep = ~merged.get_index("month_index").duplicated(keep="last")
    merged = merged.isel(month_index=keep).sortby("month_index")
    indices = np.asarray(merged.month_index.values)
    if (
        not np.isfinite(indices).all()
        or not np.equal(indices, np.floor(indices)).all()
        or not np.isin(indices % 100, np.arange(1, 13)).all()
    ):
        raise ValueError("month_index must contain integer YYYYMM values.")
    merged = merged.assign_coords(
        year=("month_index", (indices // 100).astype(np.int64)),
        month=("month_index", (indices % 100).astype(np.int64)),
    )
    merged.attrs.update(batch.attrs)

    # Do not carry source-file chunk sizes or encodings into a larger file.
    for variable in merged.variables.values():
        variable.encoding = {}
    encoding = {
        name: {"zlib": True, "complevel": 4}
        for name, variable in merged.variables.items()
        if variable.ndim and np.issubdtype(variable.dtype, np.number)
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        merged.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def indoor_suffix(constants: dict) -> str:
    """Indoor-condition tag: fixed humidity ratio, or legacy RH."""
    cooling = constants["cooling"]
    if "w_in" in cooling:
        return f"{cooling['t_sp']:g}c{round(cooling['w_in'] * 1000):g}g"
    return f"{cooling['t_sp']:g}c{cooling['rh_in']:g}p"


def output_path(
    args: argparse.Namespace, scenario: str, climate_ssp: str, gcm: str,
    suffix: str = "",
) -> Path:
    tag = (f"_{suffix}" if suffix else "") + shared.filename_suffix(args)
    return (
        args.out_root / SCENARIO_FOLDERS[scenario] / climate_ssp
        / f"{scenario}_{climate_ssp}_{gcm}{tag}.nc"
    )


def _block_range(path: Path) -> tuple[int, int]:
    match = re.search(r"_(\d{4})_(\d{4})\.nc$", path.name)
    if match is None:
        raise ValueError(f"Missing climate block year range: {path}")
    return tuple(map(int, match.groups()))


def discover_blocks(
    root: Path, gcm: str, climate_ssp: str, years: set[int],
) -> list[Block]:
    """Inspect filenames only; match tas/huss/rsds by identical year range."""
    from src.data.climate import find_climate_files

    if not years:
        return []
    span = (min(years), max(years))
    tables = {}
    for variable in ("tas", "huss", "rsds"):
        table = {}
        for path in find_climate_files(
            root, gcm, climate_ssp, variable, years=span,
        ):
            bounds = _block_range(path)
            if bounds in table:
                raise ValueError(f"Duplicate {variable} block: {bounds}")
            table[bounds] = path
        tables[variable] = table

    blocks = []
    for (start, end), tas_path in sorted(tables["tas"].items()):
        if not any(start <= year <= end for year in years):
            continue
        paths = {"tas": tas_path}
        for variable in ("huss", "rsds"):
            try:
                paths[variable] = tables[variable][(start, end)]
            except KeyError as exc:
                raise ValueError(
                    f"No matching {variable} block for {tas_path}"
                ) from exc
        blocks.append((start, end, paths))

    for year in sorted(years):
        count = sum(start <= year <= end for start, end, _ in blocks)
        if count != 1:
            raise ValueError(
                f"{gcm}/{climate_ssp}/{year}: expected one climate block, "
                f"found {count}."
            )
    return blocks


def plan_runs(
    args: argparse.Namespace, climate_ssps: Mapping[str, str],
) -> list[dict[str, Any]]:
    plans = []
    for gcm in args.gcms:
        for ssp in args.ssps:
            climate_ssp = climate_ssps[ssp]
            paths = {}
            for t_sp in args.setpoints:
                suffix = indoor_suffix({
                    "cooling": {**args.cooling, "t_sp": t_sp},
                })
                if getattr(args, "climate_window", 1) > 1:
                    suffix += f"_w{args.climate_window}"
                if getattr(args, "climate_fixed_year", None) is not None:
                    suffix += f"_cf{args.climate_fixed_year}"
                for scenario in args.scenarios:
                    path = output_path(args, scenario, climate_ssp, gcm, suffix)
                    paths[(scenario, t_sp, False)] = path
                    if args.decompose_load and scenario in getattr(args, "decompose_scenarios", ["Baseline"]) and t_sp == 24:
                        paths[(scenario, t_sp, True)] = path.with_name(path.stem + "_dec.nc")
            missing = {
                key: set(args.years) - (
                    set() if args.overwrite else existing_years(path, decompose=key[2])
                )
                for key, path in paths.items()
            }
            needed = set().union(*missing.values())
            window = getattr(args, "climate_window", 1)
            if window > 1 or getattr(args, "climate_fixed_year", None) is not None:
                needed = set().union(set(), *(
                    climate_years_for(year, args) for year in needed
                ))
            blocks = discover_blocks(
                args.climate_root, gcm, climate_ssp, needed,
            )
            plans.append({
                "gcm": gcm, "ssp": ssp, "climate_ssp": climate_ssp,
                "paths": paths, "missing": missing, "blocks": blocks,
            })
    return plans


def prepare_domain(args: argparse.Namespace) -> tuple[Any, Any, list, Any]:
    """Build the baseline domain without opening a sample climate file."""
    import numpy as np

    from src.data.air_density import load_rho
    from src.data.climate import country_mask
    from src.util.boundaries import load_country_boundaries

    boundaries = load_country_boundaries(args.gpkg)
    boundaries = boundaries.loc[
        boundaries["GID_0"].isin(args.countries)
    ].copy()
    if boundaries.empty or boundaries.crs is None:
        raise ValueError("The GADM Asia subset must be nonempty with a CRS.")
    boundaries = boundaries.to_crs("EPSG:4326")
    west, south, east, north = boundaries.total_bounds
    bbox = [west - 0.5, south - 0.5, east + 0.5, north + 0.5]
    if not np.isfinite(bbox).all():
        raise ValueError("Asia boundaries must have finite total bounds.")

    lat = np.arange(89.75, -90.0, -0.5)
    lon = np.arange(-179.75, 180.0, 0.5)
    lat = lat[(lat >= bbox[1]) & (lat <= bbox[3])]
    lon = lon[(lon >= bbox[0]) & (lon <= bbox[2])]
    mask = country_mask(boundaries, lat, lon)

    rho = None
    if args.rho_nc is not None:
        with load_rho(args.rho_nc) as source:
            rho = source.sel(
                lat=mask.lat, lon=mask.lon, method="nearest", tolerance=1e-6,
            ).assign_coords(
                lat=mask.lat, lon=mask.lon,
            ).transpose("lat", "lon").load()
    return boundaries, mask, bbox, rho


def prepare_fields(
    args: argparse.Namespace, ssp: str, loaded: Sequence[str],
    mask: Any, rho: Any,
) -> tuple[dict, dict, dict]:
    """Prepare SSP-specific fields before opening its climate blocks."""
    local_args = argparse.Namespace(**vars(args))
    local_args.ssps = [ssp]
    inputs, prepared, excluded, proxies = baseline.prepare_frozen_inputs(
        local_args, loaded,
    )
    constants = inputs["constants"]
    frozen = prepared[ssp]
    housing_axis = inputs["assumptions"].get("building", {}).get("housing_type", {}).get("enabled", False)
    fields = {}
    exclusions = {}

    if "Baseline" in args.scenarios:
        yearly = baseline.build_baseline_fields(
            mask, frozen, ssp, args.years, inputs, rho,
        )
        for year in args.years:
            fields[("Baseline", year)] = yearly[year]
        exclusions["Baseline"] = excluded[ssp]

    engine_scenarios = [name for name in args.scenarios if name != "Baseline"]
    if engine_scenarios:
        from copy import deepcopy
        from src.data.scenario import load_scenario_data

        engine_inputs = dict(inputs)
        engine_inputs["assumptions"] = deepcopy(inputs["assumptions"])
        engine_inputs["assumptions"].setdefault("building", {}).setdefault("housing_type", {})["enabled"] = True
        def scenario_path(name):
            return getattr(args, name + "_csv") or args.repo_data / f"raw/envelope/scenario_{name}.csv"
        engine_inputs["scenario_data"] = load_scenario_data(
            scenario_path("performance_levels"),
            args.solar_params_csv or args.repo_data / shared._DATA_DEFAULTS["solar_params_csv"],
            scenario_path("diffusion"),
            args.proxy_csv or args.repo_data / "raw/envelope/scenario_proxy_assignment.csv",
            scenario_path("retrofit_overrides"), engine_inputs["assumptions"],
        )

    c_level_clamps = {}
    for scenario in engine_scenarios:
        by_year = {year: {} for year in args.years}
        scenario_excluded = {}
        for country in loaded:
            try:
                country_years = shared.prepare_country(
                    country, ssp, args.years, engine_inputs, scenario=scenario,
                    c_level_clamps=c_level_clamps,
                )
                for year in args.years:
                    internal, states = country_years[year]
                    baseline.frozen_coefficients(states, internal, constants)
            except (ValueError, KeyError) as exc:
                scenario_excluded[country] = f"unusable {scenario} stock inputs: {exc}"
                continue
            for year in args.years:
                by_year[year][country] = country_years[year]

        for year in args.years:
            mosaic = baseline.build_parameter_mosaic(
                mask, by_year[year], constants, rho, state_resolved=True,
            )
            for variable in mosaic.data_vars.values():
                variable.attrs["stock_year"] = year
            fields[(scenario, year)] = mosaic
        exclusions[scenario] = scenario_excluded

    # One 2-D density per year, shared by all scenarios and envelope states.
    import numpy as np
    import xarray as xr

    occupant_inputs = {
        country: baseline.country_internal_gains(
            country, ssp, args.years, inputs, components=True,
        )
        for country in loaded
        if any(country not in reasons for reasons in exclusions.values())
    }
    for year in args.years:
        components = []
        for index, name in enumerate(("F_PC", "GLIGHT_field", "GAPP_field")):
            field = xr.full_like(mask, np.nan, dtype=float)
            for number, country in enumerate(mask.attrs["iso3_order"], start=1):
                if country in occupant_inputs:
                    field = xr.where(mask == number, occupant_inputs[country][year][index], field)
            components.append((name, field))
        occ = 1.0 / components[0][1]
        occ.attrs = {"units": "persons/m2", "stock_year": year}
        for scenario in args.scenarios:
            mosaic = fields[(scenario, year)]
            mosaic["OCC_DENS"] = occ
            for name, field in components:
                mosaic[name] = field

    metadata = {
        "domain_countries": ",".join(baseline.DOMAIN_COUNTRIES),
        "loaded_countries": ",".join(loaded),
        "minimum_state_area_m2": 0.0 if engine_scenarios else 1e6,
        "envelope_proxies": json.dumps(proxies, sort_keys=True),
        "exclusion_reasons": json.dumps(exclusions, sort_keys=True),
        "rho_mode": "spatial" if rho is not None else "constant",
        "rho_source": (
            str(args.rho_nc) if rho is not None else "constants.air.rho"
        ),
        "requested_years": ",".join(map(str, getattr(args, "requested_years", args.years))),
        "renovation_scenario": (
            inputs["assumptions"]["renovation"]["default_scenario"]
        ),
    }
    if engine_scenarios:
        metadata["c_level_clamps"] = json.dumps(c_level_clamps, sort_keys=True)
        switched = inputs["assumptions"].get("scenario", {}).get(
            "cooling_dominated_n50_retrofit") or []
        if switched:
            metadata["cooling_dominated_n50_retrofit"] = json.dumps(list(switched))
    if housing_axis:
        metadata["housing_type_axis"] = 1
    print(f"PREPARED {ssp}: {json.dumps(exclusions, sort_keys=True)}")
    return fields, constants, metadata


def _crop(source: Any, bbox: Sequence[float]) -> Any:
    selections = {}
    for axis, low, high in (
        ("lat", bbox[1], bbox[3]),
        ("lon", bbox[0], bbox[2]),
    ):
        index = source.get_index(axis)
        if not index.is_unique or not (
            index.is_monotonic_increasing or index.is_monotonic_decreasing
        ):
            raise ValueError(f"Climate {axis} must be unique and monotonic.")
        if index.is_monotonic_decreasing:
            low, high = high, low
        selections[axis] = slice(low, high)
    return source.sel(**selections)


def _validate_grid(climate: Any, mask: Any) -> None:
    import numpy as np

    for axis in ("lat", "lon"):
        if not np.array_equal(
            np.sort(climate[axis].values), np.sort(mask[axis].values),
        ):
            raise ValueError(
                f"Climate {axis} differs from the native ISIMIP 0.5-degree "
                "domain grid."
            )


def _year_climate(climate: Any, year: int) -> Any:
    """Reject incomplete years so a partial year cannot become a checkpoint."""
    import numpy as np

    selected = climate.sel(time=str(year))
    if not selected.sizes.get("time", 0):
        raise ValueError(f"No climate days for {year}.")
    time = selected.time
    day_numbers = time.dt.dayofyear.values
    complete = (
        np.array_equal(day_numbers, np.arange(1, len(day_numbers) + 1))
        and int(time.dt.month.values[-1]) == 12
        and int(time.dt.day.values[-1])
        == int(time.dt.days_in_month.values[-1])
    )
    if not complete:
        raise ValueError(f"Climate year {year} is incomplete or has duplicate days.")
    return selected


def derive_variables(monthly: Any, fields: Any, c_q: float) -> Any:
    result = baseline.derive_variables(monthly, fields, c_q)
    result["QcoolingwoHum"] = (
        c_q * fields["H_field"] * result["VDDwoHum"]
    ).transpose("month_index", "lat", "lon")
    result["QcoolingwoHum"].attrs = {
        "units": VARIABLE_UNITS["QcoolingwoHum"],
    }
    if "vdd_HSI" in monthly:
        # This function is called per housing type, before area weighting.
        for combo in DECOMPOSITION_COMBOS:
            result[f"Q_{combo}"] = (
                c_q * fields["H_field"] * monthly[f"vdd_{combo}"]
            ).transpose("month_index", "lat", "lon")
            result[f"Q_{combo}"].attrs = {"units": "kWh/m2"}
    return result


def batch_attributes(
    metadata: Mapping[str, Any], scenario: str, plan: Mapping[str, Any],
    ssp: str, t_sp: float, w_in: float, c_q: float, bbox: Sequence[float],
) -> dict:
    """Output attributes for one scenario batch (shared by both run paths)."""
    attrs = {
        **metadata,
        "scenario": scenario,
        "scenario_label": SCENARIO_FOLDERS[scenario],
        "ssp": ssp,
        "climate_scenario": plan["climate_ssp"],
        "gcm": plan["gcm"],
        "t_sp": t_sp,
        "w_in": w_in,
        "c_q": c_q,
        "domain_bbox_west_south_east_north": json.dumps(bbox),
        "spatial_selection": (
            "Union GADM bbox + 0.5 degrees; country mask"
        ),
        "parameter_provenance": (
            "2020 raw envelope properties separately area-weighted, "
            "then coefficients computed once; yearly S1 gains; "
            "spatial density preserved in H and Lambda."
            if scenario == "Baseline" else
            "Retained stock states area-weighted before daily "
            "VDD; spatial density preserved in H and Lambda."
        ),
        "stock_parameter_mode": (
            "Envelope frozen at 2020; internal gains vary by year"
            if scenario == "Baseline" else
            "Scenario engine: (v, rv, ht, pid); property-first "
            "trajectories, component-wise cumulative retrofits"
        ),
    }
    if scenario == "Baseline":
        attrs.pop("c_level_clamps", None)
        attrs.pop("cooling_dominated_n50_retrofit", None)
    if scenario != "Baseline":
        attrs["scenario_engine"] = "2026-10-14"
        attrs["housing_type_axis"] = 1
    if scenario in SCENARIO_VARIANTS:
        attrs["scenario_variant"] = SCENARIO_VARIANTS[scenario]
        attrs["scenario_engine_variant"] = "2026-11-04"
    if metadata.get("housing_type_axis") or scenario != "Baseline":
        attrs["parameter_provenance"] = (
            "2020 properties averaged within housing type; "
            if scenario == "Baseline" else "Areas aggregated by (ht, pid) each year; "
        ) + (
            "type-specific geometry including roof solar and longwave; "
            "demand and VDD area-weighted after daily evaluation."
        )
    return attrs


def _retarget(fields: Any, cooling: Mapping[str, Any], t_sp: float) -> Any:
    """Share envelope arrays and adjust only the two occupant gain fields."""
    from src.core.cooling import occupant_heat

    if t_sp == float(cooling["t_sp"]):
        return fields
    sensible, latent = occupant_heat({**cooling, "t_sp": t_sp})
    result = fields.copy(deep=False)
    # Equivalent to delta_sensible * OCC_DENS, retaining the original division
    # and addition order so separate constants files also agree bit for bit.
    result["GINT_field"] = (
        sensible / fields["F_PC"] + fields["GLIGHT_field"] + fields["GAPP_field"]
    )
    result["GLAT_field"] = latent / fields["F_PC"]
    return result


def _timing(read: float, fields: float, compute: float) -> None:
    peak = ""
    try:
        import psutil
        memory = psutil.Process().memory_info()
        # Windows provides the process lifetime peak, rather than sampled RSS.
        label = "peak_rss_mib" if hasattr(memory, "peak_wset") else "rss_mib"
        value = getattr(memory, "peak_wset", memory.rss)
        peak = f" {label}={value / 2**20:.1f}"
    except (ImportError, OSError):
        pass
    print(f"TIMING read={read:.3f} fields={fields:.3f} compute={compute:.3f}{peak}")


def run_plans(args: argparse.Namespace, plans: Sequence[dict]) -> None:
    _run_plans(args, plans, window=1)


def _load_climate(
    resources: ExitStack, paths: Mapping[str, Path], years: Sequence[int],
    bbox: Sequence[float], mask: Any,
) -> Any:
    """Open one block, keep the requested years, validate and load them."""
    import xarray as xr

    sources = []
    for variable in ("tas", "huss", "rsds"):
        source = resources.enter_context(
            xr.open_dataset(paths[variable], chunks={"time": 31})
        )
        selected = _crop(source[[variable]], bbox)
        selected = selected.isel(time=selected.time.dt.year.isin(sorted(years)))
        if variable == "tas":
            selected = selected.assign(tas=selected.tas - 273.15)
            selected.tas.attrs["units"] = "degC"
        sources.append(selected)
    climate = xr.merge(sources, join="exact", compat="equals", combine_attrs="drop")
    _validate_grid(climate, mask)
    if not climate.get_index("time").is_unique:
        raise ValueError(f"Duplicate climate times in {paths['tas']}")
    climate.load()
    return climate


def run_plans_windowed(args: argparse.Namespace, plans: Sequence[dict]) -> None:
    """Use the same bounded field lifetime for centred climate windows."""
    _run_plans(args, plans, window=args.climate_window)


def _run_plans(args: argparse.Namespace, plans: Sequence[dict], *, window: int) -> None:
    import xarray as xr
    from src.core.cooling import indoor_humidity

    active = [plan for plan in plans if plan["blocks"]]
    if not active:
        return
    boundaries, mask, bbox, rho = prepare_domain(args)
    loaded = list(dict.fromkeys(boundaries["GID_0"]))
    span = getattr(args, "climate_span", (2015, 2100))

    # No SSP cache: only this SSP/block's fields survive. Reuse across GCMs
    # before eviction. Window sums contain monthly outputs, never daily graphs.
    for ssp, group in groupby(sorted(active, key=lambda p: p["ssp"]), key=lambda p: p["ssp"]):
        group = list(group)
        pending, used, sums, started = {}, {}, {}, set()
        for index, plan in enumerate(group):
            for key, years in plan["missing"].items():
                for year in sorted(years):
                    item = (index, key, year)
                    used[item] = climate_years_for(year, args)
                    pending[item] = set(used[item])
        bounds = sorted({(a, b) for plan in group for a, b, _ in plan["blocks"]})
        for start, end in bounds:
            stock_years = sorted({
                year for (_, _, year), years in pending.items()
                if any(start <= y <= end for y in years)
            })
            if not stock_years:
                continue
            local = argparse.Namespace(**vars(args))
            local.years = stock_years
            local.requested_years = getattr(args, "years", stock_years)
            tick = perf_counter()
            fields, constants, metadata = prepare_fields(local, ssp, loaded, mask, rho)
            field_seconds = perf_counter() - tick
            field_bytes = sum({
                id(var.data): var.nbytes
                for ds in fields.values() if hasattr(ds, "data_vars")
                for var in ds.data_vars.values()
            }.values())
            print(f"FIELDS {ssp} years={stock_years} retained_mib={field_bytes / 2**20:.1f}")
            cooling = constants["cooling"]
            w_in, c_q = indoor_humidity(cooling), float(cooling["c_q"])
            read_seconds = compute_seconds = 0.0
            for index, plan in enumerate(group):
                blocks = [paths for a, b, paths in plan["blocks"] if (a, b) == (start, end)]
                if not blocks:
                    continue
                block_years = sorted({
                    y for (i, _, _), years in pending.items() if i == index
                    for y in years if start <= y <= end
                })
                if not block_years:
                    continue
                with ExitStack() as resources:
                    tick = perf_counter()
                    climate = _load_climate(resources, blocks[0], block_years, bbox, mask)
                    weather = {y: _year_climate(climate, y) for y in block_years}
                    read_seconds += perf_counter() - tick
                    for key in plan["paths"]:
                        # String keys support callers using the original single-point plans.
                        scenario, t_sp, decompose = (
                            key if isinstance(key, tuple)
                            else (key, float(cooling["t_sp"]), False)
                        )
                        items = [item for item in pending if item[:2] == (index, key)]
                        for item in items:
                            year = item[2]
                            here = sorted(y for y in pending[item] if start <= y <= end)
                            if not here:
                                continue
                            tick = perf_counter()
                            parameters = _retarget(fields[(scenario, year)], cooling, t_sp).sel(
                                lat=climate.lat, lon=climate.lon,
                            )
                            for climate_year in here:
                                part = relabel_months(baseline.calculate_monthly(
                                    weather[climate_year], parameters, w_in, t_sp, c_q,
                                    derive=derive_variables,
                                    **({"decompose": True} if decompose else {}),
                                ).compute(), year)
                                if decompose:
                                    part = part[["Qcooling", *sorted(DECOMPOSITION_VARIABLES)]]
                                with xr.set_options(keep_attrs=True):
                                    sums[item] = part if item not in sums else sums[item] + part
                                pending[item].remove(climate_year)
                                del part
                            del parameters
                            compute_seconds += perf_counter() - tick
                            if pending[item]:
                                continue
                            with xr.set_options(keep_attrs=True):
                                batch = sums.pop(item) / len(used[item]) if len(used[item]) > 1 else sums.pop(item)
                            batch.attrs = batch_attributes(
                                metadata, scenario, plan, ssp, t_sp, w_in, c_q, bbox,
                            )
                            if decompose:
                                batch.attrs["load_decomposition"] = 1
                            if getattr(args, "climate_fixed_year", None) is not None:
                                batch.attrs["climate_fixed_year"] = args.climate_fixed_year
                                batch.attrs["climate_years"] = json.dumps({str(year): used[item]})
                            if window > 1:
                                batch.attrs["climate_window"] = window
                                batch.attrs["climate_years"] = json.dumps({str(year): used[item]})
                            path = plan["paths"][key]
                            atomic_merge(
                                path, batch,
                                overwrite=args.overwrite and (index, key) not in started,
                            )
                            started.add((index, key))
                            plan["missing"][key].discard(year)
                            del batch, pending[item], used[item]
                            print(f"CHECKPOINT {path} year={year}")
                    del weather, climate
                del resources
            del fields, constants, metadata
            gc.collect()
            _timing(read_seconds, field_seconds, compute_seconds)
        if pending:
            raise RuntimeError(f"Incomplete climate windows: {list(pending)}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if any(name != "Baseline" for name in args.scenarios) and not args.tag:
        parser.error("S1-S4 engine runs require --tag to isolate existing outputs.")

    repo = str(Path(__file__).resolve().parents[1])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.run.cooling import SSP_CLIMATE
    from src.data.config import load_constants

    aliases = {climate: ssp for ssp, climate in SSP_CLIMATE.items()}
    args.ssps = list(dict.fromkeys(aliases.get(ssp, ssp) for ssp in args.ssps))
    unknown = sorted(set(args.ssps) - set(SSP_CLIMATE))
    if unknown:
        parser.error(f"Unknown SSPs: {', '.join(unknown)}")

    # Output names carry the indoor condition (e.g. _24c12g) so runs with
    # different set-points coexist (2026-09-11).
    shared.configure_housing_axis(args)
    constants = load_constants(
        args.constants_yaml or args.repo_data.parent / "config" / "constants.yaml"
    )
    args.output_suffix = indoor_suffix(constants)
    if args.climate_window > 1:
        args.output_suffix += f"_w{args.climate_window}"
    if args.climate_fixed_year is not None:
        args.output_suffix += f"_cf{args.climate_fixed_year}"
    args.cooling = constants["cooling"]
    if args.setpoints is None:
        args.setpoints = [float(args.cooling["t_sp"])]
    if args.decompose_load and (not set(args.decompose_scenarios) <= set(args.scenarios) or 24 not in args.setpoints):
        parser.error("--decompose-load requires the --decompose-scenarios in --scenarios and set-point 24.")
    plans = plan_runs(args, SSP_CLIMATE)
    if args.dry_run:
        for plan in plans:
            for key in plan["paths"]:
                scenario, t_sp, decompose = key
                years = plan["missing"][key]
                print(
                    f"GROUP {plan['gcm']}/{plan['ssp']}/{scenario}/{t_sp:g} dec={decompose} "
                    f"missing_years={sorted(years)} "
                    f"output={plan['paths'][key]}"
                )
                blocks = [
                    (start, end) for start, end, _ in plan["blocks"]
                    if any(start <= year <= end for year in years)
                ]
                print(f"  required_blocks={blocks}")
            for start, end, paths in plan["blocks"]:
                print(f"OPEN ONCE {plan['gcm']}/{plan['ssp']} {start}:{end}")
                for variable, path in paths.items():
                    print(f"  {variable}: {path}")
        return 0

    if args.climate_window > 1 or args.climate_fixed_year is not None:
        run_plans_windowed(args, plans)
    else:
        run_plans(args, plans)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
