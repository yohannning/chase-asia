"""Batch country-bbox monthly VDD; execution occurs only through main().

Default CSVs are resolved relative to --repo-data (normally <repo>/data).
Floor area and population come from processed/floor_area_pop.csv
(precomputed; estimation in Supplementary Note S2).
Explicit CSV/config overrides are interpreted relative to the working
directory, or may be absolute user-supplied paths.

Stock always starts in 2020 and advances at the configured simulation step,
including intermediate years omitted from --years.

With --rho-nc, h retains its spatial dimensions; lam is its per-state
unweighted finite-cell mean, and lam_grid retains the spatial coefficient
needed to reconstruct latent loads.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Optional, Sequence


Task = tuple[str, str, str, int, Path]
State = tuple[str, float, dict[str, float]]
Prepared = dict[int, tuple[float, list[State]]]

_DATA_DEFAULTS = {
    "vintage_shares_supplement_csv": "raw/building_stock/vintage_share_supplement.csv",
    "gains_supplement_csv": "processed/internal_gains_supplement.csv",
    "vintage_envelope_proxy_csv": "raw/envelope/vintage_envelope_proxy.csv",
    "drivers_csv": "processed/floor_area_pop.csv",
    "vintage_shares_csv": (
        "raw/building_stock/asia_residential_vintage_share.csv"
    ),
    "gains_csv": "processed/internal_gains_asia.csv",
    "u_csv": "raw/envelope/u_value_by_vintage.csv",
    "n50_csv": "raw/envelope/n50_by_vintage.csv",
    "solar_params_csv": "raw/envelope/scenario_solar_params.csv",
    "shgc_csv": "raw/envelope/shgc_fshade_by_window_u.csv",
    "n50_default_csv": "raw/envelope/n50_default_by_window_u.csv",
    "typology_csv": "raw/envelope/asia_country_typology_ratios.csv",
    "height_shares_csv": "raw/envelope/foong_et_al_2025_gfa.csv",
}


def _csv_items(text: str) -> list[str]:
    values = [item.strip() for item in text.split(",")]
    if not values or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in values
    ):
        raise argparse.ArgumentTypeError(
            "Use comma-separated names containing letters, digits, '_' or '-'."
        )
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Duplicate entries are not allowed.")
    return values


def _years(text: str) -> list[int]:
    try:
        if ":" in text:
            start, end, step = map(int, text.split(":"))
            if step <= 0 or end < start:
                raise ValueError
            values = list(range(start, end + 1, step))
        else:
            values = [int(value.strip()) for value in text.split(",")]
        if not values or any(year < 2020 or year > 2100 for year in values):
            raise ValueError
        return sorted(set(values))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Use inclusive START:END:STEP or comma-separated years, 2020..2100."
        ) from exc


def build_parser(
    *,
    scenario_labels: Sequence[str] = ("baseline", "S1", "S2", "S3", "S4"),
    default_scenario_label: str = "S1",
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario-label", choices=scenario_labels,
        default=default_scenario_label,
        help="Output label only; stock dynamics use the configured assumptions.",
    )
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--climate-root", required=True, type=Path)
    parser.add_argument(
        "--gpkg", required=True, type=Path,
        help="Country boundaries with an ADM_0 layer and GID_0 column.",
    )
    parser.add_argument("--repo-data", type=Path, default=Path("data"))
    parser.add_argument(
        "--gcms", type=_csv_items,
        default="gfdl-esm4,ipsl-cm6a-lr,mpi-esm1-2-hr,mri-esm2-0,ukesm1-0-ll",
    )
    parser.add_argument(
        "--ssps", type=_csv_items, default="SSP1,SSP2,SSP3,SSP5",
    )
    parser.add_argument(
        "--countries", type=_csv_items,
        default="CHN,IDN,IND,JPN,KOR,MYS,PHL,THA,VNM",
    )
    parser.add_argument("--years", type=_years, default="2020:2100:5")
    parser.add_argument(
        "--alpha-roof", type=float,
        help="Single roof absorptivity; default: shared CSV stock value (0.7).",
    )
    parser.add_argument("--housing-type-axis", action="store_true",
                        help="Resolve single/multi housing; also enabled by config.")
    parser.add_argument("--tag", default="", help="Append a tag to output filenames.")
    parser.add_argument("--rho-nc", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    for name, relative in _DATA_DEFAULTS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=Path,
            help=f"Override input; default: <repo-data>/{relative}",
        )
    parser.add_argument(
        "--constants-yaml", type=Path,
        help="Default: <repo-data>/../config/constants.yaml",
    )
    parser.add_argument(
        "--assumptions-yaml", type=Path,
        help="Default: <repo-data>/../config/assumptions.yaml",
    )
    return parser


def configure_housing_axis(args: argparse.Namespace) -> None:
    """Resolve config before planning output paths, including dry runs."""
    from src.data.config import load_assumptions

    path = args.assumptions_yaml or args.repo_data.parent / "config" / "assumptions.yaml"
    settings = load_assumptions(path) if path.exists() else {}
    enabled = settings.get("building", {}).get("housing_type", {}).get("enabled", False)
    args.housing_type_axis = bool(getattr(args, "housing_type_axis", False) or enabled)
    filename_suffix(args)  # Validate the caller's tag before opening outputs.


def filename_suffix(args: argparse.Namespace) -> str:
    """Always isolate ON files, even without an explicit tag."""
    tag = getattr(args, "tag", "")
    if tag and not re.fullmatch(r"[A-Za-z0-9_.-]+", tag):
        raise ValueError("--tag may contain only letters, digits, _, . and -.")
    return ("_housing_type" if getattr(args, "housing_type_axis", False) else "") + (
        f"_{tag}" if tag else ""
    )


def build_tasks(
    args: argparse.Namespace,
    scenarios: Mapping[str, str],
) -> list[Task]:
    unknown = sorted(set(args.ssps) - set(scenarios))
    if unknown:
        raise ValueError(f"Unknown SSPs: {', '.join(unknown)}")
    return [
        (
            gcm, ssp, country, year,
            args.out_root / args.scenario_label / scenarios[ssp]
            / f"{gcm}_{country}_{year}{filename_suffix(args)}.nc",
        )
        for gcm in args.gcms
        for ssp in args.ssps
        for country in args.countries
        for year in args.years
    ]


def load_inputs(args: argparse.Namespace) -> dict[str, Any]:
    from src.data.building_stock import load_vintage_shares
    from src.data.config import load_assumptions, load_constants
    from src.data.envelope import load_alpha_roof
    from src.data.internal_gains import load_light_app_intensity
    from src.data.urban import load_ssp_drivers

    paths = {
        name: getattr(args, name, None) or args.repo_data / relative
        for name, relative in _DATA_DEFAULTS.items()
    }
    def supplement(name: str) -> Path | None:
        path = paths[name]
        # Missing defaults preserve legacy runs; explicit missing paths fail.
        return path if getattr(args, name, None) is not None or path.exists() else None

    constants_path = (
        args.constants_yaml
        or args.repo_data.parent / "config" / "constants.yaml"
    )
    assumptions_path = (
        args.assumptions_yaml
        or args.repo_data.parent / "config" / "assumptions.yaml"
    )
    constants = load_constants(constants_path)
    roof = constants.setdefault("roof", {})
    alpha_roof = args.alpha_roof
    if alpha_roof is None:
        alpha_roof = roof.get("alpha_roof")
    if alpha_roof is None:
        solar = load_alpha_roof(paths["solar_params_csv"])
        stock = {value for (_, level), value in solar.items() if level == "stock"}
        if len(stock) != 1:
            raise ValueError(
                "CSV stock alpha_roof must agree across regimes; use --alpha-roof."
            )
        alpha_roof = stock.pop()
    if not 0.0 <= alpha_roof <= 1.0:
        raise ValueError("alpha_roof must satisfy 0 <= alpha_roof <= 1.")
    roof["alpha_roof"] = float(alpha_roof)
    assumptions = load_assumptions(assumptions_path)
    if getattr(args, "housing_type_axis", False):
        assumptions.setdefault("building", {}).setdefault("housing_type", {})["enabled"] = True
    return {
        "constants": constants,
        "assumptions": assumptions,
        "drivers": load_ssp_drivers(
            paths["drivers_csv"], iso3=args.countries, ssp=args.ssps,
        ),
        # Floor area is precomputed; urban land and gamma are not used.
        "land": None,
        "gamma": None,
        "shares": load_vintage_shares(
            paths["vintage_shares_csv"], iso3=args.countries,
            supplement_path=supplement("vintage_shares_supplement_csv"),
        ),
        "gains": load_light_app_intensity(
            paths["gains_csv"], iso3=args.countries,
            supplement_path=supplement("gains_supplement_csv"),
            ssp=args.ssps, annual=True,
        ),
        "envelope_paths": tuple(
            paths[name]
            for name in ("u_csv", "n50_csv", "shgc_csv", "n50_default_csv")
        ),
        "geometry_paths": (
            paths["typology_csv"], paths["height_shares_csv"],
        ),
    }


def prepare_country(
    country: str,
    ssp: str,
    years: Sequence[int],
    inputs: dict[str, Any],
    scenario: str | None = None,
    *, c_level_clamps: dict | None = None,
) -> Prepared:
    """Reuse cooling_demand_country's targets, initialization and simulation."""
    import numpy as np

    from src.core.cooling import g_int, g_lat, g_occ, occupant_heat
    from src.data.building_stock import initial_stock
    from src.data.config import lifetime_for, renovation_params
    from src.data.envelope import (
        country_component_ratios,
        envelope_by_vintage,
        latest_code_performance,
        performance_for_state,
    )
    from src.run.cooling import _state_at, housing_stock_options, state_coefficients
    from src.run.stock_dynamic import floor_area_targets

    assumptions = inputs["assumptions"]
    constants = inputs["constants"]
    renovation = assumptions["renovation"]
    step = int(renovation["step_years"])
    if step <= 0 or any((year - 2020) % step for year in years):
        raise ValueError(
            f"Requested years must lie on the stock model's {step}-year "
            "steps from 2020."
        )
    model_years = list(range(2020, max(years) + 1, step))

    def select(frame: Any) -> Any:
        return frame.loc[
            frame["iso3"].eq(country) & frame["ssp"].eq(ssp)
        ].copy()

    drivers = select(inputs["drivers"])
    targets = floor_area_targets(drivers, None, None, model_years)
    shares = inputs["shares"].loc[inputs["shares"]["iso3"].eq(country)]
    initial = initial_stock(shares, targets[2020])
    engine_scenario = scenario
    from src.run.scenario import engine_base
    rate_scenario = (renovation["scenario_params"][engine_base(scenario)] if scenario is not None
                     else renovation["default_scenario"])
    rr, alpha_max = renovation_params(assumptions, rate_scenario, country)
    lifetime = lifetime_for(assumptions, country)

    envelope_country = inputs.get("envelope_proxies", {}).get(country, country)
    vintage_table = envelope_by_vintage(
        *inputs["envelope_paths"], iso3=envelope_country,
    ).assign(iso3=country)
    latest = latest_code_performance(
        *inputs["envelope_paths"], iso3=envelope_country,
    ).assign(iso3=country)
    stock_options = housing_stock_options(
        assumptions, inputs["geometry_paths"][1], country,
    ) if assumptions.get("building", {}).get("housing_type", {}).get("enabled") else {}
    engine = None
    if engine_scenario is not None:
        from src.run.scenario import make_engine
        if not stock_options:
            raise ValueError("Scenario engine requires the housing-type axis.")
        own_latest = latest
        if envelope_country != country:
            # The borrowed stock row is not evidence of this country's practice.
            own_latest = latest_code_performance(*inputs["envelope_paths"])
            own_latest = own_latest.loc[own_latest.iso3.eq(country)]
        engine = make_engine(country, engine_scenario, inputs["scenario_data"],
                                vintage_table, latest, latest_country_table=own_latest)
        stock_options["scenario_engine"] = engine
    geometry = country_component_ratios(
        *inputs["geometry_paths"],
        wwr_by_class=constants["building"]["wwr_by_class"],
        height="Gross",
        iso3=country, by_type=bool(stock_options),
    )
    geometry = geometry.set_index("housing_type") if stock_options else geometry.iloc[0]

    gains = select(inputs["gains"])
    if gains["year"].duplicated().any():
        raise ValueError(f"Duplicate internal gains for {country}/{ssp}.")
    gains = gains.set_index("year").reindex(list(years))
    if gains[["g_light", "g_app"]].isna().any().any():
        raise ValueError(f"Missing internal gains for {country}/{ssp}.")
    population = drivers.set_index("year")["pop"]
    cooling = constants["cooling"]
    sensible_w, latent_w = occupant_heat(cooling)

    prepared: Prepared = {}
    for year in sorted(years):
        pop = float(population.loc[year])
        if not np.isfinite(pop) or pop <= 0.0:
            raise ValueError(f"Invalid population for {country}/{ssp}/{year}.")
        internal = g_int(
            g_occ(sensible_w, targets[year] / pop),
            float(gains.loc[year, "g_light"]),
            float(gains.loc[year, "g_app"]),
        )
        stock = _state_at(
            initial, targets, year, lifetime, rr, alpha_max, assumptions,
            **stock_options,
        )
        states: list[State] = []
        if engine is not None:
            from src.run.cooling import aggregate_performance_areas
            stock = aggregate_performance_areas(stock)
        for cell, area in sorted(stock.items()):
            vintage, renovation_vintage = cell[:2]
            ht = cell[0] if engine is not None else cell[2] if stock_options else None
            if area <= 0.0 or (engine is None and area < 1e6):
                continue
            performance = (engine.registry.performance(cell[1]) if engine is not None
                           else performance_for_state(
                               vintage_table, latest, country, vintage, renovation_vintage, ht=ht))
            coefficients = state_coefficients(
                performance, geometry.loc[ht] if ht else geometry, constants,
            )
            coefficients["g_lat"] = g_lat(latent_w, targets[year] / pop)
            states.append((
                "|".join(cell), float(area), coefficients,
            ))
        prepared[year] = (float(internal), states)
    if engine is not None and c_level_clamps is not None:
        c_level_clamps[country] = engine.c_level_clamps
    return prepared


def effective_coefficients(
    coefficients: Mapping[str, float],
    constants: dict,
    rho: Any = None,
) -> tuple[Any, Any]:
    """Return the state H and latent coefficient, preserving spatial density."""
    if rho is None:
        return coefficients["h"], coefficients["lam"]
    air = constants["air"]
    building = constants["building"]
    flow = rho * coefficients["ach"] * building["h_ceil"] / 3600.0
    return coefficients["h_tr"] + flow * air["cp"], flow * air["h_fg"]


def calculate_output(
    ds: Any,
    states: list[State],
    internal: float,
    constants: dict,
    rho: Any = None,
) -> Any:
    """Evaluate states and attach actual coefficients plus scalar summaries."""
    import numpy as np
    import xarray as xr

    from src.core.cooling import indoor_humidity
    from src.run.cooling import grid_monthly_vdd

    cooling = constants["cooling"]
    t_sp = float(cooling["t_sp"])
    w_in = indoor_humidity(cooling)
    parts = []

    for label, area, coefficients in states:
        h_value, lam_value = effective_coefficients(
            coefficients, constants, rho,
        )

        part = grid_monthly_vdd(
            ds,
            coefficients["alpha_sol"],
            internal,
            h_value,
            lam_value,
            w_in,
            t_sp,
            q_lw=coefficients.get("q_lw", 0.0),
            g_lat=coefficients.get("g_lat", 0.0),
        ).expand_dims(state=[label]).compute()
        lam_mean = (
            float(lam_value.mean(skipna=True).item())
            if isinstance(lam_value, xr.DataArray)
            else float(lam_value)
        )
        part = part.assign_coords(
            area_m2=("state", [area]),
            h_tr=("state", [coefficients["h_tr"]]),
            lam=("state", [lam_mean]),
            alpha_sol=("state", [coefficients["alpha_sol"]]),
            q_lw=("state", [coefficients.get("q_lw", 0.0)]),
            g_lat=("state", [coefficients.get("g_lat", 0.0)]),
        )
        if isinstance(h_value, xr.DataArray):
            part = part.assign_coords(
                h=h_value.expand_dims(state=[label]),
                lam_grid=lam_value.expand_dims(state=[label]),
            )
        else:
            part = part.assign_coords(h=("state", [float(h_value)]))
        parts.append(part)

    if parts:
        result = xr.concat(
            parts, dim="state", data_vars="all", coords="minimal",
            compat="equals", join="exact",
        )
    else:
        # Still produce the requested file if the threshold removes all states.
        result = grid_monthly_vdd(
            ds, 0.0, 0.0, 1.0, 0.0, w_in, t_sp,
        ).expand_dims(state=np.asarray([], dtype=str))
        result = result.assign_coords({
            name: ("state", np.empty(0, dtype=float))
            for name in ("area_m2", "h_tr", "h", "lam", "alpha_sol", "q_lw", "g_lat")
        })

    for name, units in (
        ("area_m2", "m2"),
        ("h_tr", "W/K per m2 floor"),
        ("h", "W/K per m2 floor"),
        ("lam", "W/(kg/kg) per m2 floor"),
        ("alpha_sol", "1"),
        ("q_lw", "W/m2 floor"),
        ("g_lat", "W/m2 floor"),
    ):
        result[name].attrs["units"] = units
    if "lam_grid" in result.coords:
        result.lam_grid.attrs["units"] = "W/(kg/kg) per m2 floor"
    result.lam.attrs["description"] = (
        "Unweighted mean over finite bbox cells when density is spatial; "
        "otherwise the scalar state coefficient."
    )
    result.attrs.update(
        g_int=float(internal),
        t_sp=t_sp,
        w_in=float(w_in),
        minimum_state_area_m2=1e6,
        spatial_selection="Country bounding box padded by 0.5 degrees",
        rho_mode="spatial" if rho is not None else "constant",
    )
    return result


def write_output(ds: Any, path: Path) -> None:
    """Compress numeric arrays and publish only a fully written NetCDF."""
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    encoding = {
        name: {"zlib": True, "complevel": 4}
        for name, variable in ds.variables.items()
        if variable.ndim > 0 and np.issubdtype(variable.dtype, np.number)
    }
    try:
        ds.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_tasks(
    args: argparse.Namespace,
    tasks: Sequence[Task],
    scenarios: Mapping[str, str],
) -> None:
    import xarray as xr

    from src.data.air_density import load_rho
    from src.data.climate import load_climate
    from src.util.boundaries import load_country_boundaries

    inputs = load_inputs(args)
    boundaries = load_country_boundaries(args.gpkg, iso3=args.countries)
    prepared: dict[tuple[str, str], Prepared] = {}

    with ExitStack() as resources:
        rho = None
        if args.rho_nc is not None:
            rho = load_rho(args.rho_nc)
            resources.callback(rho.close)

        for gcm, ssp, country, year, path in tasks:
            if path.exists() and not args.overwrite:
                print(f"SKIP {path}")
                continue
            key = (ssp, country)
            if key not in prepared:
                prepared[key] = prepare_country(
                    country, ssp, args.years, inputs,
                )
            internal, states = prepared[key][year]

            with ExitStack() as climate_resources:
                sources = []
                for variable in ("tas", "huss", "rsds"):
                    source = load_climate(
                        args.climate_root,
                        gcm,
                        scenarios[ssp],
                        variable,
                        years=(year, year),
                        iso3=[country],
                        boundaries=boundaries,
                        chunks={"time": 366},
                    )
                    climate_resources.callback(source.close)
                    sources.append(source[[variable]])
                climate = xr.merge(
                    sources, join="exact", compat="equals",
                    combine_attrs="drop",
                )
                if any(
                    climate.sizes[axis] == 0 for axis in ("time", "lat", "lon")
                ):
                    raise ValueError(f"Empty climate selection for {path}")

                # One country/year is reused across all of its stock states.
                climate.load()
                rho_country = None
                if rho is not None:
                    # Tolerance accommodates coordinate rounding only.
                    # Missing or differently spaced cells fail rather than shift.
                    rho_country = rho.sel(
                        lat=climate.lat,
                        lon=climate.lon,
                        method="nearest",
                        tolerance=1e-6,
                    ).assign_coords(
                        lat=climate.lat, lon=climate.lon,
                    ).transpose("lat", "lon").load()

                result = calculate_output(
                    climate, states, internal,
                    inputs["constants"], rho=rho_country,
                )
                result.attrs.update(
                    iso3=country,
                    ssp=ssp,
                    gcm=gcm,
                    climate_scenario=scenarios[ssp],
                    stock_year=year,
                    scenario_label=args.scenario_label,
                    renovation_scenario=inputs["assumptions"]["renovation"][
                        "default_scenario"
                    ],
                )
                if inputs["assumptions"].get("building", {}).get("housing_type", {}).get("enabled"):
                    result.attrs["housing_type_axis"] = 1
                write_output(result, path)
                print(f"WROTE {path} ({len(states)} states)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Support direct execution without changing sys.path at import time.
    repo = str(Path(__file__).resolve().parents[1])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.run.cooling import SSP_CLIMATE

    try:
        configure_housing_axis(args)
        tasks = build_tasks(args, SSP_CLIMATE)
    except ValueError as exc:
        parser.error(str(exc))

    skipped = sum(path.exists() and not args.overwrite for *_, path in tasks)
    if args.dry_run:
        for gcm, ssp, country, year, path in tasks:
            action = "SKIP" if path.exists() and not args.overwrite else "WRITE"
            print(f"{action} {path} [{gcm}, {ssp}, {country}, {year}]")
        print(
            f"Total: {len(tasks)}; to produce: {len(tasks) - skipped}; "
            f"existing skipped: {skipped}"
        )
        return 0

    pending = [
        task for task in tasks if args.overwrite or not task[-1].exists()
    ]
    print(f"Tasks to produce: {len(pending)}; existing skipped: {skipped}")
    if pending:
        run_tasks(args, pending, SSP_CLIMATE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
