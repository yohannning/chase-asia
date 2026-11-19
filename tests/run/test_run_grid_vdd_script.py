"""The batch script must be import-safe and expose its parser."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_grid_runner_import_and_parser() -> None:
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_grid_vdd.py"
    spec = importlib.util.spec_from_file_location("grid_vdd_script_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    parser = module.build_parser()
    assert "--out-root" in parser.format_help()
    args = parser.parse_args([
        "--out-root", "outputs",
        "--climate-root", "climate",
        "--gpkg", "countries.gpkg",
        "--dry-run",
    ])
    assert args.out_root == Path("outputs")
    assert args.repo_data == Path("data")
    assert args.years == list(range(2020, 2101, 5))
    assert len(args.gcms) == 5
    assert args.ssps == ["SSP1", "SSP2", "SSP3", "SSP5"]
    assert len(args.countries) == 9
    assert args.dry_run
    assert not args.overwrite


import numpy as np
import pytest
import xarray as xr

from scripts import run_baseline_grid, run_grid_vdd


@pytest.mark.parametrize(
    ("module", "label"),
    [(run_grid_vdd, "S1")],
)
def test_scenario_parsers_and_paths(module, label) -> None:
    args = module.build_parser().parse_args([
        "--out-root", "outputs", "--climate-root", "climate",
        "--gpkg", "countries.gpkg", "--gcms", "gfdl-esm4",
        "--ssps", "SSP2", "--countries", "KOR",
    ])
    assert args.scenario_label == label
    assert args.years == list(range(2020, 2101, 5))
    assert args.repo_data == Path("data")
    assert args.rho_nc is None
    assert not args.overwrite
    tasks = module.build_tasks(args, {"SSP2": "ssp245"})
    filename = "gfdl-esm4_KOR_2020.nc" if label == "S1" else "gfdl-esm4_KOR.nc"
    assert tasks[0][-1] == Path("outputs") / label / "ssp245" / filename
    assert len(tasks) == (17 if label == "S1" else 1)

    if label == "S1":
        args.scenario_label = "S4"
        assert module.build_tasks(args, {"SSP2": "ssp245"})[0][-1] == (
            Path("outputs/S4/ssp245/gfdl-esm4_KOR_2020.nc")
        )


def _frozen_states():
    return [
        ("old", 1e6, {
            "h": 4.0, "lam": 10.0, "h_tr": 2.0,
            "ach": 0.5, "alpha_sol": 0.1,
        }),
        ("new", 3e6, {
            "h": 8.0, "lam": 30.0, "h_tr": 6.0,
            "ach": 1.5, "alpha_sol": 0.3,
        }),
    ]


def test_frozen_coefficients_area_weighted() -> None:
    frozen = run_baseline_grid.frozen_coefficients(
        _frozen_states(), 7.0, {},
    )
    assert frozen == pytest.approx({
        "h": 7.0, "lam": 25.0, "alpha_sol": 0.25, "g_int": 7.0,
        "q_lw": 0.0, "g_lat": 0.0,
    })


def test_frozen_coefficients_spatial_density() -> None:
    rho = xr.DataArray(
        [[1.0, 1.2], [0.9, np.nan]], dims=("lat", "lon"),
        coords={"lat": [1.0, 0.5], "lon": [100.0, 100.5]},
    )
    constants = {
        "air": {"cp": 1005.0, "h_fg": 2450000.0},
        "building": {"h_ceil": 2.8},
    }
    frozen = run_baseline_grid.frozen_coefficients(
        _frozen_states(), 7.0, constants, rho,
    )
    # Mean h_tr = 5; mean ACH = 1.25. Scalar h/lam must be replaced.
    expected_flow = rho * 1.25 * 2.8 / 3600.0
    xr.testing.assert_allclose(frozen["h"], 5.0 + expected_flow * 1005.0)
    xr.testing.assert_allclose(frozen["lam"], expected_flow * 2450000.0)
    assert frozen["h"].dims == ("lat", "lon")
    assert frozen["lam"].dims == ("lat", "lon")
    assert np.isnan(frozen["h"].isel(lat=1, lon=1).item())
    assert frozen["alpha_sol"] == pytest.approx(0.25)
    assert frozen["g_int"] == 7.0


def test_frozen_coefficients_empty_stock() -> None:
    with pytest.raises(ValueError, match="stock areas"):
        run_baseline_grid.frozen_coefficients([], 7.0, {})




def test_baseline_asia_parser_and_groups() -> None:
    args = run_baseline_grid.build_parser().parse_args([
        "--out-root", "outputs", "--climate-root", "climate",
        "--gpkg", "countries.gpkg", "--dry-run",
    ])
    assert args.years == list(range(2020, 2101, 5))
    assert len(args.gcms) == 5
    assert args.ssps == ["SSP1", "SSP2", "SSP3", "SSP5"]
    assert args.countries == list(run_baseline_grid.DOMAIN_COUNTRIES)
    assert args.rho_nc is None
    assert args.dry_run and not args.overwrite
    scenarios = {
        "SSP1": "ssp126", "SSP2": "ssp245",
        "SSP3": "ssp370", "SSP5": "ssp585",
    }
    tasks = run_baseline_grid.build_tasks(args, scenarios)
    assert len(tasks) == len(args.ssps) * len(args.gcms) == 20
    for gcm, ssp, paths in tasks:
        assert set(paths) == set(run_baseline_grid.VARIABLE_UNITS)
        assert len(paths) == 8
        for variable, path in paths.items():
            assert path == (
                Path("outputs/baseline") / scenarios[ssp]
                / f"{variable}_Baseline_{scenarios[ssp]}_{gcm}.nc"
            )


def test_baseline_parameter_mosaic() -> None:
    mask = xr.DataArray(
        [[1, 1, 0], [2, 2, 3]], dims=("lat", "lon"),
        coords={"lat": [1.0, 0.5], "lon": [100.0, 100.5, 101.0]},
        attrs={"iso3_order": ["AAA", "BBB", "CCC"]},
    )
    rho = xr.DataArray(
        [[1.0, 1.2, 1.1], [0.9, 1.3, 1.0]],
        dims=mask.dims, coords=mask.coords,
    )
    constants = {
        "air": {"cp": 1005.0, "h_fg": 2450000.0},
        "building": {"h_ceil": 2.8},
    }
    fields = run_baseline_grid.build_parameter_mosaic(
        mask,
        {"AAA": (7.0, _frozen_states()), "BBB": (9.0, [_frozen_states()[0]])},
        constants, rho,
    )
    for country_id, htr, ach, solar, internal in (
        (1, 5.0, 1.25, 0.25, 7.0),
        (2, 2.0, 0.5, 0.1, 9.0),
    ):
        cells = mask.values == country_id
        flow = rho.values[cells] * ach * 2.8 / 3600
        np.testing.assert_allclose(
            fields.H_field.values[cells], htr + flow * 1005,
        )
        np.testing.assert_allclose(
            fields.LAM_field.values[cells], flow * 2450000,
        )
        np.testing.assert_allclose(fields.ALPHA_field.values[cells], solar)
        np.testing.assert_allclose(fields.GINT_field.values[cells], internal)
    for field in fields.data_vars.values():
        assert field.dims == ("lat", "lon")
        assert np.isnan(field.values[(mask.values == 0) | (mask.values == 3)]).all()


def test_baseline_derived_variable_arithmetic() -> None:
    coords = {
        "month_index": [202001, 202002],
        "lat": [1.0],
        "lon": [100.0, 100.5],
    }
    hum = xr.DataArray(
        [[[10.0, 8.0]], [[20.0, 16.0]]],
        dims=("month_index", "lat", "lon"), coords=coords,
    )
    monthly = xr.Dataset({
        "vdd_hum": hum,
        "vdd_dry": hum * 0.5,
        "dw_on": hum * 0.001,
        "days_hum": (hum * 0.0 + 30).astype("int64"),
        "days_dry": (hum * 0.0 + 28).astype("int64"),
    })
    template = hum.isel(month_index=0, drop=True)
    fields = xr.Dataset({
        "H_field": xr.full_like(template, 2.0),
        "LAM_field": xr.full_like(template, 3000.0),
        "ALPHA_field": xr.full_like(template, 0.2),
        "GINT_field": xr.full_like(template, 7.0),
    }).where(template.lon == 100.0)
    result = run_baseline_grid.derive_variables(monthly, fields, 0.024)
    assert set(result.data_vars) == set(run_baseline_grid.VARIABLE_UNITS)
    np.testing.assert_allclose(
        result.Qcooling.sel(lon=100.0).values.ravel(), [0.48, 0.96],
    )
    np.testing.assert_allclose(
        result.Qlatent.sel(lon=100.0).values.ravel(), [0.24, 0.48],
    )
    xr.testing.assert_allclose(
        result.Qsensible, result.Qcooling - result.Qlatent,
    )
    np.testing.assert_allclose(
        result.Qsensible.sel(lon=100.0).values.ravel(), [0.24, 0.48],
    )
    for name, units in run_baseline_grid.VARIABLE_UNITS.items():
        assert result[name].dims == ("month_index", "lat", "lon")
        assert result[name].attrs["units"] == units
        assert result[name].sel(lon=100.5).isnull().all().item()




from scripts import run_scenarios_grid


def _scenario_args():
    return [
        "--out-root", "outputs",
        "--climate-root", "climate",
        "--gpkg", "countries.gpkg",
    ]


def _scenario_month_batch(indices, values):
    indices = np.asarray(indices, dtype=np.int64)
    values = np.asarray(values, dtype=float).reshape(-1, 1, 1)
    return xr.Dataset(
        {
            name: (
                ("month_index", "lat", "lon"), values.copy(),
                {"units": units},
            )
            for name, units in run_scenarios_grid.VARIABLE_UNITS.items()
        },
        coords={
            "month_index": indices,
            "year": ("month_index", indices // 100),
            "month": ("month_index", indices % 100),
            "lat": [1.0],
            "lon": [100.0],
        },
        attrs={"scenario": "Baseline"},
    )


def test_unified_scenario_parser_and_paths():
    parser = run_scenarios_grid.build_parser()
    args = parser.parse_args(_scenario_args() + ["--dry-run"])
    assert args.out_root == Path("outputs")
    assert args.repo_data == Path("data")
    assert args.scenarios == ["Baseline", "S1"]
    assert args.years == list(range(2020, 2101, 5))
    assert len(args.gcms) == 5
    assert args.ssps == ["SSP1", "SSP2", "SSP3", "SSP5"]
    assert args.countries == list(run_baseline_grid.DOMAIN_COUNTRIES)
    assert args.rho_nc is None
    assert args.dry_run
    assert not args.overwrite
    assert run_scenarios_grid.output_path(
        args, "Baseline", "ssp126", "gfdl-esm4",
    ) == Path("outputs/baseline/ssp126/Baseline_ssp126_gfdl-esm4.nc")
    assert run_scenarios_grid.output_path(
        args, "S1", "ssp245", "gfdl-esm4",
    ) == Path("outputs/S1/ssp245/S1_ssp245_gfdl-esm4.nc")


def test_unified_existing_years(tmp_path):
    path = tmp_path / "checkpoint.nc"
    assert run_scenarios_grid.existing_years(path) == set()

    batch = _scenario_month_batch([202001, 202002, 202501], [1, 2, 3])
    batch.to_netcdf(path)
    assert run_scenarios_grid.existing_years(path) == {2020, 2025}

    batch.drop_vars("year").to_netcdf(path, mode="w")
    assert run_scenarios_grid.existing_years(path) == set()

    path.write_bytes(b"interrupted or invalid NetCDF")
    assert run_scenarios_grid.existing_years(path) == set()


def test_unified_atomic_merge_sorted_and_deduplicated(tmp_path):
    path = tmp_path / "nested" / "checkpoint.nc"
    first = _scenario_month_batch([202002, 202001], [2, 1])
    second = _scenario_month_batch(
        [202501, 202002, 202003], [5, 20, 3],
    )
    run_scenarios_grid.atomic_merge(path, first)
    run_scenarios_grid.atomic_merge(path, second)

    with xr.open_dataset(path) as result:
        assert set(result.data_vars) == set(
            run_scenarios_grid.VARIABLE_UNITS
        )
        assert result.month_index.values.tolist() == [
            202001, 202002, 202003, 202501,
        ]
        assert result.get_index("month_index").is_unique
        assert result.year.values.tolist() == [2020, 2020, 2020, 2025]
        assert result.month.values.tolist() == [1, 2, 3, 1]
        for name in run_scenarios_grid.VARIABLE_UNITS:
            np.testing.assert_allclose(
                result[name].values.ravel(), [1, 20, 3, 5],
            )
            assert result[name].dims == ("month_index", "lat", "lon")
    assert not path.with_name(path.name + ".tmp").exists()


def test_unified_atomic_merge_failure_preserves_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.nc"
    first = _scenario_month_batch([202001], [1])
    second = _scenario_month_batch([202501], [5])
    run_scenarios_grid.atomic_merge(path, first)
    original = path.read_bytes()

    def interrupted_write(self, target, *args, **kwargs):
        Path(target).write_bytes(b"incomplete temporary file")
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(xr.Dataset, "to_netcdf", interrupted_write)
    with pytest.raises(OSError, match="simulated interrupted write"):
        run_scenarios_grid.atomic_merge(path, second)
    assert path.read_bytes() == original
    assert run_scenarios_grid.existing_years(path) == {2020}
    assert not path.with_name(path.name + ".tmp").exists()


def test_unified_overwrite_only_resets_first_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.nc"
    run_scenarios_grid.atomic_merge(
        path, _scenario_month_batch([202001, 202501], [1, 5]),
    )
    run_scenarios_grid.atomic_merge(
        path, _scenario_month_batch([202001], [10]), overwrite=True,
    )
    assert run_scenarios_grid.existing_years(path) == {2020}
    run_scenarios_grid.atomic_merge(
        path, _scenario_month_batch([202501], [50]),
    )
    with xr.open_dataset(path) as result:
        np.testing.assert_allclose(
            result.Qcooling.values.ravel(), [10, 50],
        )


@pytest.mark.parametrize("scenario", ["S2", "S3", "S4"])
def test_unified_engine_scenario_reaches_planner(scenario, monkeypatch):
    calls = []
    monkeypatch.setattr(run_scenarios_grid, "plan_runs", lambda args, mapping: calls.append(args) or [])
    assert run_scenarios_grid.main(
        _scenario_args() + ["--scenarios", scenario, "--tag", "engine", "--dry-run"]
    ) == 0
    assert calls[0].scenarios == [scenario]


@pytest.mark.parametrize("scenario,year", [("Baseline", 2020), ("S1", 2030)])
@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize("roof_enabled", [False, True])
def test_property_first_country_preparation(
    monkeypatch, spatial, scenario, year, roof_enabled,
):
    import pandas as pd
    from src.data import building_stock, config, envelope
    from src.run import cooling, stock_dynamic

    constants = {
        "air": {"rho": 1.15, "cp": 1005.0, "h_fg": 2450000.0},
        "building": {"h_ceil": 2.8, "n_div": 30.0, "wwr_by_class": {}},
        "cooling": {"f_ori": 0.5, "q_person_sens": 70.0},
    }
    if roof_enabled:
        constants["roof"] = {"r_se": 0.04, "eps_dr": 63.0, "alpha_roof": 0.7}
    geometry = {"r_wall": 0.8, "r_win": 0.2, "r_roof_floor": 0.5}
    raw = [
        dict(u_walls=2.0, u_roof=3.0, u_floor=4.0, u_windows=5.0,
             n50=30.0, shgc=0.8, f_shade=0.2),
        dict(u_walls=0.4, u_roof=0.6, u_floor=0.8, u_windows=1.0,
             n50=6.0, shgc=0.2, f_shade=0.8),
    ]
    table = pd.DataFrame([
        dict(iso3="AAA", vintage="old", u_envelope=0.0, assumption_flag=0, **raw[0]),
        dict(iso3="AAA", vintage="new", u_envelope=0.0, assumption_flag=0, **raw[1]),
    ])
    frame = pd.DataFrame({"iso3": ["AAA"], "ssp": ["SSP2"], "year": [2020]})
    inputs = {
        "constants": constants,
        "assumptions": {"renovation": {
            "default_scenario": "Baseline", "step_years": 5,
        }},
        "drivers": frame, "land": frame, "shares": frame,
        "gamma": pd.Series({"AAA": 1.0}),
        "envelope_paths": (), "geometry_paths": (),
    }

    def targets(drivers, land, gamma, years):
        assert list(years) == list(range(2020, year + 1, 5))
        return {value: 4e6 for value in years}

    def stock_at(initial, targets, requested_year, *args):
        assert requested_year == year
        assert sorted(targets) == list(range(2020, year + 1, 5))
        return {
            ("old", "original"): 1e6, ("new", "original"): 3e6,
        }

    monkeypatch.setattr(stock_dynamic, "floor_area_targets", targets)
    monkeypatch.setattr(building_stock, "initial_stock",
                        lambda *a, **k: {"old": 1e6, "new": 3e6})
    monkeypatch.setattr(config, "renovation_params", lambda *a: (0.0, 0.0))
    monkeypatch.setattr(config, "lifetime_for", lambda *a: 50.0)
    monkeypatch.setattr(cooling, "_state_at", stock_at)
    monkeypatch.setattr(envelope, "envelope_by_vintage", lambda *a, **k: table)
    monkeypatch.setattr(envelope, "latest_code_performance", lambda *a, **k: table)
    monkeypatch.setattr(envelope, "country_component_ratios",
                        lambda *a, **k: pd.DataFrame([geometry]))
    def internal_gains(country, ssp, years, values):
        assert (country, ssp, list(years)) == ("AAA", "SSP2", [year])
        return {year: 7.0}

    monkeypatch.setattr(
        run_baseline_grid, "country_internal_gains", internal_gains,
    )

    original = cooling.state_coefficients
    calls = []

    def record(performance, ratios, values):
        calls.append(dict(performance))
        return original(performance, ratios, values)

    monkeypatch.setattr(cooling, "state_coefficients", record)
    averaged = dict(
        u_walls=0.8, u_roof=1.2, u_floor=1.6, u_windows=2.0,
        n50=12.0, shgc=0.35, f_shade=0.65,
    )
    expected = original(averaged, geometry, constants)
    rho = xr.DataArray(
        [[0.9, 1.3, np.nan]], dims=("lat", "lon"),
        coords={"lat": [1.0], "lon": [100.0, 100.5, 101.0]},
    ) if spatial else None
    expected_h, expected_lam = run_grid_vdd.effective_coefficients(
        expected, constants, rho,
    )

    if scenario == "Baseline":
        internal, states = run_baseline_grid.prepare_frozen_country(
            "AAA", "SSP2", inputs,
        )
        assert len(states) == 1 and states[0][1] == 4e6
        assert states[0][2] == pytest.approx(expected)
        actual = run_baseline_grid.frozen_coefficients(
            states, internal, constants, rho,
        )
    else:
        internal, states = run_baseline_grid.prepare_property_mean_country(
            "AAA", "SSP2", year, inputs,
        )
        actual = run_baseline_grid.frozen_coefficients(states, internal, constants, rho)

    assert len(calls) == 1
    assert calls[0] == pytest.approx(averaged)
    np.testing.assert_allclose(actual["h"], expected_h)
    np.testing.assert_allclose(actual["lam"], expected_lam)
    np.testing.assert_allclose(actual["g_int"], 7.0)
    roof_solar = 0.0168 if roof_enabled else 0.0
    np.testing.assert_allclose(actual["alpha_sol"], 0.02275 + roof_solar)
    np.testing.assert_allclose(actual["q_lw"], 1.512 if roof_enabled else 0.0)
    derived_average = (
        0.25 * original(raw[0], geometry, constants)["alpha_sol"]
        + 0.75 * original(raw[1], geometry, constants)["alpha_sol"]
    )
    assert derived_average == pytest.approx(0.016 + roof_solar)
    assert not np.allclose(actual["alpha_sol"], derived_average)


def test_baseline_yearly_gains_share_frozen_envelope(monkeypatch):
    import pandas as pd
    from src.run import stock_dynamic

    years = [2020, 2030]
    drivers = pd.DataFrame({
        "iso3": ["AAA", "AAA"], "ssp": ["SSP2", "SSP2"],
        "year": years, "pop": [100.0, 200.0],
    })
    inputs = {
        "constants": {"cooling": {"q_person_sens": 70.0}},
        "assumptions": {"renovation": {
            "step_years": 5, "default_scenario": "Baseline",
        }},
        "drivers": drivers, "land": drivers,
        "gamma": pd.Series({"AAA": 1.0}),
        "gains": drivers.assign(g_light=[1.0, 2.0], g_app=[2.0, 4.0]),
    }
    monkeypatch.setattr(
        stock_dynamic, "floor_area_targets",
        lambda *a, **k: {2020: 2000.0, 2030: 8000.0},
    )
    mask = xr.DataArray(
        [[1, 0, 2]], dims=("lat", "lon"),
        coords={"lat": [1.0], "lon": [100.0, 100.5, 101.0]},
        attrs={"iso3_order": ["AAA", "BBB"]},
    )
    prepared = {"AAA": (6.5, [_frozen_states()[0]])}
    direct = run_baseline_grid.build_baseline_fields(
        mask, prepared, "SSP2", years, inputs,
    )
    monkeypatch.setattr(
        run_baseline_grid, "prepare_frozen_inputs",
        lambda *a: (inputs, {"SSP2": prepared}, {"SSP2": {}}, {}),
    )
    args = run_scenarios_grid.build_parser().parse_args(
        _scenario_args() + ["--scenarios", "Baseline", "--years", "2020,2030"]
    )
    fields, _, _ = run_scenarios_grid.prepare_fields(
        args, "SSP2", ["AAA"], mask, None,
    )
    for provider in (
        direct, {year: fields[("Baseline", year)] for year in years},
    ):
        first, second = provider[2020], provider[2030]
        assert first is not second
        assert first.GINT_field.values[0, 0] == pytest.approx(70 / 20 + 1 + 2)
        assert second.GINT_field.values[0, 0] == pytest.approx(70 / 40 + 2 + 4)
        assert first.GINT_field.data is not second.GINT_field.data
        for name in ("H_field", "LAM_field", "ALPHA_field"):
            xr.testing.assert_identical(first[name], second[name])
            assert first[name].data is second[name].data
            assert first[name].attrs["stock_year"] == 2020
        for year in years:
            assert provider[year].GINT_field.attrs["year"] == year
            assert "stock_year" not in provider[year].GINT_field.attrs
            for variable in provider[year].data_vars.values():
                assert np.isnan(variable.values[0, 1:]).all()
