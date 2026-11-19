"""Housing axis compatibility, geometry exceptions and nonlinear aggregation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from scripts import run_baseline_grid as baseline
from scripts import run_grid_vdd as shared
from scripts import run_scenarios_grid as scenarios
from src.data.envelope import country_component_ratios, housing_type_shares
from src.run.cooling import state_coefficients
from src.run.stock_dynamic import simulate_stock

ROOT = Path(__file__).resolve().parents[2]
GEOMETRY = ROOT / "data/raw/envelope/asia_country_typology_ratios.csv"
FOONG = ROOT / "data/raw/envelope/foong_et_al_2025_gfa.csv"
WWR = {"low": 0.25, "mid": 0.30, "high": 0.40}


def test_v1_geometry_recombines_and_v3_default_is_exact():
    old = country_component_ratios(GEOMETRY, FOONG, WWR)
    pd.testing.assert_frame_equal(
        old, country_component_ratios(GEOMETRY, FOONG, WWR, by_type=False),
        check_exact=True,
    )
    typed = country_component_ratios(GEOMETRY, FOONG, WWR, by_type=True)
    for row in old.itertuples():
        group = typed.loc[typed.iso3.eq(row.iso3)]
        shares = housing_type_shares(FOONG, row.iso3)
        assert dict(zip(group.housing_type, group.type_share)) == shares
        for name in ("r_wall", "r_win", "r_roof_floor", "wall_ratio"):
            assert np.dot(group[name], group.type_share) == pytest.approx(
                getattr(row, name), abs=1e-12, rel=0,
            )


@pytest.mark.parametrize("iso3", ["BTN", "LAO", "TLS", "MDV"])
def test_v5_missing_typologies(iso3):
    typed = country_component_ratios(
        GEOMETRY, FOONG, WWR, iso3=iso3, by_type=True,
    ).set_index("housing_type")
    raw = pd.read_csv(GEOMETRY)
    name = "low-rise" if iso3 == "MDV" else "mid-rise"
    row = raw.loc[raw.country.eq(iso3) & raw.typology.eq(name)].iloc[0]
    wwr = WWR["low" if iso3 == "MDV" else "mid"]
    assert typed.loc["multi", "r_wall"] == pytest.approx((1 - wwr) * row.wall_ratio)
    assert typed.loc["multi", "r_win"] == pytest.approx(wwr * row.wall_ratio)
    assert typed.loc["multi", "r_roof_floor"] == pytest.approx(1 / row.floor_ratio)
    assert typed.loc["multi", "assumption_flag"] == 1


def test_stock_off_identity_and_type_preserving_transitions():
    args = dict(initial_f={"1980s": 4e7, "2010s": 6e7},
                targets={2020: 1e8, 2025: 1.1e8, 2030: 1.3e8},
                lifetime=30, rr_annual=0.02, alpha_max=0.5, baseline=False)
    old = simulate_stock(**args)
    assert old == simulate_stock(**args, type_shares=None)
    shares = {"single": 0.3, "multi": 0.7}
    rows, state = simulate_stock(**args, type_shares=shares)
    for actual, expected in zip(rows, old[0]):
        assert actual == pytest.approx(expected)
    for cell, area in old[1].items():
        for ht, share in shares.items():
            assert state[(*cell, ht)] == pytest.approx(area * share)
    _, changed = simulate_stock(**args, type_shares=shares,
                               new_build_shares={"single": 0, "multi": 1})
    assert all(cell[2] == "multi" for cell in changed if cell[0] == "2020s" or cell[0] == "2030s")
    assert any(cell[2] == "single" and cell[1] != "original" for cell in changed)


@pytest.mark.parametrize("shares", [{"single": 1}, {"single": -1, "multi": 2},
                                     {"single": 0.2, "multi": 0.2},
                                     {"single": np.nan, "multi": 1}])
def test_invalid_type_shares(shares):
    with pytest.raises(ValueError, match="Housing shares"):
        simulate_stock({"2010s": 1}, {2020: 1}, 30, 0, 0, True, type_shares=shares)


@pytest.fixture
def prepared_inputs(monkeypatch):
    from src.data import building_stock, config, envelope
    from src.run import cooling, stock_dynamic

    constants = {
        "air": {"rho": 1.15, "cp": 1005., "h_fg": 2450000.},
        "building": {"h_ceil": 2.8, "n_div": 30., "wwr_by_class": WWR},
        "cooling": {"f_ori": 0.5, "q_person_sens": 70., "t_sp": 26.,
                    "rh_in": 60., "c_q": 0.024},
        "roof": {"r_se": 0.04, "eps_dr": 63., "alpha_roof": 0.7},
    }
    raw = [dict(u_walls=2., u_roof=3., u_floor=4., u_windows=5.,
                n50=30., shgc=0.8, f_shade=0.2),
           dict(u_walls=0.4, u_roof=0.6, u_floor=0.8, u_windows=1.,
                n50=6., shgc=0.2, f_shade=0.8)]
    table = pd.DataFrame([dict(iso3="KOR", vintage=v, u_envelope=0.,
                               assumption_flag=0, **r)
                          for v, r in zip(["1980s", "2010s"], raw)])
    frame = pd.DataFrame({"iso3": ["KOR"], "ssp": ["SSP2"], "year": [2020],
                          "pop": [1e6], "g_light": [2.], "g_app": [3.]})
    inputs = {"constants": constants, "assumptions": {
        "building": {"housing_type": {"enabled": True, "new_build_shares": None}},
        "renovation": {"default_scenario": "Baseline", "step_years": 5}},
        "drivers": frame, "land": frame, "shares": frame, "gains": frame,
        "gamma": pd.Series({"KOR": 1.}), "envelope_paths": (),
        "geometry_paths": (GEOMETRY, FOONG)}
    stock = {("1980s", "original", "single"): 1e7,
             ("2010s", "original", "single"): 3e7,
             ("1980s", "original", "multi"): 3e7,
             ("2010s", "original", "multi"): 1e7}
    monkeypatch.setattr(stock_dynamic, "floor_area_targets",
                        lambda d, l, g, years: {y: 8e7 for y in years})
    monkeypatch.setattr(building_stock, "initial_stock", lambda *a: {"2010s": 8e7})
    monkeypatch.setattr(config, "renovation_params", lambda *a: (0., 0.))
    monkeypatch.setattr(config, "lifetime_for", lambda *a: 30.)
    monkeypatch.setattr(cooling, "_state_at", lambda *a, **k: stock)
    monkeypatch.setattr(envelope, "envelope_by_vintage", lambda *a, **k: table)
    monkeypatch.setattr(envelope, "latest_code_performance", lambda *a, **k: table)
    return inputs, raw, stock


def test_baseline_averages_properties_within_type_and_s1_keeps_states(prepared_inputs, monkeypatch):
    inputs, raw, stock = prepared_inputs
    internal, states = baseline.prepare_frozen_country("KOR", "SSP2", inputs)
    assert len(states) == 2
    geometry = country_component_ratios(GEOMETRY, FOONG, WWR, iso3="KOR", by_type=True).set_index("housing_type")
    for label, area, coeff in states:
        ht = label.split("|")[-1]
        weights = [0.25, 0.75] if ht == "single" else [0.75, 0.25]
        perf = {k: np.dot(weights, [raw[0][k], raw[1][k]]) for k in raw[0]}
        assert area == 4e7
        assert coeff == pytest.approx(state_coefficients(perf, geometry.loc[ht], inputs["constants"]))
    resolved = shared.prepare_country("KOR", "SSP2", [2020], inputs)[2020][1]
    assert len(resolved) == 4
    assert {label for label, _, _ in resolved} == {"|".join(c) for c in stock}
    monkeypatch.setattr(baseline, "prepare_frozen_inputs", lambda *a: (
        inputs, {"SSP2": {"KOR": (internal, states)}}, {"SSP2": {}}, {}))
    args = scenarios.build_parser().parse_args([
        "--out-root", "out", "--climate-root", "weather", "--gpkg", "countries.gpkg",
        "--years", "2020", "--housing-type-axis"])
    mask = xr.DataArray([[1]], dims=("lat", "lon"), coords={"lat": [0.], "lon": [100.]},
                        attrs={"iso3_order": ["KOR"]})
    from src.data.config import load_assumptions
    inputs["assumptions"]["scenario"] = load_assumptions(ROOT / "config/assumptions.yaml")["scenario"]
    inputs["assumptions"]["renovation"]["scenario_params"] = {"S1": "Baseline"}
    original_state_at = __import__("src.run.cooling", fromlist=["_state_at"])._state_at
    def engine_stock(*a, **k):
        engine = k.get("scenario_engine")
        return {(*cell, engine.original[cell[0]]): area for cell, area in stock.items()} if engine else original_state_at(*a, **k)
    monkeypatch.setattr("src.run.cooling._state_at", engine_stock)
    fields, _, metadata = scenarios.prepare_fields(args, "SSP2", ["KOR"], mask, None)
    assert fields["Baseline", 2020].sizes["state"] == 2
    assert fields["S1", 2020].sizes["state"] == 4
    assert metadata["housing_type_axis"] == 1


@pytest.mark.parametrize("derive", [baseline.derive_variables, scenarios.derive_variables])
@pytest.mark.parametrize("spatial", [False, True])
def test_on_averages_demand_after_nonlinearity(derive, spatial):
    mask = xr.DataArray([[1, 0]], dims=("lat", "lon"), coords={"lat": [0.], "lon": [100., 101.]},
                        attrs={"iso3_order": ["KOR"]})
    constants = {"air": {"cp": 1005., "h_fg": 2450000.}, "building": {"h_ceil": 2.8}}
    rho = xr.ones_like(mask, dtype=float) if spatial else None
    states = [("single", 1., dict(h=1., lam=0., h_tr=1., ach=0., alpha_sol=0.1, q_lw=1.)),
              ("multi", 3., dict(h=4., lam=0., h_tr=4., ach=0., alpha_sol=0.02, q_lw=0.2))]
    fields = baseline.build_parameter_mosaic(mask, {"KOR": (0., states)}, constants, rho,
                                            state_resolved=True)
    weather = xr.Dataset({k: (("time", "lat", "lon"), np.full((1, 1, 2), v))
                          for k, v in {"tas": 22., "huss": 0., "rsds": 100.}.items()},
                         coords={"time": pd.date_range("2020-01-01", periods=1),
                                 "lat": mask.lat, "lon": mask.lon})
    result = baseline.calculate_monthly(weather, fields, 0.01, 26., 0.024, derive=derive)
    # Single: Tbal=17, VDD=5. Multi: Tbal=25.55, VDD=0.
    assert result.VDDwHum.isel(lon=0).item() == pytest.approx(1.25)
    assert result.Qcooling.isel(lon=0).item() == pytest.approx(0.03)
    assert result.ACdaywHum.isel(lon=0).item() == 0.25
    assert all(result[name].isel(lon=1).isnull().all() for name in result)
    averaged = baseline.build_parameter_mosaic(mask, {"KOR": (0., states)}, constants, rho)
    wrong = baseline.calculate_monthly(weather, averaged, 0.01, 26., 0.024, derive=derive)
    assert wrong.Qcooling.isel(lon=0).item() == 0
    assert "state" not in result.dims


@pytest.mark.parametrize("module", [shared, baseline, scenarios])
def test_cli_config_and_output_isolation(module, tmp_path):
    config = tmp_path / "assumptions.yaml"
    config.write_text("lifetime: {}\nrenovation: {}\nbuilding:\n  housing_type:\n    enabled: true\n")
    args = module.build_parser().parse_args([
        "--out-root", "out", "--climate-root", "weather", "--gpkg", "countries.gpkg",
        "--assumptions-yaml", str(config), "--tag", "v4"])
    assert not args.housing_type_axis
    shared.configure_housing_axis(args)
    assert args.housing_type_axis
    assert shared.filename_suffix(args) == "_housing_type_v4"
    if module is scenarios:
        path = module.output_path(args, "Baseline", "ssp245", "gfdl-esm4", "24c60p")
        assert path.name == "Baseline_ssp245_gfdl-esm4_24c60p_housing_type_v4.nc"
    assert module.build_parser().parse_args([
        "--out-root", "o", "--climate-root", "c", "--gpkg", "g", "--housing-type-axis",
    ]).housing_type_axis


def test_country_runner_combines_type_specific_demand(prepared_inputs, monkeypatch):
    from src.data import building_stock, config, envelope
    from src.run import cooling, stock_dynamic
    inputs, raw, stock = prepared_inputs
    for name, value in {
        "initial_stock": building_stock.initial_stock,
        "floor_area_targets": stock_dynamic.floor_area_targets,
        "renovation_params": config.renovation_params,
        "lifetime_for": config.lifetime_for,
        "envelope_by_vintage": envelope.envelope_by_vintage,
        "latest_code_performance": envelope.latest_code_performance,
    }.items():
        monkeypatch.setattr(cooling, name, value)
    daily = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=3),
                          "tas": [12., 22., 32.], "huss": [0., 0.01, 0.02],
                          "rsds": [0., 100., 200.]})
    result = cooling.cooling_demand_country(
        "KOR", "SSP2", [2020], daily, inputs["drivers"], inputs["land"], 1.,
        inputs["shares"], inputs["envelope_paths"], inputs["geometry_paths"],
        inputs["constants"], inputs["assumptions"], inputs["gains"],
    ).iloc[0]
    internal, states = shared.prepare_country("KOR", "SSP2", [2020], inputs)[2020]
    from src.core.cooling import humidity_ratio_from_rh
    expected = np.zeros(2)
    for _, area, coeff in states:
        monthly = cooling.monthly_vdd(
            daily, coeff["alpha_sol"], internal, coeff["h"], coeff["lam"],
            humidity_ratio_from_rh(26., 60.), 26., q_lw=coeff["q_lw"],
        )
        expected += area * 0.024 * coeff["h"] * monthly[["vdd_dry", "vdd_hum"]].sum().values
    assert result.floor_m2 == sum(stock.values())
    assert result.demand_dry_twh == pytest.approx(expected[0] / 1e9)
    assert result.demand_hum_twh == pytest.approx(expected[1] / 1e9)


def test_configured_new_build_shares_reach_stock():
    from src.data.config import load_assumptions
    from src.run.cooling import _state_at, housing_stock_options
    assumptions = load_assumptions(ROOT / "config/assumptions.yaml")
    assumptions["building"]["housing_type"] = {
        "enabled": True, "new_build_shares": {"single": 0., "multi": 1.}}
    options = housing_stock_options(assumptions, FOONG, "KOR")
    assert options["type_shares"] == housing_type_shares(FOONG, "KOR")
    stock = _state_at({"2010s": 1e8}, {2020: 1e8, 2025: 2e8},
                      2025, 30., 0., 0., assumptions, **options)
    assert ("2020s", "r2025", "multi") in stock
    assert ("2020s", "r2025", "single") not in stock
    assert ("2010s", "original", "single") in stock


def test_unified_main_accepts_climate_ssp_and_resolves_config(monkeypatch):
    def plan(args, mapping):
        assert args.ssps == ["SSP2"]
        assert args.housing_type_axis
        assert args.countries == ["KOR"]
        assert args.output_suffix == "24c12g"
        return []
    monkeypatch.setattr(scenarios, "plan_runs", plan)
    assert scenarios.main([
        "--out-root", "scratch", "--climate-root", "climate", "--gpkg", "countries.gpkg",
        "--repo-data", str(ROOT / "data"), "--ssps", "ssp245", "--countries", "KOR",
        "--housing-type-axis", "--tag", "engine", "--dry-run",
    ]) == 0
