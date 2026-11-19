"""D4 roof equations, legacy identity and scalar/spatial orchestration."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from scripts import run_baseline_grid as baseline
from scripts import run_grid_vdd as shared
from scripts import run_scenarios_grid as scenarios
from src.core.cooling import t_bal
from src.core.envelope import alpha_roof_sol, q_lw_roof
from src.data.envelope import load_alpha_roof
from src.run.cooling import grid_monthly_vdd, monthly_vdd, state_coefficients


@pytest.mark.parametrize(
    "ratio,u_roof,expected", [(0.5, 3.3, 0.0462), (0.05, 0.12, 0.000168)],
)
def test_v2_roof_solar(ratio, u_roof, expected):
    result = alpha_roof_sol(ratio, u_roof, 0.7, 0.04)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


def test_longwave_and_balance_sign():
    result = q_lw_roof(0.5, 3.3, 0.04, 63.0)
    assert isinstance(result, float)
    assert result == pytest.approx(4.158)
    assert t_bal(26.0, 0.1, 100.0, 5.0, 3.0, q_lw=6.0) == 23.0


@pytest.mark.parametrize("function", [alpha_roof_sol, q_lw_roof])
@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("value", [-0.1, np.nan])
def test_roof_domain(function, index, value):
    args = [0.5, 3.3, 0.7, 0.04] if function is alpha_roof_sol else [0.5, 3.3, 0.04, 63.0]
    args[index] = value
    with pytest.raises(ValueError):
        function(*args)


@pytest.mark.parametrize("function", [alpha_roof_sol, q_lw_roof])
@pytest.mark.parametrize("index", range(4))
def test_zero_roof_factor(function, index):
    args = [0.5, 3.3, 0.7, 0.04] if function is alpha_roof_sol else [0.5, 3.3, 0.04, 63.0]
    args[index] = 0.0
    assert function(*args) == 0.0


def test_absorptivity_upper_bound():
    assert alpha_roof_sol(0.5, 3.3, 1.0, 0.04) == pytest.approx(0.066)
    with pytest.raises(ValueError, match="q_lw"):
        t_bal(26., 0.1, 100., 5., 3., q_lw=-1.)
    with pytest.raises(ValueError, match="alpha_roof"):
        alpha_roof_sol(0.5, 3.3, 1.01, 0.04)


@pytest.fixture
def weather():
    return xr.Dataset(
        {name: (("time", "lat", "lon"), np.array(values).reshape(3, 1, 2))
         for name, values in {
             "tas": [22., 24., 28., 30., 20., 25.],
             "huss": [0.01, 0.02, 0.01, 0.02, 0.01, 0.02],
             "rsds": [0., 100., 200., 300., 50., 150.],
         }.items()},
        coords={"time": pd.date_range("2020-01-01", periods=3),
                "lat": [0.0], "lon": [100.0, 100.5]},
    )


def coefficients(alpha=0.7, eps=63.0):
    return state_coefficients(
        dict(u_walls=2., u_roof=3.3, u_floor=1., u_windows=4.,
             n50=10., shgc=0.6, f_shade=0.5),
        dict(r_wall=0.8, r_win=0.2, r_roof_floor=0.5),
        {"air": {"rho": 1.15, "cp": 1005., "h_fg": 2450000.},
         "building": {"h_ceil": 2.8, "n_div": 30.},
         "cooling": {"f_ori": 0.5},
         "roof": {"r_se": 0.04, "eps_dr": eps, "alpha_roof": alpha}},
    )


def test_state_roof_terms():
    c = coefficients()
    assert c["alpha_sol"] == pytest.approx(0.03 + 0.0462)
    assert c["q_lw"] == pytest.approx(4.158)


def test_v1_exact_old_balance_and_vdd(weather):
    c = coefficients(alpha=0.0, eps=0.0)
    solar = 0.2 * 0.6 * 0.5 * 0.5
    assert c["alpha_sol"] == solar
    assert c["q_lw"] == 0.0
    for radiation in weather.rsds.values.ravel():
        old = 26.0 - (solar * radiation + 4.0) / c["h"]
        assert t_bal(26., c["alpha_sol"], radiation, 4., c["h"], q_lw=c["q_lw"]) == old
    balance = 26.0 - (solar * weather.rsds + 4.0) / c["h"]
    effective = weather.tas + c["lam"] * (weather.huss / (1 - weather.huss) - 0.01).clip(min=0) / c["h"]
    result = grid_monthly_vdd(weather, c["alpha_sol"], 4., c["h"], c["lam"], 0.01, 26., q_lw=c["q_lw"])
    for name, temperature in (("vdd_dry", weather.tas), ("vdd_hum", effective)):
        expected = (temperature - balance).clip(min=0).sum("time")
        np.testing.assert_array_equal(result[name].isel(month_index=0), expected)
    daily = weather.isel(lat=0, lon=0).to_dataframe().reset_index()
    default = monthly_vdd(daily, solar, 4., c["h"], c["lam"], 0.01, 26.)
    explicit = monthly_vdd(daily, c["alpha_sol"], 4., c["h"], c["lam"], 0.01, 26., q_lw=0.)
    pd.testing.assert_frame_equal(default, explicit, check_exact=True)
    for name in ("vdd_dry", "vdd_hum"):
        assert explicit[name].iloc[0] == result[name].values[0, 0, 0]


def test_spatial_longwave_matches_scalar_and_daily(weather):
    loss = xr.DataArray([[0., 6.]], dims=("lat", "lon"),
                        coords={"lat": weather.lat, "lon": weather.lon})
    actual = grid_monthly_vdd(weather.chunk({"time": 1}), 0.03, 4., 3., 600., 0.01, 26., q_lw=loss).compute()
    for j, value in enumerate([0., 6.]):
        cell = weather.isel(lon=[j])
        expected = grid_monthly_vdd(cell, 0.03, 4., 3., 600., 0.01, 26., q_lw=value)
        xr.testing.assert_allclose(actual.isel(lon=[j]), expected)
        daily = cell.isel(lat=0, lon=0).to_dataframe().reset_index()
        monthly = monthly_vdd(daily, 0.03, 4., 3., 600., 0.01, 26., q_lw=value)
        balances = [t_bal(26., 0.03, r, 4., 3., q_lw=value) for r in daily.rsds]
        assert monthly.vdd_dry.iloc[0] == pytest.approx(np.maximum(daily.tas - balances, 0).sum())
        for name in ("vdd_dry", "vdd_hum"):
            assert monthly[name].iloc[0] == pytest.approx(expected[name].item())
    for invalid in (-1., np.inf):
        loss[0, 0] = invalid
        with pytest.raises(ValueError, match="Invalid q_lw"):
            grid_monthly_vdd(weather, 0.03, 4., 3., 600., 0.01, 26., q_lw=loss)
    loss[0, 0] = np.nan
    masked = grid_monthly_vdd(weather, 0.03, 4., 3., 600., 0.01, 26., q_lw=loss)
    assert all(masked[name].isel(lon=0).isnull().all() for name in masked)
    with pytest.raises(ValueError, match="match climate lon"):
        grid_monthly_vdd(weather, 0.03, 4., 3., 600., 0.01, 26., q_lw=loss.assign_coords(lon=[1., 2.]))


@pytest.mark.parametrize("loss", [-1., np.inf, np.nan])
def test_invalid_longwave(weather, loss):
    with pytest.raises(ValueError):
        grid_monthly_vdd(weather, 0.03, 4., 3., 600., 0.01, 26., q_lw=loss)
    daily = weather.isel(lat=0, lon=0).to_dataframe().reset_index()
    with pytest.raises(ValueError):
        monthly_vdd(daily, 0.03, 4., 3., 600., 0.01, 26., q_lw=loss)


def test_solar_loader(tmp_path):
    source = Path(__file__).resolve().parents[2] / "data/raw/envelope/scenario_solar_params.csv"
    values = load_alpha_roof(source)
    for regime in ("cooling_dominated", "other"):
        assert values[regime, "stock"] == values[regime, "C"] == 0.7
    assert values["cooling_dominated", "P"] == 0.3
    assert values["other", "P"] == 0.7
    path = tmp_path / "custom.csv"
    path.write_text("regime,level,alpha_roof\ncustom,stock,0.4\n")
    assert load_alpha_roof(path) == {("custom", "stock"): 0.4}


@pytest.mark.parametrize("rows", ["x,stock,1.1", "x,stock,", "x,stock,0.7\nx,stock,0.7"])
def test_solar_loader_rejects_invalid(tmp_path, rows):
    path = tmp_path / "invalid.csv"
    path.write_text("regime,level,alpha_roof\n" + rows + "\n")
    with pytest.raises(ValueError):
        load_alpha_roof(path)


@pytest.mark.parametrize("module", [shared, baseline, scenarios])
@pytest.mark.parametrize("override", [None, 0.0, 0.3])
def test_cli_loads_roof_parameters(tmp_path, monkeypatch, module, override):
    from src.data import building_stock, config, internal_gains, urban
    for owner, names in ((building_stock, ["load_gamma", "load_vintage_shares"]),
                         (internal_gains, ["load_light_app_intensity"]),
                         (urban, ["load_ssp_drivers", "load_urban_land"])):
        for name in names:
            monkeypatch.setattr(owner, name, lambda *a, **k: None)
    monkeypatch.setattr(config, "load_assumptions", lambda *a: {})
    root = Path(__file__).resolve().parents[2]
    csv = tmp_path / "solar.csv"
    csv.write_text("regime,level,alpha_roof\nother,stock,0.4\ncooling_dominated,stock,0.4\n")
    args = module.build_parser().parse_args([
        "--out-root", str(tmp_path), "--climate-root", str(tmp_path),
        "--gpkg", "unused", "--solar-params-csv", str(csv),
        "--constants-yaml", str(root / "config/constants.yaml"),
    ] + ([] if override is None else ["--alpha-roof", str(override)]))
    roof = shared.load_inputs(args)["constants"]["roof"]
    assert roof == {"r_se": 0.04, "eps_dr": 63., "alpha_roof": 0.4 if override is None else override}


def test_grid_script_and_mosaic_thread_longwave(weather):
    c = coefficients()
    constants = {"cooling": {"t_sp": 26., "rh_in": 0.}}
    result = shared.calculate_output(weather, [("roof", 1e6, c)], 4., constants)
    expected = grid_monthly_vdd(weather, c["alpha_sol"], 4., c["h"], c["lam"], 0., 26., q_lw=c["q_lw"])
    for name in expected:
        np.testing.assert_allclose(result[name].isel(state=0), expected[name])
    assert result.q_lw.item() == c["q_lw"]
    mask = xr.ones_like(weather.tas.isel(time=0, drop=True), dtype=int)
    mask.attrs["iso3_order"] = ["AAA"]
    states = [("old", 1e6, c), ("new", 3e6, dict(c, q_lw=0.))]
    fields = baseline.build_parameter_mosaic(mask, {"AAA": (4., states)}, constants)
    np.testing.assert_allclose(fields.QLW_field, c["q_lw"] / 4)
    assert fields.QLW_field.attrs["units"] == "W/m2 floor"
