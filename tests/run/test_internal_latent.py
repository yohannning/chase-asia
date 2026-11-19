"""Occupant latent gain and fixed indoor humidity regression checks."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from scripts import run_baseline_grid as baseline
from scripts import run_grid_vdd as grid
from scripts import run_scenarios_grid as scenarios
from src.core.cooling import (
    g_lat, humidity_ratio_from_rh, indoor_humidity, occupant_heat, occupant_split,
)
from src.run.cooling import grid_monthly_vdd, monthly_vdd

OCCUPANT = {"total_w": 100., "latent_w_by_tsp": {24: 33., 26: 40., 28: 50.}}
COMBOS = ("HSI", "xSI", "HxI", "HSx", "xxI", "xSx", "Hxx", "xxx")


def weather():
    rng = np.random.default_rng(1106)
    frame = pd.DataFrame({
        "time": pd.date_range("2020-01-01", periods=60),
        "tas": rng.uniform(10., 35., 60),
        "huss": rng.uniform(0.003, 0.025, 60),
        "rsds": rng.uniform(0., 300., 60),
    })
    ds = xr.Dataset(
        {name: (("time", "lat", "lon"), frame[name].to_numpy()[:, None, None])
         for name in ("tas", "huss", "rsds")},
        coords={"time": frame.time, "lat": [0.], "lon": [100.]},
    )
    return frame, ds


def test_occupant_split_and_humidity():
    for temperature, sensible, latent in (
        (20., 67., 33.), (24., 67., 33.), (25., 63.5, 36.5),
        (26., 60., 40.), (28., 50., 50.), (30., 50., 50.),
    ):
        assert occupant_split(temperature, OCCUPANT) == (sensible, latent)
        assert g_lat(latent, 20.) == latent / 20.
    assert occupant_heat({"q_person_sens": 70.}) == (70., 0.)
    assert indoor_humidity({"w_in": .012}) == .012
    assert indoor_humidity({"w_in": .012, "rh_in": None}) == .012
    assert indoor_humidity({"t_sp": 24., "rh_in": 60.}) == humidity_ratio_from_rh(24., 60.)
    for temperature in (24., 26., 28.):
        assert scenarios.indoor_suffix(
            {"cooling": {"t_sp": temperature, "w_in": .012}}
        ) == f"{temperature:g}c12g"
    assert scenarios.indoor_suffix(
        {"cooling": {"t_sp": 24., "rh_in": 60.}}
    ) == "24c60p"


def test_zero_latent_matches_legacy_bit_for_bit():
    frame, ds = weather()
    w_in = humidity_ratio_from_rh(24., 60.)
    balance = 24. - (.1 * frame.rsds.to_numpy() + 3. - 1.) / 2.
    effective = frame.tas.to_numpy() + 600. * np.maximum(
        frame.huss.to_numpy() / (1. - frame.huss.to_numpy()) - w_in, 0.
    ) / 2.
    expected = frame[["time"]].copy()
    expected["year"] = frame.time.dt.year
    expected["month"] = frame.time.dt.month
    expected["vdd_dry"] = np.maximum(frame.tas.to_numpy() - balance, 0.)
    expected["vdd_hum"] = np.maximum(effective - balance, 0.)
    expected = expected.groupby(["year", "month"], as_index=False).agg(
        vdd_dry=("vdd_dry", "sum"), vdd_hum=("vdd_hum", "sum"),
        n_days=("time", "size"),
    )
    pd.testing.assert_frame_equal(
        monthly_vdd(frame, .1, 3., 2., 600., w_in, 24., q_lw=1., g_lat=0.),
        expected, check_exact=True,
    )
    for climate in (ds, ds.chunk({"time": 17})):
        balance = 24. - (.1 * climate.rsds + 3. - 1.) / 2.
        excess = (climate.huss / (1. - climate.huss) - w_in).clip(min=0.)
        effective = climate.tas + 600. * excess / 2.
        legacy = xr.Dataset({
            "vdd_dry": (climate.tas - balance).clip(min=0.),
            "vdd_hum": (effective - balance).clip(min=0.),
            "days_dry": (climate.tas > balance).astype(np.int64),
            "days_hum": (effective > balance).astype(np.int64),
            "dw_on": excess.where(effective > balance, 0.),
        }).groupby((climate.time.dt.year * 100 + climate.time.dt.month).rename(
            "month_index")).sum("time", skipna=False).compute()
        result = grid_monthly_vdd(
            climate, .1, 3., 2., 600., w_in, 24., q_lw=1., g_lat=0.,
        ).compute()
        for name in legacy:
            np.testing.assert_array_equal(result[name].values, legacy[name].values)


def test_net_latent_on_dry_days_and_whole_h_factor():
    _, ds = weather()
    ds = ds.isel(time=slice(0, 1)).copy()
    ds["tas"] = xr.full_like(ds.tas, 30.)
    ds["huss"] = xr.full_like(ds.huss, .011 / 1.011)
    ds["rsds"] = xr.zeros_like(ds.rsds)
    w = float((ds.huss / (1. - ds.huss)).values.item())
    frame = pd.DataFrame({"time": ds.time.values, "tas": [30.],
                          "huss": ds.huss.values.ravel(), "rsds": [0.]})
    for latent in (.5, 3.):
        addition = max(1000. * (w - .012) + latent, 0.) / 2.
        result = grid_monthly_vdd(
            ds, 0., 0., 2., 1000., .012, 24., g_lat=latent, decompose=True,
        ).compute()
        assert result.dw_on.item() == 0.
        assert result.days_hum.item() == 1
        for combo in COMBOS:
            assert result[f"vdd_{combo}"].item() == pytest.approx(
                6. + (addition if combo[0] == "H" else 0.))
        pandas_result = monthly_vdd(
            frame, 0., 0., 2., 1000., .012, 24., g_lat=latent,
        )
        assert pandas_result.vdd_dry.item() == 6.
        assert pandas_result.vdd_hum.item() == pytest.approx(6. + addition)


def test_latent_grid_field_validation_and_masking():
    _, ds = weather()
    field = xr.full_like(ds.tas.isel(time=0, drop=True), 2.)
    result = grid_monthly_vdd(
        ds, 0., 0., 2., 1000., .012, 24., g_lat=field,
    )
    assert result.vdd_hum.notnull().all()
    missing = grid_monthly_vdd(
        ds, 0., 0., 2., 1000., .012, 24., g_lat=field * np.nan,
        decompose=True,
    )
    assert missing.to_array().isnull().all().compute()
    with pytest.raises(ValueError, match="g_lat"):
        grid_monthly_vdd(ds, 0., 0., 2., 1000., .012, 24., g_lat=-field)


def test_baseline_yearly_latent_and_state_plumbing(monkeypatch):
    from src.run import stock_dynamic

    _, ds = weather()
    drivers = pd.DataFrame({"iso3": ["AAA", "AAA"], "ssp": ["SSP2", "SSP2"],
                            "year": [2020, 2030], "pop": [100., 200.]})
    inputs = {
        "constants": {"cooling": {"t_sp": 24., "w_in": .012, "occupant": OCCUPANT}},
        "assumptions": {"renovation": {"step_years": 5}},
        "drivers": drivers, "land": drivers, "gamma": pd.Series({"AAA": 1.}),
        "gains": drivers.assign(g_light=1., g_app=2.),
    }
    monkeypatch.setattr(stock_dynamic, "floor_area_targets",
                        lambda *a, **k: {2020: 2000., 2030: 8000.})
    mask = xr.DataArray([[1]], dims=("lat", "lon"),
                        coords={"lat": ds.lat, "lon": ds.lon},
                        attrs={"iso3_order": ["AAA"]})
    coefficients = {"h": 2., "lam": 1000., "h_tr": 2., "ach": 0.,
                    "alpha_sol": 0., "q_lw": 0., "g_lat": 33. / 20.}
    prepared = {"AAA": (67. / 20. + 3., [("single", 1., coefficients)])}
    fields = baseline.build_baseline_fields(mask, prepared, "SSP2", [2020, 2030], inputs)
    for year, f_pc in ((2020, 20.), (2030, 40.)):
        assert fields[year].GLAT_field.item() == 33. / f_pc
        assert fields[year].GINT_field.item() == 67. / f_pc + 3.
    for typed in (False, True):
        mosaic = baseline.build_parameter_mosaic(
            mask, prepared, {}, state_resolved=typed,
        )
        result = baseline.calculate_monthly(
            ds, mosaic, .012, 24., .024, derive=scenarios.derive_variables,
            decompose=True,
        ).compute()
        reference = grid_monthly_vdd(
            ds, 0., prepared["AAA"][0], 2., 1000., .012, 24.,
            g_lat=33. / 20., decompose=True,
        ).compute()
        np.testing.assert_array_equal(result.Qcooling.values, (.024 * 2. * reference.vdd_hum).values)
        xr.testing.assert_allclose(result.Q_HSI, result.Qcooling.rename("Q_HSI"))
        assert mosaic.GLAT_field.item() == 33. / 20.
    direct = grid.calculate_output(
        ds, prepared["AAA"][1], prepared["AAA"][0], inputs["constants"],
    )
    np.testing.assert_array_equal(
        direct.vdd_hum.isel(state=0).values, reference.vdd_hum.values,
    )
