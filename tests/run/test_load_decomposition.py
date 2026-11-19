"""Opt-in factorial loads use each housing type's daily kernel."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from scripts import run_baseline_grid as baseline
from scripts import run_scenarios_grid as scenarios
from src.run.cooling import grid_monthly_vdd


COMBOS = ("HSI", "xSI", "HxI", "HSx", "xxI", "xSx", "Hxx", "xxx")


def tiny_grid(zero_solar=False, typed=True):
    mask = xr.DataArray(
        [[1, 0]], dims=("lat", "lon"),
        coords={"lat": [0.], "lon": [100., 101.]},
        attrs={"iso3_order": ["KOR"]},
    )
    states = [
        ("single", 1., dict(h=1., lam=600., h_tr=1., ach=0.,
                           alpha_sol=0.1, q_lw=1.)),
        ("multi", 3., dict(h=4., lam=1200., h_tr=4., ach=0.,
                          alpha_sol=0.02, q_lw=0.2)),
    ]
    fields = baseline.build_parameter_mosaic(
        mask, {"KOR": (3., states)}, {}, state_resolved=typed,
    )
    values = {
        "tas": [12., 22., 25., 32.],
        "huss": [0., 0.02, 0.015, 0.03],
        "rsds": [0., 100., 200., 50.],
    }
    weather = xr.Dataset(
        {name: (("time", "lat", "lon"),
                np.repeat(np.asarray(data)[:, None, None], 2, axis=2))
         for name, data in values.items()},
        coords={"time": pd.date_range("2020-01-30", periods=4),
                "lat": mask.lat, "lon": mask.lon},
    )
    if zero_solar:
        weather["rsds"] = xr.zeros_like(weather.rsds)
    return weather, fields


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("zero_solar", [False, True])
def test_decomposed_loads_match_existing(typed, zero_solar):
    weather, fields = tiny_grid(zero_solar, typed)
    original = baseline.calculate_monthly(
        weather, fields, 0.01, 26., 0.024, derive=scenarios.derive_variables,
    ).compute()
    lazy = baseline.calculate_monthly(
        weather, fields, 0.01, 26., 0.024,
        derive=scenarios.derive_variables, decompose=True,
    )
    assert all(lazy[f"Q_{combo}"].chunks is not None for combo in COMBOS)
    result = lazy.compute()
    assert set(result) == set(original) | {f"Q_{combo}" for combo in COMBOS}
    xr.testing.assert_allclose(result[list(original)], original)
    xr.testing.assert_equal(result.Q_HSI.rename("Qcooling"), result.Qcooling)
    xr.testing.assert_equal(result.Q_xSI.rename("QcoolingwoHum"),
                            result.QcoolingwoHum)
    assert result.month_index.values.tolist() == [202001, 202002]
    for combo in COMBOS:
        assert result[f"Q_{combo}"].dims == result.Qcooling.dims
        assert result[f"Q_{combo}"].attrs["units"] == "kWh/m2"
        assert result[f"Q_{combo}"].isel(lon=1).isnull().all()
    if zero_solar:
        xr.testing.assert_allclose(result.Q_HxI, result.Qcooling)


def test_kernel_default_variables_and_daily_counterfactuals():
    weather, _ = tiny_grid()
    args = (weather, 0.1, 3., 2., 600., 0.01, 26.)
    original = grid_monthly_vdd(*args, q_lw=1.)
    disabled = grid_monthly_vdd(*args, q_lw=1., decompose=False)
    assert set(original) == {"vdd_dry", "vdd_hum", "days_dry", "days_hum", "dw_on"}
    xr.testing.assert_identical(original, disabled)
    result = grid_monthly_vdd(*args, q_lw=1., decompose=True).compute()
    xr.testing.assert_allclose(result[list(original)], original)
    month_index = (weather.time.dt.year * 100 + weather.time.dt.month).rename(
        "month_index")
    # Independent day-by-day reference: thresholds span both months and
    # humidity values both below and above the indoor humidity ratio.
    for combo in COMBOS:
        increment = (600. * (weather.huss / (1. - weather.huss) - 0.01)
                     .clip(min=0.) / 2.) if combo[0] == "H" else 0.
        solar = 0.1 * weather.rsds if combo[1] == "S" else 0.
        internal = 3. if combo[2] == "I" else 0.
        daily = (weather.tas + increment
                 - (26. - (solar + internal - 1.) / 2.)).clip(min=0.)
        expected = daily.groupby(month_index).sum("time", skipna=False)
        np.testing.assert_allclose(result[f"vdd_{combo}"].values, expected.values)


def test_decomposition_checkpoint_requires_every_combo(monkeypatch):
    source = xr.Dataset(
        {"Qcooling": ("month_index", [1.])},
        coords={"month_index": [202001], "year": ("month_index", [2020])},
    )
    monkeypatch.setattr(xr, "open_dataset",
                        lambda *args, **kwargs: nullcontext(source))
    path = Path("unused.nc")
    assert scenarios.existing_years(path) == {2020}
    assert scenarios.existing_years(path, decompose=True) == set()
    for combo in COMBOS:
        source[f"Q_{combo}"] = source.Qcooling.copy()
    assert scenarios.existing_years(path, decompose=True) == {2020}
    for combo in COMBOS:
        with monkeypatch.context() as patch:
            incomplete = source.drop_vars(f"Q_{combo}")
            patch.setattr(xr, "open_dataset",
                          lambda *args, **kwargs: nullcontext(incomplete))
            assert scenarios.existing_years(path, decompose=True) == set()


@pytest.mark.parametrize("names", ["S1", "TCU"])
def test_cli_rejects_decomposition_without_baseline(names, capsys):
    with pytest.raises(SystemExit) as exc:
        scenarios.main([
            "--out-root", "out", "--climate-root", "weather", "--gpkg", "countries",
            "--scenarios", names, "--decompose-load", "--tag", "test",
        ])
    assert exc.value.code == 2
    assert "--decompose-load requires Baseline and set-point 24." in capsys.readouterr().err
