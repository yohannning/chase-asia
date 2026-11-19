"""Climate-window averaging (PROPOSE 2026-11-04 §4) without climate files."""
import argparse
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from scripts import run_scenarios_grid as grid


@pytest.mark.parametrize("year,window,expected", [
    (2050, 1, [2050]),
    (2050, 5, [2048, 2049, 2050, 2051, 2052]),
    (2100, 5, [2098, 2099, 2100]),
    (2020, 21, list(range(2015, 2031))),
])
def test_window_years(year, window, expected):
    assert grid.window_years(year, window, (2015, 2100)) == expected


def test_window_years_outside_span():
    with pytest.raises(ValueError, match="No climate years"):
        grid.window_years(2200, 3, (2015, 2100))


@pytest.mark.parametrize("value", ["0", "2", "-3"])
def test_window_must_be_odd_positive(value):
    with pytest.raises(argparse.ArgumentTypeError):
        grid._odd_window(value)


def test_parser_defaults_keep_single_year_path():
    args = grid.build_parser().parse_args(
        ["--out-root", "o", "--climate-root", "c", "--gpkg", "g"])
    assert args.climate_window == 1 and args.climate_span == (2015, 2100)
    args = grid.build_parser().parse_args(
        ["--out-root", "o", "--climate-root", "c", "--gpkg", "g",
         "--climate-window", "5", "--climate-span", "2015:2099",
         "--scenarios", "Baseline,S3U,TC,TCU"])
    assert args.climate_window == 5 and args.climate_span == (2015, 2099)
    assert args.scenarios == ["Baseline", "S3U", "TC", "TCU"]


def test_relabel_months():
    months = np.arange(1, 13)
    ds = xr.Dataset({"Q": ("month_index", months * 1.0)},
                    coords={"month_index": 2034 * 100 + months,
                            "year": ("month_index", np.full(12, 2034)),
                            "month": ("month_index", months)})
    out = grid.relabel_months(ds, 2035)
    assert out.month_index.values.tolist() == (203500 + months).tolist()
    assert set(out.year.values) == {2035} and out.month.values.tolist() == months.tolist()
    np.testing.assert_array_equal(out.Q.values, ds.Q.values)


def test_batch_attributes_variants():
    plan = {"climate_ssp": "ssp245", "gcm": "g"}
    base = grid.batch_attributes({"c_level_clamps": "{}"}, "S3", plan, "SSP2", 24., .011, .024, [0, 0, 1, 1])
    assert base["scenario_engine"] == "2026-10-14" and "scenario_variant" not in base
    for name, kind in (("S3U", "u_only"), ("TC", "technical_ceiling"), ("TCU", "technical_ceiling_u_only")):
        attrs = grid.batch_attributes({}, name, plan, "SSP2", 24., .011, .024, [0, 0, 1, 1])
        assert attrs["scenario_variant"] == kind and attrs["scenario_label"] == name
    frozen = grid.batch_attributes({"c_level_clamps": "{}", "cooling_dominated_n50_retrofit": "[]"},
                                   "Baseline", plan, "SSP2", 24., .011, .024, [0, 0, 1, 1])
    assert "c_level_clamps" not in frozen and "cooling_dominated_n50_retrofit" not in frozen


class _Fields:
    def sel(self, **_):
        return self


def test_windowed_runner_averages_across_blocks(monkeypatch, tmp_path):
    """Stock years 2020 and 2030 with N=5; the 2030 window spans two blocks."""
    written = {}

    class Climate:
        lat, lon = [0.0], [0.0]

    def fake_monthly(weather, parameters, w_in, t_sp, c_q, derive=None):
        months = np.arange(1, 13)
        return xr.Dataset({"Qcooling": ("month_index", np.full(12, float(weather)))},
                          coords={"month_index": weather * 100 + months,
                                  "year": ("month_index", np.full(12, weather)),
                                  "month": ("month_index", months)})

    monkeypatch.setattr(grid, "prepare_domain", lambda args: (
        {"GID_0": ["THA"]}, None, [0, 0, 1, 1], None))
    monkeypatch.setattr(grid, "prepare_fields", lambda *a: (
        {("S3", 2020): _Fields(), ("S3", 2030): _Fields()},
        {"cooling": {"t_sp": 24.0, "rh_in": 60.0, "c_q": 0.024}}, {}))
    monkeypatch.setattr(grid, "_load_climate", lambda *a: Climate())
    monkeypatch.setattr(grid, "_year_climate", lambda climate, year: year)
    monkeypatch.setattr(grid.baseline, "calculate_monthly", fake_monthly)
    monkeypatch.setattr(grid, "atomic_merge",
                        lambda path, batch, overwrite=False: written.setdefault(path, []).append(batch))

    args = argparse.Namespace(climate_window=5, climate_span=(2015, 2100),
                              scenarios=["S3"], overwrite=False)
    path = tmp_path / "S3.nc"
    plan = {"gcm": "g", "ssp": "SSP2", "climate_ssp": "ssp245", "paths": {"S3": path},
            "missing": {"S3": {2020, 2030}},
            "blocks": [(2015, 2020, {}), (2021, 2030, {}), (2031, 2040, {})]}
    grid.run_plans_windowed(args, [plan])

    batches = written[path]
    merged = xr.concat(batches, dim="month_index")
    by_year = merged.Qcooling.groupby("year").mean().to_series().to_dict()
    assert by_year[2020] == pytest.approx(np.mean([2018, 2019, 2020, 2021, 2022]))
    assert by_year[2030] == pytest.approx(np.mean([2028, 2029, 2030, 2031, 2032]))
    years_attr = {}
    for batch in batches:
        assert batch.attrs["climate_window"] == 5
        years_attr.update(__import__("json").loads(batch.attrs["climate_years"]))
    assert years_attr == {"2020": [2018, 2019, 2020, 2021, 2022],
                          "2030": [2028, 2029, 2030, 2031, 2032]}
    assert plan["missing"]["S3"] == set()
