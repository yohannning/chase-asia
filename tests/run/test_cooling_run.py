"""Synthetic checks for the stock-to-cooling run layer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core import cooling as cooling_core
from src.core import envelope as envelope_core
from src.data.building_stock import initial_stock
from src.data.config import lifetime_for, renovation_params
from src.run import cooling as cooling_run
from src.run.stock_dynamic import floor_area_targets, simulate_stock


@pytest.fixture
def constants() -> dict:
    return {
        "air": {"rho": 1.15, "cp": 1005.0, "h_fg": 2450000.0},
        "building": {
            "h_ceil": 2.4,
            "n_div": 20.0,
            "wwr_by_class": {"low": 0.25, "mid": 0.30, "high": 0.40},
        },
        "cooling": {
            "c_q": 0.024,
            "t_sp": 26.0,
            "rh_in": 60.0,
            "f_ori": 0.5,
            "q_person_sens": 70.0,
            "cop": 2.95,
        },
    }


@pytest.fixture
def assumptions() -> dict:
    return {
        "lifetime": {
            "default": 30.0,
            "overrides": {"JPN": 35.0, "TWN": 35.0},
            "n_sd": 3.0,
        },
        "vintage": {
            "representative_year": {
                "before1970": 1965,
                "1970s": 1975,
                "1980s": 1985,
                "1990s": 1995,
                "2000s": 2005,
                "2010s": 2015,
            },
        },
        "renovation": {
            "default_scenario": "Baseline",
            "step_years": 5,
            "renovation_cycle": 25,
            "scenarios": {
                "Baseline": {
                    "default": {"rr_annual": 0.0, "alpha_max": 0.0},
                    "overrides": {
                        "KOR": {"rr_annual": 0.0, "alpha_max": 0.373},
                    },
                },
            },
        },
    }


@pytest.fixture
def daily_climate() -> pd.DataFrame:
    # Leap-year January and February contain exactly 60 days.
    rng = np.random.default_rng(871)
    return pd.DataFrame({
        "time": pd.date_range("2020-01-01", periods=60, freq="D"),
        "tas": rng.uniform(12.0, 35.0, 60),
        "huss": rng.uniform(0.004, 0.024, 60),
        "rsds": rng.uniform(40.0, 300.0, 60),
    })


def test_ssp_climate_mapping() -> None:
    assert cooling_run.SSP_CLIMATE == {
        "SSP1": "ssp126",
        "SSP2": "ssp245",
        "SSP3": "ssp370",
        "SSP5": "ssp585",
    }
    assert "SSP4" not in cooling_run.SSP_CLIMATE


@pytest.mark.parametrize("as_series", [False, True])
def test_state_coefficients(constants: dict, as_series: bool) -> None:
    perf = {
        "u_walls": 1.2,
        "u_roof": 0.8,
        "u_floor": 1.0,
        "u_windows": 3.0,
        "n50": 10.0,
        "shgc": 0.6,
        "f_shade": 0.8,
    }
    source = pd.Series(perf) if as_series else perf
    geometry = {
        "r_wall": 1.075,
        "r_win": 0.425,
        "r_roof_floor": 2.0 / 3.0,
    }
    geometry_source = pd.Series(geometry) if as_series else geometry
    result = cooling_run.state_coefficients(source, geometry_source, constants)

    htr = envelope_core.h_tr(
        1.2, 3.0, 0.8, 1.0, 1.075, 0.425, 2.0 / 3.0,
    )
    ach = envelope_core.ach_inf(10.0, 20.0)
    hinf = envelope_core.h_inf(1.15, 1005.0, ach, 2.4)
    latent = envelope_core.lam(1.15, 2450000.0, ach, 2.4)

    assert result == pytest.approx({
        "h_tr": htr,
        "ach": ach,
        "h_inf": hinf,
        "lam": latent,
        "h": envelope_core.h_total(htr, hinf),
        "alpha_sol": envelope_core.alpha_sol(0.425, 0.6, 0.8, 0.5),
        "q_lw": 0.0,
    })
    assert result == pytest.approx({
        "h_tr": 3.765,
        "ach": 0.5,
        "h_inf": 0.38525,
        "lam": 939.1666666666666,
        "h": 4.15025,
        "alpha_sol": 0.102,
        "q_lw": 0.0,
    })


def test_monthly_vdd_matches_scalar_loop(daily_climate: pd.DataFrame) -> None:
    solar, internal, h_val, latent = 0.045, 4.2, 2.7, 1400.0
    w_in, t_sp = 0.011, 26.0
    original = daily_climate.copy(deep=True)

    actual = cooling_run.monthly_vdd(
        daily_climate, solar, internal, h_val, latent, w_in, t_sp,
    )
    expected: list[dict[str, int | float]] = []
    for (year, month), frame in daily_climate.groupby([
        daily_climate["time"].dt.year,
        daily_climate["time"].dt.month,
    ]):
        dry = 0.0
        humid = 0.0
        for day in frame.itertuples(index=False):
            balance = cooling_core.t_bal(
                t_sp, solar, day.rsds, internal, h_val,
            )
            humidity = cooling_core.humidity_ratio(day.huss)
            increment = cooling_core.dt_lat(latent, humidity, w_in, 0.0, h_val)
            effective = cooling_core.t_eff(day.tas, increment)
            dry += cooling_core.vdd_day_dry(day.tas, balance)
            humid += cooling_core.vdd_day_hum(effective, balance)
        expected.append({
            "year": year,
            "month": month,
            "vdd_dry": dry,
            "vdd_hum": humid,
            "n_days": len(frame),
        })

    pd.testing.assert_frame_equal(
        actual,
        pd.DataFrame(expected),
        check_dtype=False,
        check_exact=False,
        rtol=0.0,
        atol=1e-9,
    )
    assert actual["n_days"].tolist() == [31, 29]
    pd.testing.assert_frame_equal(daily_climate, original)


def test_monthly_vdd_humid_at_least_dry(daily_climate: pd.DataFrame) -> None:
    result = cooling_run.monthly_vdd(
        daily_climate, 0.045, 4.2, 2.7, 1400.0, 0.011, 26.0,
    )
    assert (result["vdd_hum"] >= result["vdd_dry"]).all()
    assert (result["vdd_hum"] > result["vdd_dry"]).any()


@pytest.mark.parametrize(
    ("latent", "w_in"),
    [(1400.0, 0.1), (0.0, 0.011)],
)
def test_monthly_vdd_no_latent_load(
    daily_climate: pd.DataFrame,
    latent: float,
    w_in: float,
) -> None:
    result = cooling_run.monthly_vdd(
        daily_climate, 0.045, 4.2, 2.7, latent, w_in, 26.0,
    )
    np.testing.assert_array_equal(result["vdd_hum"], result["vdd_dry"])


def test_monthly_vdd_keeps_years_separate() -> None:
    climate = pd.DataFrame({
        "time": ["2025-01-01", "2020-01-01"],
        "tas": [30.0, 30.0],
        "huss": [0.0, 0.0],
        "rsds": [200.0, 100.0],
    }, index=[7, 7])
    result = cooling_run.monthly_vdd(
        climate, 0.1, 0.0, 2.0, 0.0, 0.01, 26.0,
    )
    assert result["year"].tolist() == [2020, 2025]
    assert result["vdd_dry"].tolist() == pytest.approx([9.0, 14.0])
    assert result["n_days"].tolist() == [1, 1]


def _write_csv(tmp_path: Path, name: str, frame: pd.DataFrame) -> str:
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def envelope_paths(tmp_path: Path) -> tuple[str, str, str, str]:
    rows = [
        {
            "iso3": "KOR",
            "vintage": vintage,
            "component": component,
            "u_value_w_m2k": value,
        }
        for vintage, value in [("pre-2020", 4.0), ("2020+", 0.4)]
        for component in ("walls", "roof", "floor", "windows")
    ]
    u_path = _write_csv(tmp_path, "u.csv", pd.DataFrame(rows))
    n50_path = _write_csv(tmp_path, "n50.csv", pd.DataFrame({
        "iso3": ["KOR", "KOR"],
        "vintage": ["pre-2020", "2020+"],
        "n50_ach": [20.0, 2.0],
    }))
    solar_path = _write_csv(tmp_path, "solar.csv", pd.DataFrame({
        "window_u_min": [0.0, 1.0],
        "window_u_max": [1.0, 10.0],
        "shgc": [0.2, 0.8],
        "f_shade": [0.5, 1.0],
    }))
    default_path = _write_csv(tmp_path, "default_n50.csv", pd.DataFrame({
        "window_u_min": [0.0],
        "window_u_max": [10.0],
        "n50_ach": [10.0],
    }))
    return u_path, n50_path, solar_path, default_path


@pytest.fixture
def geometry_paths(tmp_path: Path) -> tuple[str, str]:
    typology_path = _write_csv(tmp_path, "typology.csv", pd.DataFrame({
        "country": ["KOR", "KOR"],
        "typology": ["low-rise", "mid-rise"],
        "wall_ratio": [1.0, 2.0],
        "floor_ratio": [1.0, 3.0],
    }))
    shares_path = _write_csv(tmp_path, "foong.csv", pd.DataFrame({
        "Country": ["KOR"] * 6,
        "Type": ["Low", "Mid", "High"] * 2,
        "Height": ["Gross"] * 3 + ["Net"] * 3,
        "Value": [5.0, 5.0, 0.0, 9.0, 1.0, 0.0],
    }))
    return typology_path, shares_path


@pytest.mark.parametrize("roof_enabled", [False, True])
def test_cooling_demand_country_smoke(
    constants: dict,
    assumptions: dict,
    envelope_paths: tuple[str, str, str, str],
    geometry_paths: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
    roof_enabled: bool,
) -> None:
    if roof_enabled:
        constants["roof"] = {"alpha_roof": 0.7, "r_se": 0.04, "eps_dr": 63.0}
    years = [2020, 2025]
    drivers = pd.DataFrame({
        "iso3": ["KOR", "KOR"],
        "ssp": ["SSP2", "SSP2"],
        "year": years,
        "pop": [1_000_000.0, 1_000_000.0],
        # Precomputed floor area (m2), as in data/processed/floor_area_pop.csv.
        "floor_m2": [30_000_000.0, 30_000_000.0],
    })
    shares = pd.DataFrame({
        "iso3": ["KOR", "KOR"],
        "vintage": ["1990s", "2010s"],
        "share": [0.6, 0.4],
    })
    gains = pd.DataFrame({
        "iso3": ["KOR", "KOR", "KOR", "JPN"],
        "ssp": ["SSP2", "SSP2", "SSP1", "SSP2"],
        "year": [2020, 2025, 2020, 2020],
        "g_light": [1.0, 1.0, 99.0, 99.0],
        "g_app": [2.0, 2.0, 99.0, 99.0],
    })

    # Use an explicit 365-day calendar for each stock year (730 days total).
    times = pd.date_range("2020-01-01", "2020-12-31", freq="D")
    times = times[~((times.month == 2) & (times.day == 29))]
    times = times.append(pd.date_range("2025-01-01", "2025-12-31", freq="D"))
    climate = pd.DataFrame({
        "time": times,
        "tas": 32.0,
        "huss": 0.022,
        "rsds": 180.0,
    })
    assert len(climate) == 730

    calls: list[int] = []
    original_monthly_vdd = cooling_run.monthly_vdd

    def counted_monthly_vdd(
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
        calls.append(int(pd.to_datetime(climate["time"]).dt.year.iloc[0]))
        return original_monthly_vdd(
            climate, alpha_sol_val, g_int_val, h_val, lam_val, w_in, t_sp,
            q_lw=q_lw, g_lat=g_lat,
        )

    monkeypatch.setattr(cooling_run, "monthly_vdd", counted_monthly_vdd)
    result = cooling_run.cooling_demand_country(
        iso3="KOR",
        ssp="SSP2",
        stock_years=years,
        climate=climate,
        drivers=drivers,
        urban_land=None,
        gamma=None,
        vintage_shares=shares,
        envelope_paths=envelope_paths,
        geometry_paths=geometry_paths,
        constants=constants,
        assumptions=assumptions,
        gains=gains,
    )

    assert result.shape == (2, 8)
    assert result.columns.tolist() == [
        "iso3", "ssp", "year", "floor_m2",
        "q_cool_dry_kwh_m2", "q_cool_hum_kwh_m2",
        "demand_dry_twh", "demand_hum_twh",
    ]
    assert result["iso3"].tolist() == ["KOR", "KOR"]
    assert result["ssp"].tolist() == ["SSP2", "SSP2"]
    assert result["year"].tolist() == years
    assert (result["demand_hum_twh"] >= result["demand_dry_twh"]).all()
    assert (result["demand_dry_twh"] >= 0.0).all()

    targets = floor_area_targets(drivers, None, None, years)
    initial = initial_stock(shares, targets[2020])
    rr, alpha = renovation_params(assumptions, "Baseline", "KOR")
    stock_rows, final = simulate_stock(
        initial,
        targets,
        lifetime_for(assumptions, "KOR"),
        rr,
        alpha,
        True,
        representative=assumptions["vintage"]["representative_year"],
        renovation_cycle=assumptions["renovation"]["renovation_cycle"],
        step=assumptions["renovation"]["step_years"],
        n_sd=assumptions["lifetime"]["n_sd"],
    )
    np.testing.assert_allclose(
        result["floor_m2"],
        [row["realized_stock_m2"] for row in stock_rows],
        rtol=1e-12,
    )
    assert stock_rows[-1]["renovated_m2"] > 0.0
    assert stock_rows[-1]["new_m2"] > 0.0
    assert final[("2020s", "r2025")] > 0.0

    indexed = result.set_index("year")
    assert (
        indexed.loc[2025, "q_cool_hum_kwh_m2"]
        < indexed.loc[2020, "q_cool_hum_kwh_m2"]
    )

    # Independent warm-climate load calculation, including latent heat.
    # Gross shares are .5 Low / .5 Mid:
    # r_wall=.5*.75*1 + .5*.70*2 = 1.075;
    # r_win=.5*.25*1 + .5*.30*2 = .425;
    # r_roof_floor=.5/1 + .5/3 = 2/3.
    internal = cooling_core.g_int(
        cooling_core.g_occ(70.0, targets[2020] / 1_000_000.0),
        1.0,
        2.0,
    )
    excess = max(
        cooling_core.humidity_ratio(0.022)
        - cooling_core.humidity_ratio_from_rh(26.0, 60.0),
        0.0,
    )

    def annual_load(
        u_value: float, n50: float, shgc: float, shade: float,
    ) -> tuple[float, float]:
        ach = n50 / 20.0
        h_val = (
            u_value * 1.075
            + u_value * 0.425
            + (u_value + u_value) * (2.0 / 3.0)
            + 1.15 * 1005.0 * ach * 2.4 / 3600.0
        )
        latent = 1.15 * 2450000.0 * ach * 2.4 / 3600.0
        solar = 0.425 * shgc * shade * 0.5
        longwave = 0.0
        if roof_enabled:
            solar += (2.0 / 3.0) * u_value * 0.7 * 0.04
            longwave = (2.0 / 3.0) * u_value * 0.04 * 63.0
        dry = 0.024 * 365 * (h_val * (32.0 - 26.0) + solar * 180 + internal - longwave)
        humid = dry + 0.024 * 365 * latent * excess
        return dry, humid

    old_load = annual_load(4.0, 20.0, 0.8, 1.0)
    latest_load = annual_load(0.4, 2.0, 0.2, 0.5)
    original_area = sum(
        area for (_, rv), area in final.items() if rv == "original"
    )
    latest_area = sum(
        area for (_, rv), area in final.items() if rv != "original"
    )
    for index, variant in enumerate(("dry", "hum")):
        intensity = f"q_cool_{variant}_kwh_m2"
        demand = f"demand_{variant}_twh"
        assert indexed.loc[2020, intensity] == pytest.approx(old_load[index])
        expected_kwh = (
            original_area * old_load[index] + latest_area * latest_load[index]
        )
        assert indexed.loc[2025, demand] == pytest.approx(expected_kwh / 1e9)
        np.testing.assert_allclose(
            result[demand],
            result["floor_m2"] * result[intensity] / 1e9,
            rtol=1e-12,
        )

    # Identical original vintages share a calculation; renovated and new
    # states share latest-code performance. The cache is separate per year.
    assert calls == [2020, 2025, 2025]


import xarray as xr


@pytest.fixture
def grid_climate() -> xr.Dataset:
    rng = np.random.default_rng(872)
    shape = (62, 3, 2)
    return xr.Dataset(
        {
            "tas": (("time", "lat", "lon"), rng.uniform(8.0, 35.0, shape)),
            "huss": (("time", "lat", "lon"), rng.uniform(0.004, 0.024, shape)),
            "rsds": (("time", "lat", "lon"), rng.uniform(40.0, 300.0, shape)),
        },
        coords={
            "time": pd.date_range("2020-07-01", periods=62, freq="D"),
            "lat": [-45.0, 0.0, 45.0],
            "lon": [100.0, 100.5],
        },
    )


def test_grid_monthly_vdd_matches_scalar_loop(grid_climate: xr.Dataset) -> None:
    solar, internal, h_val, latent = 0.045, 4.2, 2.7, 1400.0
    w_in, t_sp = 0.011, 26.0
    actual = cooling_run.grid_monthly_vdd(
        grid_climate, solar, internal, h_val, latent, w_in, t_sp,
    )
    assert dict(actual.sizes) == {"month_index": 2, "lat": 3, "lon": 2}
    np.testing.assert_array_equal(actual.month_index, [202007, 202008])
    np.testing.assert_array_equal(actual.year, [2020, 2020])
    np.testing.assert_array_equal(actual.month, [7, 8])
    np.testing.assert_array_equal(actual.lat, grid_climate.lat)
    np.testing.assert_array_equal(actual.lon, grid_climate.lon)

    expected = {
        name: np.zeros((2, 3, 2))
        for name in ("vdd_dry", "vdd_hum", "days_dry", "days_hum", "dw_on")
    }
    for i in range(3):
        for j in range(2):
            cell = grid_climate.isel(lat=i, lon=j)
            for d, date in enumerate(pd.DatetimeIndex(cell.time.values)):
                month = date.month - 7
                temperature = float(cell.tas.isel(time=d))
                humidity = cooling_core.humidity_ratio(
                    float(cell.huss.isel(time=d)),
                )
                balance = cooling_core.t_bal(
                    t_sp, solar, float(cell.rsds.isel(time=d)), internal, h_val,
                )
                effective = cooling_core.t_eff(
                    temperature, cooling_core.dt_lat(latent, humidity, w_in, 0.0, h_val),
                )
                index = (month, i, j)
                expected["vdd_dry"][index] += cooling_core.vdd_day_dry(
                    temperature, balance,
                )
                expected["vdd_hum"][index] += cooling_core.vdd_day_hum(
                    effective, balance,
                )
                expected["days_dry"][index] += int(temperature > balance)
                expected["days_hum"][index] += int(effective > balance)
                if effective > balance:
                    expected["dw_on"][index] += max(humidity - w_in, 0.0)

    for name, values in expected.items():
        assert actual[name].dims == ("month_index", "lat", "lon")
        np.testing.assert_allclose(actual[name], values, rtol=0.0, atol=1e-9)
    for name in ("days_dry", "days_hum"):
        np.testing.assert_array_equal(actual[name], expected[name])
        assert np.issubdtype(actual[name].dtype, np.integer)
    assert {name: actual[name].attrs["units"] for name in actual} == {
        "vdd_dry": "K day",
        "vdd_hum": "K day",
        "days_dry": "count",
        "days_hum": "count",
        "dw_on": "kg/kg day",
    }


def test_grid_monthly_vdd_consistency(grid_climate: xr.Dataset) -> None:
    result = cooling_run.grid_monthly_vdd(
        grid_climate, 0.045, 4.2, 2.7, 1400.0, 0.011, 26.0,
    )
    assert bool((result.vdd_hum >= result.vdd_dry).all())
    assert bool((result.days_hum >= result.days_dry).all())

    dry_reference = cooling_run.grid_monthly_vdd(
        grid_climate, 0.045, 4.2, 2.7, 1400.0, 1.0, 26.0,
    )
    assert bool((dry_reference.dw_on == 0.0).all())
    np.testing.assert_array_equal(dry_reference.vdd_hum, dry_reference.vdd_dry)
    np.testing.assert_array_equal(dry_reference.days_hum, dry_reference.days_dry)

    # Grid kernels then spatial aggregation is authoritative per docs/cooling.md
    # section 6. Nonlinearity precludes assuming equality with mean-climate VDD.
    weights = np.cos(np.deg2rad(grid_climate.lat))
    grid_mean = result.vdd_hum.weighted(weights).mean(dim=("lat", "lon"))
    assert bool(np.isfinite(grid_mean).all())
    assert bool((grid_mean >= 0.0).all())


def test_grid_monthly_vdd_noleap() -> None:
    times = xr.cftime_range("2001-01-01", periods=59, freq="D", calendar="noleap")
    shape = (59, 1, 1)
    ds = xr.Dataset(
        {
            "tas": (("time", "lat", "lon"), np.full(shape, 30.0)),
            "huss": (("time", "lat", "lon"), np.zeros(shape)),
            "rsds": (("time", "lat", "lon"), np.zeros(shape)),
        },
        coords={"time": times, "lat": [0.0], "lon": [100.0]},
    )
    result = cooling_run.grid_monthly_vdd(ds, 0.0, 0.0, 2.0, 0.0, 0.0, 26.0)
    assert result.sizes["month_index"] == 2
    np.testing.assert_array_equal(result.year, [2001, 2001])
    np.testing.assert_array_equal(result.month, [1, 2])
    np.testing.assert_array_equal(result.days_hum[:, 0, 0], [31, 28])
    np.testing.assert_allclose(result.vdd_hum[:, 0, 0], [124.0, 112.0])


def test_grid_monthly_vdd_dask_and_variable_names(grid_climate: xr.Dataset) -> None:
    from dask.base import is_dask_collection

    params = (0.045, 4.2, 2.7, 1400.0, 0.011, 26.0)
    expected = cooling_run.grid_monthly_vdd(grid_climate, *params)
    renamed = grid_climate.rename(
        {"tas": "temperature", "huss": "humidity", "rsds": "solar"},
    ).chunk({"time": 10, "lat": 1, "lon": 1})
    actual = cooling_run.grid_monthly_vdd(
        renamed, *params, tas="temperature", huss="humidity", rsds="solar",
    )
    assert all(is_dask_collection(actual[name].data) for name in actual)
    xr.testing.assert_allclose(actual.compute(), expected, rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("humidity", [-0.001, 1.0, np.nan, np.inf])
def test_grid_monthly_vdd_rejects_huss(
    grid_climate: xr.Dataset, humidity: float,
) -> None:
    ds = grid_climate.copy(deep=True)
    ds["huss"][0, 0, 0] = humidity
    with pytest.raises(ValueError, match="huss must satisfy"):
        cooling_run.grid_monthly_vdd(
            ds.chunk({"time": 10}), 0.045, 4.2, 2.7, 1400.0, 0.011, 26.0,
        )


@pytest.mark.parametrize(
    ("index", "value"),
    [(i, value) for i in range(6) for value in (np.nan, np.inf)]
    + [(2, 0.0), (2, -1.0), (3, -1.0), (4, -1.0)],
)
def test_grid_monthly_vdd_rejects_parameters(
    grid_climate: xr.Dataset, index: int, value: float,
) -> None:
    params = [0.045, 4.2, 2.7, 1400.0, 0.011, 26.0]
    params[index] = value
    with pytest.raises(ValueError):
        cooling_run.grid_monthly_vdd(grid_climate, *params)


def test_grid_monthly_vdd_spatial_parameters_match_cell_scalars(
    grid_climate: xr.Dataset,
) -> None:
    coords = {"lat": grid_climate.lat, "lon": grid_climate.lon}
    h_values = np.asarray([[1.2, 2.0], [2.7, 3.5], [4.1, 5.0]])
    latent_values = np.asarray([[0.0, 700.0], [1100.0, 1500.0], [1900.0, 2400.0]])
    solar_values = np.asarray([[0.0, 0.02], [0.04, 0.06], [0.08, 0.10]])
    internal_values = np.asarray([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    arrays = [
        xr.DataArray(values, dims=("lat", "lon"), coords=coords).chunk({"lat": 1})
        for values in (solar_values, internal_values, h_values, latent_values)
    ]
    result = cooling_run.grid_monthly_vdd(
        grid_climate.chunk({"time": 10}), *arrays, 0.011, 26.0,
    ).compute()

    for i in range(grid_climate.sizes["lat"]):
        for j in range(grid_climate.sizes["lon"]):
            expected = cooling_run.grid_monthly_vdd(
                grid_climate.isel(lat=[i], lon=[j]),
                float(solar_values[i, j]),
                float(internal_values[i, j]),
                float(h_values[i, j]),
                float(latent_values[i, j]),
                0.011,
                26.0,
            )
            xr.testing.assert_allclose(
                result.isel(lat=[i], lon=[j]),
                expected,
                rtol=0.0,
                atol=1e-9,
            )
    for name in ("days_dry", "days_hum"):
        assert np.issubdtype(result[name].dtype, np.integer)


def test_grid_monthly_vdd_nan_density_masks_all_outputs(
    grid_climate: xr.Dataset,
) -> None:
    rho = xr.DataArray(
        [[np.nan, 1.1], [1.2, 1.25], [1.3, 1.15]],
        dims=("lat", "lon"),
        coords={"lat": grid_climate.lat, "lon": grid_climate.lon},
    ).chunk({"lat": 1})
    flow = rho * 0.5 * 2.4 / 3600.0
    result = cooling_run.grid_monthly_vdd(
        grid_climate, 0.045, 4.2,
        2.0 + flow * 1005.0,
        flow * 2450000.0,
        0.011, 26.0,
    ).compute()
    for name in result:
        assert bool(result[name].isel(lat=0, lon=0).isnull().all())
        assert bool(np.isfinite(result[name].isel(lat=1)).all())


@pytest.mark.parametrize("parameter_index", range(4))
def test_grid_monthly_vdd_each_spatial_parameter_propagates_nan(
    grid_climate: xr.Dataset,
    parameter_index: int,
) -> None:
    parameters = [0.045, 4.2, 2.7, 1400.0]
    values = np.full((3, 2), parameters[parameter_index])
    values[0, 0] = np.nan
    parameters[parameter_index] = xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={"lat": grid_climate.lat, "lon": grid_climate.lon},
    )
    result = cooling_run.grid_monthly_vdd(
        grid_climate, *parameters, 0.011, 26.0,
    )
    assert all(
        bool(result[name].isel(lat=0, lon=0).isnull().all())
        for name in result
    )


@pytest.mark.parametrize(
    ("parameter_index", "invalid"),
    [(index, np.inf) for index in range(4)]
    + [(2, 0.0), (2, -1.0), (3, -1.0)],
)
def test_grid_monthly_vdd_rejects_invalid_spatial_parameters(
    grid_climate: xr.Dataset,
    parameter_index: int,
    invalid: float,
) -> None:
    parameters = [0.045, 4.2, 2.7, 1400.0]
    values = np.full((3, 2), parameters[parameter_index])
    values[0, 0] = invalid
    parameters[parameter_index] = xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={"lat": grid_climate.lat, "lon": grid_climate.lon},
    ).chunk({"lat": 1})
    with pytest.raises(ValueError, match="Invalid"):
        cooling_run.grid_monthly_vdd(
            grid_climate, *parameters, 0.011, 26.0,
        )


def test_grid_monthly_vdd_rejects_misaligned_spatial_parameter(
    grid_climate: xr.Dataset,
) -> None:
    h_value = xr.DataArray(
        np.full((3, 2), 2.7),
        dims=("lat", "lon"),
        coords={"lat": grid_climate.lat, "lon": grid_climate.lon + 0.25},
    )
    with pytest.raises(ValueError, match="match climate lon"):
        cooling_run.grid_monthly_vdd(
            grid_climate, 0.045, 4.2, h_value, 1400.0, 0.011, 26.0,
        )
