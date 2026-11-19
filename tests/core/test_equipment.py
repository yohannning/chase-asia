"""AC equipment cohort module (PROPOSE 2026-11-04 ac_equipment_module)."""
import importlib.util
import math
from pathlib import Path

import pandas as pd
import pytest

from src.core import equipment as eq

ROOT = Path(__file__).resolve().parents[2]
EFF = {"historic_growth": .015, "autonomous_growth": .01,
       "cop_targets": {2030: 6.0, 2040: 7.5}, "cop_max": 9.0, "cop_stock_ref": 2.6}
REF = {"low_gwp_year": 2030, "low_gwp_ramp_years": 3, "lifecycle_start": 2025,
       "lifecycle_full": 2035, "leak_factor": .5, "recovery_target": .6}
BASE_RATES = {"initial_leak": .005, "operating_leak": .035, "eol_remaining": .8, "recovery": .2}
MIX = {"R22": .3, "R410A": .5, "R32": .19, "R290": .01}


def reference(year):
    return MIX if year < 2030 else {"R22": 0, "R410A": .1, "R32": .6, "R290": .3}


def test_weibull_mean_lifetime():
    step = .01
    mean = sum(eq.survival(a * step, 12.5, 2.0) * step for a in range(1, 20000))
    assert mean == pytest.approx(12.5, rel=1e-3)
    assert eq.survival(-1, 12.5, 2) == 1.0 and eq.survival(0, 12.5, 2) == 1.0


@pytest.mark.parametrize("growth", [0.0, .05, -.02])
def test_initial_sales_reproduce_stock(growth):
    sales = eq.initial_sales(1e6, 2020, 12.5, 2.0, growth)
    assert max(sales) == 2020 and min(sales) == 1980
    alive = sum(units * eq.survival(2020 - tau, 12.5, 2.0) for tau, units in sales.items())
    assert alive == pytest.approx(1e6)
    if growth > 0:
        assert sales[2020] > sales[2010] > sales[2000]


def test_cop_levels():
    args = (3.0, 2022, EFF)
    assert eq.cop_new(2010, "A2", *args) == pytest.approx(3.0 * 1.015 ** -12)
    for level in ("A0", "A1", "A2", "A3"):  # Identical history.
        assert eq.cop_new(2022, level, *args) == pytest.approx(3.0)
    assert eq.cop_new(2040, "A0", *args) == 2.6
    assert eq.cop_new(2026, "A2", *args) == pytest.approx(4.5)
    assert eq.cop_new(2030, "A2", *args) == pytest.approx(6.0)
    assert eq.cop_new(2035, "A3", *args) == pytest.approx(6.75)
    assert eq.cop_new(2060, "A2", *args) == pytest.approx(7.5)
    # A country above the target keeps its own (A1) path.
    assert eq.cop_new(2030, "A2", 6.4, 2022, EFF) == pytest.approx(6.4 * 1.01 ** 8)
    for year in range(2023, 2101, 7):
        assert eq.cop_new(year, "A2", *args) >= eq.cop_new(year, "A1", *args) - 1e-12
        assert eq.cop_new(year, "A3", *args) <= 9.0
    with pytest.raises(ValueError):
        eq.cop_new(2030, "A9", *args)


def test_recovery_path():
    path = {2022: .2, 2030: .5, 2040: .8}
    assert eq.recovery_path(2020, path) == .2
    assert eq.recovery_path(2026, path) == pytest.approx(.35)
    assert eq.recovery_path(2035, path) == pytest.approx(.65)
    assert eq.recovery_path(2080, path) == .8


def test_vintage_lifetime_and_early_replacement_balance():
    years = range(2020, 2061)
    target = {y: 1e6 for y in years}
    charge = {"R22": .25, "R410A": .25, "R32": .225, "R290": .1}
    gwp = {"R22": 1960, "R410A": 2256, "R32": 771, "R290": .02}
    hist = eq.initial_sales(1e6, 2020, 8.0, 2.0, .05, delay=.2)
    mix = lambda tau: {"R22": 0, "R410A": 1, "R32": 0, "R290": 0} if tau < 2030 else {"R22": 0, "R410A": 0, "R32": 0, "R290": 1}
    attr = lambda tau: (3.0, 3.5, mix(tau))
    life = lambda tau: 8.0 if tau < 2020 else 10.0 if tau < 2030 else 15.0
    early = {"start_year": 2030, "cap_share": .03, "refrigerants": ("R22", "R410A"), "recovery": .9}
    base = eq.simulate(list(years), target, hist, attr, lambda y: BASE_RATES, charge, gwp, 8.0, 2.0, .2, lifetime=life)
    a3 = eq.simulate(list(years), target, hist, attr, lambda y: BASE_RATES, charge, gwp, 8.0, 2.0, .2,
                     lifetime=life, early=early)
    for prev, row in zip(a3, a3[1:]):
        assert row["stock_units"] == pytest.approx(target[row["year"]])
        assert row["stock_units"] == pytest.approx(prev["stock_units"] + row["new_units"]
                                                   - row["retired_units"] - row["early_replaced_units"])
        assert row["early_replaced_units"] <= .03 * prev["stock_units"] * 1.0001 + 1e-6
    r = {x["year"]: x for x in a3}
    b = {x["year"]: x for x in base}
    assert r[2029]["early_replaced_units"] == 0 and r[2030]["early_replaced_units"] > 0
    assert r[2035]["bank_R410A_kg"] < b[2035]["bank_R410A_kg"]
    assert r[2035]["new_units"] > b[2035]["new_units"]
    assert r[2030]["leak_early_kg"] == pytest.approx(r[2030]["early_replaced_units"] * 3.5 * .25 * .8 * .1)


def test_refrigerant_levels():
    for level in ("R0", "R1", "R2", "R3"):
        for year in (2015, 2022, 2030, 2031, 2032, 2050):
            assert sum(eq.refrigerant_mix(year, level, reference, 2022, REF).values()) == pytest.approx(1)
    assert eq.refrigerant_mix(2050, "R0", reference, 2022, REF) == pytest.approx(MIX)
    assert eq.refrigerant_mix(2050, "R1", reference, 2022, REF)["R290"] == pytest.approx(.3)
    assert eq.refrigerant_mix(2029, "R2", reference, 2022, REF) == pytest.approx(MIX)
    assert eq.refrigerant_mix(2030, "R2", reference, 2022, REF)["R290"] == pytest.approx(.3 + .7 / 3)
    assert eq.refrigerant_mix(2032, "R2", reference, 2022, REF)["R290"] == pytest.approx(1.0)


def test_lifecycle_rates():
    assert eq.lifecycle_rates(2050, "R2", BASE_RATES, REF) == pytest.approx(BASE_RATES)
    full = eq.lifecycle_rates(2035, "R3", BASE_RATES, REF)
    assert full["operating_leak"] == pytest.approx(.0175) and full["recovery"] == pytest.approx(.6)
    assert eq.lifecycle_rates(2025, "R3", BASE_RATES, REF) == pytest.approx(BASE_RATES)


def _run(target, attributes, rates=lambda y: BASE_RATES, years=range(2020, 2061)):
    charge = {"R22": .37, "R410A": .37, "R32": .34, "R290": .15}
    gwp = {"R22": 1960, "R410A": 2256, "R32": 771, "R290": .02}
    history = eq.initial_sales(target[2020], 2020, 12.5, 2.0, .05)
    return eq.simulate(list(years), target, history, attributes, rates, charge, gwp, 12.5, 2.0)


def test_stock_tracks_target_and_flows_balance():
    target = {y: 1e6 * (1 + .03 * (y - 2020)) for y in range(2020, 2061)}
    rows = _run(target, lambda tau: (3.0, 3.5, MIX))
    for prev, row in zip(rows, rows[1:]):
        assert row["stock_units"] == pytest.approx(target[row["year"]])
        assert row["stock_units"] == pytest.approx(prev["stock_units"] + row["new_units"] - row["retired_units"])
    assert all(r["cop_stock"] == pytest.approx(3.0) for r in rows)
    r = rows[-1]
    assert r["capacity_kw"] == pytest.approx(3.5 * r["stock_units"])
    assert r["bank_kg"] == pytest.approx(sum(r[f"bank_{k}_kg"] for k in eq.REFRIGERANTS))
    assert r["bank_R22_kg"] == pytest.approx(r["stock_units"] * 3.5 * .37 * .3)


def test_shrinking_target_never_sells_negative():
    target = {y: 1e6 * max(.2, 1 - .05 * (y - 2020)) for y in range(2020, 2061)}
    rows = _run(target, lambda tau: (3.0, 3.5, MIX))
    assert all(r["new_units"] >= 0 for r in rows)
    assert any(r["stock_units"] > target[r["year"]] + 1 for r in rows)  # Stock lags a falling target.


def test_cop_stock_is_capacity_weighted_harmonic_mean():
    target = {y: 1e6 for y in range(2020, 2061)}
    rows = _run(target, lambda tau: (2.0, 2.0, MIX) if tau <= 2020 else (6.0, 4.0, MIX))
    r = rows[-1]
    old = sum(u * eq.survival(2060 - t, 12.5, 2.0) for t, u in eq.initial_sales(1e6, 2020, 12.5, 2.0, .05).items())
    new = r["stock_units"] - old
    expected = (old * 2 + new * 4) / (old * 2 / 2.0 + new * 4 / 6.0)
    assert r["cop_stock"] == pytest.approx(expected)
    assert 2.0 < r["cop_stock"] < 6.0


def test_emissions_by_stage():
    target = {y: 1e6 for y in range(2020, 2031)}
    rows = _run(target, lambda tau: (3.0, 3.5, {"R22": 0, "R410A": 1, "R32": 0, "R290": 0}),
                years=range(2020, 2031))
    r = rows[-1]
    assert r["leak_operating_kg"] == pytest.approx(r["bank_kg"] * .035)
    assert r["leak_initial_kg"] == pytest.approx(r["new_units"] * 3.5 * .37 * .005)
    assert r["leak_eol_kg"] == pytest.approx(r["retired_units"] * 3.5 * .37 * .8 * .8)
    total = r["leak_initial_kg"] + r["leak_operating_kg"] + r["leak_eol_kg"]
    assert r["ghg_ref_tco2e"] == pytest.approx(total * 2256 / 1000)


def test_reproduces_legacy_module_with_legacy_inputs():
    """Seed the base year as one cohort and use per-unit charge, as legacy did."""
    spec = importlib.util.spec_from_file_location("legacy_ref", ROOT / "tests/fixtures/legacy_refrigerant_emissions.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    years = list(range(2020, 2041))
    units = {y: 1e6 * (1 + .04 * (y - 2020)) for y in years}
    inputs = pd.DataFrame({"ssp": "ssp245", "building_scenario": "S0", "iso3": "THA", "year": years,
                           "population": [units[y] for y in years], "household_size": 1.0,
                           "ac_penetration": 1.0, "units_per_owning_household": 1.0})
    charge_unit = {"R22": .49, "R410A": .476, "R32": .343, "R290": .3395}
    gwp = {"R22": 1960, "R410A": 2256, "R32": 771, "R290": .02}
    technology = pd.DataFrame([{"refrigerant": k, "charge_kg_per_unit": charge_unit[k], "mean_lifetime_years": 12.5,
                                "weibull_shape": 2.0, "initial_leak_rate": .005, "annual_operational_leak_rate": .035,
                                "eol_remaining_fraction": .8, "gwp100": gwp[k]} for k in eq.REFRIGERANTS])
    shares = pd.DataFrame([{"iso3": "THA", "year": y, "refrigerant": k, "new_sales_share": reference(y)[k]}
                           for y in years for k in eq.REFRIGERANTS])
    recovery = pd.DataFrame({"iso3": "THA", "year": years, "recovery_rate": .2})
    _, aggregate = legacy.run_model(inputs, technology, shares, recovery)
    rows = eq.simulate(years, units, {2020: units[2020]}, lambda tau: (3.0, 1.0, reference(tau)),
                       lambda y: BASE_RATES, charge_unit, gwp, 12.5, 2.0)
    ours = pd.DataFrame(rows).set_index("year")
    theirs = aggregate.set_index("year")
    for year in years:
        assert ours.loc[year, "stock_units"] == pytest.approx(theirs.loc[year, "total_ac_stock_units"])
        assert ours.loc[year, "bank_kg"] == pytest.approx(theirs.loc[year, "total_refrigerant_bank_kg"])
        assert ours.loc[year, "ghg_ref_tco2e"] / 1e6 == pytest.approx(
            theirs.loc[year, "total_refrigerant_emissions_mtco2eq"])


def test_simulate_validates_inputs():
    with pytest.raises(ValueError, match="consecutive"):
        eq.simulate([2020, 2022], {2020: 1, 2022: 1}, {2020: 1}, lambda t: (3, 3.5, MIX),
                    lambda y: BASE_RATES, dict.fromkeys(eq.REFRIGERANTS, .3), dict.fromkeys(eq.REFRIGERANTS, 1), 12.5, 2)
    with pytest.raises(ValueError, match="history"):
        eq.simulate([2020, 2021], {2020: 1, 2021: 1}, {2019: 1}, lambda t: (3, 3.5, MIX),
                    lambda y: BASE_RATES, dict.fromkeys(eq.REFRIGERANTS, .3), dict.fromkeys(eq.REFRIGERANTS, 1), 12.5, 2)


def test_runner_on_repository_data(tmp_path):
    from src.run import equipment as run
    out = tmp_path / "eq.csv"
    assert run.main(["--ssps", "SSP2", "--countries", "THA,JPN", "--levels", "A0,A1,A2,A3",
                     "--out", str(out)]) == 0
    frame = pd.read_csv(out)
    assert set(frame.iso3) == {"THA", "JPN"} and frame.year.min() == 2010
    assert frame[~frame.spin_up].year.min() == 2020 and frame.year.max() == 2100
    assert frame[["stock_units", "cop_stock", "bank_kg", "ghg_ref_tco2e"]].notna().all().all()
    tha = frame[frame.iso3.eq("THA")].set_index(["level", "year"])
    for level in ("A0", "A2", "A3"):  # Levels coincide up to the reference year.
        assert tha.loc[(level, 2022), "cop_stock"] == pytest.approx(tha.loc[("A1", 2022), "cop_stock"])
    assert tha.loc[("A2", 2050), "cop_stock"] > tha.loc[("A1", 2050), "cop_stock"] > tha.loc[("A0", 2050), "cop_stock"]
    assert tha.loc[("A3", 2040), "ghg_ref_tco2e"] < tha.loc[("A2", 2040), "ghg_ref_tco2e"] \
        < tha.loc[("A1", 2040), "ghg_ref_tco2e"] < tha.loc[("A0", 2040), "ghg_ref_tco2e"]
    assert tha.loc[("A3", 2035), "early_replaced_units"] > 0 == tha.loc[("A2", 2035), "early_replaced_units"]


def test_cop_old_anchor_ramps_linearly_to_reference():
    params = {**EFF, "cop_old": 3.2, "cop_old_year": 2018}
    assert eq.cop_new(2018, "A1", 6.4, 2022, params) == pytest.approx(3.2)
    assert eq.cop_new(2020, "A1", 6.4, 2022, params) == pytest.approx(4.8)
    assert eq.cop_new(2022, "A1", 6.4, 2022, params) == pytest.approx(6.4)
    assert eq.cop_new(2008, "A1", 6.4, 2022, params) == pytest.approx(3.2 * 1.015 ** -10)
    assert eq.cop_new(2030, "A1", 6.4, 2022, params) == pytest.approx(eq.cop_new(2030, "A1", 6.4, 2022, EFF))


def test_cohort_history_keeps_profile_and_matches_base_stock():
    installs = {2010: 10.0, 2011: 2.0, 2012: -1.0, 2020: 3.0}
    hist = eq.cohort_history(installs, 2020, 100.0, 8.0, 4.212)
    assert hist[2012] == 0.0
    assert math.isclose(hist[2011] / hist[2010], 0.2)
    alive = sum(v * eq.survival(2020 - y, 8.0, 4.212) for y, v in hist.items())
    assert math.isclose(alive, 100.0)
    assert max(hist) == 2020


def test_delayed_weibull_mean_and_scale():
    assert math.isclose(eq.weibull_scale(8.0, 2.0, 0.2), 7.8 / math.gamma(1.5))
    assert round(eq.weibull_scale(8.0, 2.0, 0.2), 2) == 8.80
    assert eq.survival(0.2, 8.0, 2.0, 0.2) == 1.0
    step = 0.01
    mean = sum(eq.survival(a * step, 8.0, 2.0, 0.2) * step for a in range(1, 20000))
    assert abs(mean - 8.0) < 0.02


def test_low_gwp_target_mix_keeps_r32_share():
    ref = lambda y: {"R22": 0.0, "R410A": 0.2, "R32": 0.8, "R290": 0.0}
    params = {"low_gwp_year": 2030, "low_gwp_ramp_years": 3, "low_gwp_target_mix": {"R290": 0.9, "R32": 0.1}}
    full = eq.refrigerant_mix(2040, "R2", ref, 2022, params)
    assert full["R290"] == pytest.approx(0.9) and full["R32"] == pytest.approx(0.1) and full["R410A"] == 0.0
    assert eq.refrigerant_mix(2028, "R2", ref, 2022, params)["R290"] == 0.0
    default = eq.refrigerant_mix(2040, "R2", ref, 2022, {"low_gwp_year": 2030, "low_gwp_ramp_years": 3})
    assert default["R290"] == pytest.approx(1.0)
