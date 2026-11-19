"""Approved scenario engine V1-V5 and integration without external climate."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.retrofit import Performance, apply_package
from src.core.scenario import coverage_t, s2_level_weight, share_A, share_F
from src.data.config import load_assumptions, load_constants
from src.data.envelope import (PerformanceRegistry, envelope_by_vintage,
                               latest_code_performance)
from src.data.scenario import load_scenario_data
from src.run.scenario import ScenarioEngine
from src.run.stock_dynamic import simulate_stock

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/envelope"
ENVELOPE = tuple(RAW / name for name in ("u_value_by_vintage.csv", "n50_by_vintage.csv",
                 "shgc_fshade_by_window_u.csv", "n50_default_by_window_u.csv"))
ASSUMPTIONS = load_assumptions(ROOT / "config/assumptions.yaml")


@pytest.fixture
def data():
    with pytest.warns(UserWarning, match="JPN SHGC"):
        return load_scenario_data(*(RAW / f"scenario_{name}.csv" for name in (
            "performance_levels", "solar_params", "diffusion", "proxy_assignment",
            "retrofit_overrides")), ASSUMPTIONS)


def engine(data, country="KOR", scenario="S2"):
    # Proxy level inheritance is independent of the original stock table.
    source = country if country in set(pd.read_csv(ENVELOPE[0]).iso3) else data.assignment(country)[0]
    if source == "ASEAN5":
        source = "THA"
    vintage = envelope_by_vintage(*ENVELOPE, iso3=source).assign(iso3=country)
    latest = latest_code_performance(*ENVELOPE, iso3=source).assign(iso3=country)
    return ScenarioEngine(country, scenario, data, vintage, latest)


@pytest.mark.parametrize("typed", [False, True])
def test_v1_none_preserves_exact_legacy(typed):
    args = dict(initial_f={"1980s": 4e7, "2010s": 6e7},
                targets={year: 1e8 + (year - 2020) * 1e6 for year in range(2020, 2101, 5)},
                lifetime=30., rr_annual=.02, alpha_max=.5, baseline=False)
    if typed:
        args["type_shares"] = {"single": .3, "multi": .7}
    assert simulate_stock(**args) == simulate_stock(**args, scenario_engine=None)


@pytest.mark.parametrize("year,weights", [(2029, (1, 0, 0)), (2030, (0, 1, 0)),
    (2035, (0, 1, 0)), (2042.5, (0, .5, .5)), (2050, (0, 0, 1)), (2100, (0, 0, 1))])
def test_v2_trajectory(data, year, weights):
    assert s2_level_weight(year, 2030, 2035) == weights
    e = engine(data)
    expected = np.dot(weights, [e.level(level, "single") for level in ("C", "P", "A")])
    assert e.s2_target(year, "single") == pytest.approx(expected)
    # Solar values participate in the same interpolation, not coefficient averaging.
    assert e.s2_target(2042.5, "single").f_shade == .55
    assert e.s2_target(2042.5, "single").alpha_roof == .7


def test_v2_boundaries():
    assert [share_A(t) for t in (2020, 2030, 2035, 2040, 2100)] == [0, 0, .5, 1, 1]
    assert [share_F(t) for t in (2039.99, 2040, 2045, 2050, 2100)] == [0, .5, .75, 1, 1]
    assert [coverage_t(t, 0, 1, 2026, 2037) for t in (2020, 2026, 2031.5, 2037, 2100)] == [0, 0, .5, 1, 1]


@pytest.mark.parametrize("package,changed", [("P1", {"u_window", "shgc", "f_shade"}),
    ("P2", {"u_window", "shgc", "f_shade", "u_roof", "alpha_roof"}),
    ("P3", {"u_window", "shgc", "f_shade", "u_roof", "alpha_roof", "u_wall", "n50"})])
def test_v3_masks(package, changed):
    before = Performance(2, 3, 5, 4, .2, .2, 10, .2)
    target = Performance(.1, .2, 1, .1, .5, .6, .6, .7)
    actual = apply_package(before, target, package, "single", {})
    for name in Performance._fields:
        assert getattr(actual, name) == getattr(target if name in changed else before, name)
    better = before._replace(u_wall=.01, u_roof=.01, u_window=.01, n50=.1)
    actual = apply_package(better, target, package, "single", {})
    for name in ("u_wall", "u_roof", "u_window", "n50", "u_floor"):
        assert getattr(actual, name) == getattr(better, name)


def test_v3_overrides_and_repeat(data):
    before = Performance(2, 3, 5, 4, .7, .65, 10, .7)
    target = Performance(.1, .2, 1, .1, .4, .6, .6, .3)
    for ht, cap in (("single", 1.5), ("multi", 4.8)):
        e = engine(data, "JPN", "S4")
        pid = e.registry.register(before)
        after = e.registry[e.retrofit(pid, 2050, ht)]
        assert after.n50 == cap
        assert after.u_wall == (.5 if ht == "multi" else .15)
        assert after.u_floor == before.u_floor
        assert e.registry[e.retrofit(e.registry.register(after), 2080, ht)] == after
    restricted = apply_package(before, target, "P3", "multi", {"cooling_dominated": True})
    assert restricted == apply_package(before, target, "P2", "multi", {})
    # Better existing insulation/airtightness must survive the retrofit caps.
    better = before._replace(u_wall=.1, n50=.7)
    assert apply_package(better, target, "P3", "multi",
                         {"internal_wall_mf": .5, "n50_cap": 4.8}).n50 == .7
    assert apply_package(better, target, "P3", "multi",
                         {"internal_wall_mf": .5}).u_wall == .1


@pytest.mark.parametrize("scenario", ["S1", "S2", "S3", "S4"])
@pytest.mark.parametrize("country", ["KOR", "THA", "SGP"])
def test_v4_conservation(data, country, scenario):
    e = engine(data, country, scenario)
    args = dict(initial_f={"1980s": 4e7, "2010s": 6e7},
                targets={t: 1e8 + (t - 2020) * 1e6 for t in range(2020, 2101, 5)},
                lifetime=30., rr_annual=.02, alpha_max=.5, baseline=scenario == "S1",
                type_shares={"single": .3, "multi": .7})
    off, _ = simulate_stock(**args)
    on, state = simulate_stock(**args, scenario_engine=e)
    for expected, actual in zip(off, on):
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-6)
    assert sum(state.values()) == pytest.approx(on[-1]["realized_stock_m2"])
    assert all(len(cell) == 4 for cell in state)
    with pytest.raises(ValueError, match="housing-type"):
        simulate_stock(**{k: v for k, v in args.items() if k != "type_shares"}, scenario_engine=e)


def test_registry_and_original_stock(data):
    e = engine(data)
    registry = PerformanceRegistry()
    x = e.registry[e.original["2010s"]]
    assert registry.register(x) == registry.register(x._replace(u_wall=x.u_wall + 1e-8))
    assert registry[registry.register(x)] == x
    assert x.alpha_roof == .7
    original = envelope_by_vintage(*ENVELOPE, iso3="KOR").set_index("vintage").loc["2010s"]
    assert x.f_shade == original.f_shade
    assert x.u_wall == original.u_walls


@pytest.mark.parametrize("country", ["KOR", "JPN", "CHN", "IND", "SGP", "MYS", "IDN", "THA", "VNM", "PHL",
    "TWN", "HKG", "MAC", "MNG", "PRK", "KHM", "LAO", "MMR", "TLS", "BRN", "BGD", "PAK", "LKA", "NPL", "BTN", "AFG"])
def test_v5_2050_monotonic(data, country):
    means = []
    for scenario in ("S1", "S2", "S3", "S4"):
        e = engine(data, country, scenario)
        # Both housing types must independently satisfy the ladder.
        means.append([sum(share * np.array(e.registry[pid]) for share, pid in e.new_build(2050, ht))
                      for ht in ("single", "multi")])
    values = np.asarray(means)
    assert (np.diff(values[:, :, [0, 1, 2, 3, 6]], axis=0) <= 1e-12).all()


@pytest.mark.parametrize("scenario", ["S1", "S2"])
@pytest.mark.parametrize("ht", ["single", "multi"])
def test_ind_proxy_new_build_uses_uncovered_vector(data, scenario, ht):
    e = engine(data, "BGD", scenario)
    assert e.table == "IND" and e.proxy
    assert e.coverage(2030, ht) == 0
    expected = e.level("C", ht)._replace(
        u_wall=1.4, u_roof=1.8, u_window=5.3, shgc=.70)
    cohorts = e.new_build(2030, ht)
    assert len(cohorts) == 1
    share, pid = cohorts[0]
    assert share == 1.0
    assert e.registry[pid] == pytest.approx(expected)


def test_coverage_proxy_sgp_and_china(data):
    assert engine(data).coverage(2050, "single") == .65
    ind = engine(data, "IND", "S1")
    assert ind.registry[ind.new_build(2026, "single")[0][1]].u_roof == 1.8
    assert ind.registry[ind.new_build(2037, "single")[0][1]].u_roof == 1.2
    for country in ("THA", "BGD", "TWN", "KHM"):
        e = engine(data, country)
        assert e.coverage(2050, "single") == 0
        if e.proxy:
            assert "unverified" in e.rationale
            assert e.s2_target(2035, "single") == e.level("C", "single")
            assert e.coverage(2050, "multi") == 0
    e = engine(data, "KHM")
    assert e.level("C", "single") == e.level("C", "multi")
    sgp = engine(data, "SGP")
    cohorts = sgp.new_build(2030, "single")
    assert [share for share, _ in cohorts] == pytest.approx([.8, .2])
    assert sgp.registry[cohorts[0][1]] == sgp.level("A", "single")
    assert sgp.registry[cohorts[1][1]] == sgp.level("C", "single")
    assert sgp.s2_target(2042.5, "single", no_policy=True).alpha_roof == pytest.approx(.5)
    chn = engine(data, "CHN")
    before = Performance(2, 3, 5, 4, .7, .65, 10, .7)
    after = chn.registry[chn.retrofit(chn.registry.register(before), 2050, "single")]
    assert after.u_wall == .25 and after.n50 == 1


def test_country_kernels_aggregate_by_type_pid(data, monkeypatch):
    from src.run import cooling
    e = engine(data)
    pid = e.original["2010s"]
    stock = {("1980s", "original", "single", pid): 4e7,
             ("2010s", "original", "single", pid): 3e7,
             ("2010s", "original", "multi", pid): 3e7}
    monkeypatch.setattr(cooling, "_state_at", lambda *a, **k: stock)
    monkeypatch.setattr(cooling, "floor_area_targets", lambda *a: {2020: 1e8})
    monkeypatch.setattr(cooling, "initial_stock", lambda *a: {"2010s": 1e8})
    calls = []
    original = cooling.monthly_vdd
    def record(*a, **k):
        calls.append(a)
        return original(*a, **k)
    monkeypatch.setattr(cooling, "monthly_vdd", record)
    assumptions = {**ASSUMPTIONS, "building": {"housing_type": {"enabled": True}}}
    drivers = pd.DataFrame({"year": [2020], "pop": [1e6]})
    gains = pd.DataFrame({"iso3": ["KOR"], "ssp": ["SSP2"], "year": [2020], "g_light": [2.], "g_app": [3.]})
    climate = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=2),
                            "tas": [20., 30.], "huss": [.01, .02], "rsds": [100., 200.]})
    result = cooling.cooling_demand_country("KOR", "SSP2", [2020], climate, drivers, pd.DataFrame(), 1.,
        pd.DataFrame({"iso3": ["KOR"]}), ENVELOPE,
        (RAW / "asia_country_typology_ratios.csv", RAW / "foong_et_al_2025_gfa.csv"),
        load_constants(ROOT / "config/constants.yaml"), assumptions, gains, scenario_engine=e)
    assert len(calls) == 2
    assert result.iloc[0].floor_m2 == 1e8
    assert result.iloc[0].demand_hum_twh > 0


@pytest.mark.parametrize("scenario", ["S1", "S2", "S3", "S4"])
def test_grid_engine_rates_and_aggregation(data, monkeypatch, scenario):
    from scripts import run_grid_vdd as grid
    from src.data import building_stock
    from src.run import cooling, stock_dynamic
    captured = []
    def stock_at(*args, **options):
        captured.append((args[4:6], options))
        e = options["scenario_engine"]
        pid = e.original["2010s"]
        return {("1980s", "original", "single", pid): 4e7,
                ("2010s", "original", "single", pid): 3e7,
                ("2010s", "original", "multi", pid): 3e7}
    monkeypatch.setattr(cooling, "_state_at", stock_at)
    monkeypatch.setattr(stock_dynamic, "floor_area_targets", lambda d, l, g, years: {t: 1e8 for t in years})
    monkeypatch.setattr(building_stock, "initial_stock", lambda *a: {"2010s": 1e8})
    frame = pd.DataFrame({"iso3": ["KOR"], "ssp": ["SSP2"], "year": [2050],
                          "pop": [1e6], "g_light": [2.], "g_app": [3.]})
    inputs = dict(constants=load_constants(ROOT / "config/constants.yaml"),
                  assumptions={**ASSUMPTIONS, "building": {"housing_type": {"enabled": True}}},
                  drivers=frame, land=frame, shares=frame, gains=frame,
                  gamma=pd.Series({"KOR": 1.}), envelope_paths=ENVELOPE,
                  geometry_paths=(RAW / "asia_country_typology_ratios.csv", RAW / "foong_et_al_2025_gfa.csv"),
                  scenario_data=data)
    states = grid.prepare_country("KOR", "SSP2", [2050], inputs, scenario=scenario)[2050][1]
    assert len(states) == 2
    assert sorted(area for _, area, _ in states) == [3e7, 7e7]
    assert captured[0][0] == ((0., .373) if scenario == "S1" else (.025, 1.))
    assert captured[0][1]["scenario_engine"].scenario == scenario


def test_engine_tag_required_and_baseline_name_unchanged(monkeypatch):
    from scripts import run_scenarios_grid as grid
    args = ["--out-root", "out", "--climate-root", "climate", "--gpkg", "countries.gpkg"]
    with pytest.raises(SystemExit):
        grid.main(args + ["--scenarios", "S1", "--dry-run"])
    seen = []
    monkeypatch.setattr(grid, "plan_runs", lambda a, m: seen.append(a) or [])
    assert grid.main(args + ["--scenarios", "Baseline", "--dry-run"]) == 0
    assert grid.output_path(seen[0], "Baseline", "ssp245", "gfdl-esm4").name == "Baseline_ssp245_gfdl-esm4.nc"


CLAMP_COLUMNS = dict(u_wall="u_walls", u_roof="u_roof", u_window="u_windows",
                     shgc="shgc", f_shade="f_shade", n50="n50")


@pytest.mark.parametrize("country,expected", [
    ("KOR", {"shgc": (.45, .35), "f_shade": (.65, .55)}),
    ("JPN", {"shgc": (.50, .45), "n50": (2., 1.5), "f_shade": (.65, .60)}),
    ("CHN", {"f_shade": (.65, .60)}),
    *[(country, {}) for country in ("IND", "SGP", "MYS", "IDN", "THA", "VNM", "PHL")],
])
def test_c_clamps_match_audit_and_levels_are_bounded(data, country, expected):
    e = engine(data, country)
    for ht in ("single", "multi"):
        raw = data.level(country, "C", ht, e.u_floor)
        current = e.level("C", ht)
        assert current == raw._replace(**{k: v[1] for k, v in expected.items()})
        assert e.c_level_clamps[ht] == {
            k: {"raw": before, "effective": after} for k, (before, after) in expected.items()
        }
        for level in ("P", "A", "F"):
            if (e.table, level) not in data.levels.index:
                continue
            raw_level = data.level(country, level, ht, e.u_floor)
            actual = e.level(level, ht)
            assert actual == raw_level._replace(**{
                name: min(getattr(raw_level, name), getattr(current, name))
                for name in CLAMP_COLUMNS
            })
    if country == "JPN":
        assert e.level("P", "single").shgc == .45


@pytest.mark.parametrize("country,source", [("IND", "IND"), ("THA", "THA"),
                                           ("TWN", "JPN"), ("KHM", "THA")])
@pytest.mark.parametrize("own_row", [False, True])
def test_own_country_clamps_and_uncovered_vectors(data, country, source, own_row):
    vintage = envelope_by_vintage(*ENVELOPE, iso3=source).assign(iso3=country)
    stock_latest = latest_code_performance(*ENVELOPE, iso3=source).assign(iso3=country)
    # Include a different country's row to catch accidental proxy/group lookup.
    own = stock_latest.assign(iso3=country if own_row else source + "_other")
    for column in CLAMP_COLUMNS.values():
        own[column] = .1
    own["u_floor"] = .01
    for scenario in ("S1", "S2", "S3", "S4"):
        e = ScenarioEngine(country, scenario, data, vintage, stock_latest,
                           latest_country_table=own)
        for ht in ("single", "multi"):
            raw = data.level(country, "C", ht, e.u_floor)
            expected = raw._replace(**{k: .1 for k in CLAMP_COLUMNS}) if own_row else raw
            assert e.level("C", ht) == expected
            assert set(e.c_level_clamps[ht]) == (set(CLAMP_COLUMNS) if own_row else set())
            for level in ("A", "F"):
                actual = e.level(level, ht)
                assert all(getattr(actual, k) <= getattr(expected, k) for k in CLAMP_COLUMNS)
                assert actual.u_floor == raw.u_floor
                assert actual.alpha_roof == data.level(country, level, ht, e.u_floor).alpha_roof
            if scenario in ("S1", "S2") and (country == "IND" or
                    (e.table == "ASEAN5" and (ht == "single" or e.landed))):
                uncovered = (raw._replace(**data.settings["uncovered"]["IND"])
                             if country == "IND" else raw)
                cohorts = e.new_build(2026, ht)
                assert len(cohorts) == 1
                share, pid = cohorts[0]
                assert share == 1.
                assert e.registry[pid] == pytest.approx(uncovered)


@pytest.mark.parametrize("borrowed,own_row", [(False, True), (True, False), (True, True)])
def test_grid_c_clamp_provenance(data, monkeypatch, borrowed, own_row):
    import json
    import xarray as xr
    from scripts import run_scenarios_grid as grid
    from src.data import building_stock, envelope
    from src.run import cooling, stock_dynamic

    frame = pd.DataFrame({"iso3": ["KOR"], "ssp": ["SSP2"], "year": [2020],
                          "pop": [1e6], "g_light": [2.], "g_app": [3.]})
    inputs = dict(constants=load_constants(ROOT / "config/constants.yaml"),
                  assumptions=ASSUMPTIONS, drivers=frame, land=frame, shares=frame,
                  gains=frame, gamma=pd.Series({"KOR": 1.}), envelope_paths=ENVELOPE,
                  geometry_paths=(RAW / "asia_country_typology_ratios.csv",
                                  RAW / "foong_et_al_2025_gfa.csv"))
    if borrowed:
        inputs["envelope_proxies"] = {"KOR": "JPN"}
    latest_code = envelope.latest_code_performance
    def latest(*args, **kwargs):
        result = latest_code(*args, **kwargs)
        return result if own_row else result.loc[~result.iso3.eq("KOR")]
    monkeypatch.setattr(envelope, "latest_code_performance", latest)
    monkeypatch.setattr(grid.baseline, "prepare_frozen_inputs", lambda *a: (
        inputs, {"SSP2": {}}, {"SSP2": {}}, inputs.get("envelope_proxies", {})))
    monkeypatch.setattr(stock_dynamic, "floor_area_targets",
                        lambda d, l, g, years: {t: 1e8 for t in years})
    monkeypatch.setattr(building_stock, "initial_stock", lambda *a: {"2010s": 1e8})
    engines = []
    def stock_at(*args, **kwargs):
        e = kwargs["scenario_engine"]
        engines.append(e)
        return {("2010s", "original", "single", e.original["2010s"]): 1e8}
    monkeypatch.setattr(cooling, "_state_at", stock_at)
    args = grid.build_parser().parse_args([
        "--out-root", "out", "--climate-root", "climate", "--gpkg", "countries.gpkg",
        "--repo-data", str(ROOT / "data"), "--scenarios", "S1,S2,S3,S4", "--years", "2020"])
    mask = xr.DataArray([[1]], dims=("lat", "lon"), coords={"lat": [0.], "lon": [100.]},
                        attrs={"iso3_order": ["KOR"]})
    _, _, metadata = grid.prepare_fields(args, "SSP2", ["KOR"], mask, None)
    assert len(engines) == 4
    expected = ({"shgc": {"raw": .45, "effective": .35},
                 "f_shade": {"raw": .65, "effective": .55}} if own_row else {})
    assert json.loads(metadata["c_level_clamps"]) == {
        "KOR": {ht: expected for ht in ("single", "multi")}
    }
    for e in engines:
        assert e.c_level_clamps == json.loads(metadata["c_level_clamps"])["KOR"]
        assert e.u_floor == latest_code(*ENVELOPE, iso3="JPN" if borrowed else "KOR").iloc[0].u_floor
