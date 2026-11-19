"""Goal 2 variants (PROPOSE 2026-11-04): U-only, technical ceiling, n50 switch."""
from copy import deepcopy
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from src.core.retrofit import Performance, apply_package
from src.data.config import load_assumptions, renovation_params
from src.data.envelope import envelope_by_vintage, latest_code_performance
from src.data.scenario import load_scenario_data
from src.run.scenario import ScenarioEngine, parse_scenario
from src.run.stock_dynamic import simulate_stock

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/envelope"
ENVELOPE = tuple(RAW / name for name in ("u_value_by_vintage.csv", "n50_by_vintage.csv",
                 "shgc_fshade_by_window_u.csv", "n50_default_by_window_u.csv"))
ASSUMPTIONS = load_assumptions(ROOT / "config/assumptions.yaml")
LEAKY = Performance(2.0, 3.3, 5.8, 2.4, .7, .65, 15.0, .7)


def scenario_data(switch=None):
    assumptions = deepcopy(ASSUMPTIONS)
    if switch is not None:
        assumptions["scenario"]["cooling_dominated_n50_retrofit"] = switch
    with pytest.warns(UserWarning, match="JPN SHGC"):
        return load_scenario_data(*(RAW / f"scenario_{name}.csv" for name in (
            "performance_levels", "solar_params", "diffusion", "proxy_assignment",
            "retrofit_overrides")), assumptions)


def engine(data, country, scenario):
    source = country if country in set(pd.read_csv(ENVELOPE[0]).iso3) else data.assignment(country)[0]
    if source == "ASEAN5":
        source = "THA"
    vintage = envelope_by_vintage(*ENVELOPE, iso3=source).assign(iso3=country)
    latest = latest_code_performance(*ENVELOPE, iso3=source).assign(iso3=country)
    return ScenarioEngine(country, scenario, data, vintage, latest)


def vectors(e, cohorts):
    return [(share, e.registry[pid]) for share, pid in cohorts]


@pytest.mark.parametrize("name,expected", [
    ("S1", ("S1", False)), ("S4", ("S4", False)), ("S3U", ("S3", True)),
    ("TC", ("TC", False)), ("TCU", ("TC", True)),
])
def test_parse_scenario(name, expected):
    assert parse_scenario(name) == expected


@pytest.mark.parametrize("name", ["S5", "Baseline", "SU", "TCUU", "s1"])
def test_parse_scenario_rejects(name):
    with pytest.raises(ValueError, match="Unknown engine scenario"):
        parse_scenario(name)


def test_assumptions_map_every_variant():
    params = ASSUMPTIONS["renovation"]["scenario_params"]
    for base, rate in (("S1", "Baseline"), ("S2", "TEP"), ("S3", "TEP"), ("S4", "TEP"), ("TC", "TC")):
        assert params[base] == params[base + "U"] == rate
    assert ASSUMPTIONS["renovation"]["scenarios"]["TC"] == {
        "rr_annual": 0.03, "alpha_max": 1.0, "start_year": 2030, "before": "S1"}


@pytest.mark.parametrize("country", ["KOR", "JPN", "IND", "THA", "SGP"])
@pytest.mark.parametrize("base", ["S1", "S2", "S3", "S4", "TC"])
@pytest.mark.parametrize("year", [2030, 2045, 2060])
def test_u_only_new_build_keeps_u_caps_n50(country, base, year):
    data = scenario_data()
    full, frozen = engine(data, country, base), engine(data, country, base + "U")
    c_n50 = {ht: frozen.level("C", ht).n50 for ht in ("single", "multi")}
    for ht in ("single", "multi"):
        a = sorted(vectors(full, full.new_build(year, ht)), key=lambda x: x[1])
        b = vectors(frozen, frozen.new_build(year, ht))
        assert sum(s for s, _ in b) == pytest.approx(1.0)
        for share, vector in b:
            assert vector.n50 >= c_n50[ht] - 1e-12
        # Same cohorts apart from n50 (duplicates may merge after the n50 cap).
        stripped = {}
        for share, vector in a:
            key = vector._replace(n50=max(vector.n50, c_n50[ht]))
            stripped[key] = stripped.get(key, 0.0) + share
        assert {v: pytest.approx(s) for v, s in stripped.items()} == {v: s for s, v in b}


@pytest.mark.parametrize("country", ["KOR", "JPN", "IND", "THA"])
@pytest.mark.parametrize("base", ["S1", "S2", "S3", "S4", "TC"])
def test_u_only_retrofit_keeps_n50(country, base):
    data = scenario_data()
    full, frozen = engine(data, country, base), engine(data, country, base + "U")
    for ht in ("single", "multi"):
        a = full.registry[full.retrofit(full.registry.register(LEAKY), 2050, ht)]
        b = frozen.registry[frozen.retrofit(frozen.registry.register(LEAKY), 2050, ht)]
        assert b.n50 == LEAKY.n50
        assert b == a._replace(n50=LEAKY.n50)


@pytest.mark.parametrize("country", ["KOR", "JPN", "CHN", "IND", "THA", "SGP"])
def test_technical_ceiling_reaches_frontier(country):
    e = engine(scenario_data(), country, "TC")
    assert e.coverage(2035, "single") == 1.0
    for ht in ("single", "multi"):
        f_level = e.level("F", ht)
        assert vectors(e, e.new_build(2035, ht)) == [(1.0, f_level)]
        after = e.registry[e.retrofit(e.registry.register(LEAKY), 2035, ht)]
        # Every component, no internal-wall or n50 reach caps, also when cooling-dominated.
        assert after == apply_package(LEAKY, f_level, "P3", ht, {})
        assert after.n50 == f_level.n50 and after.u_wall == min(LEAKY.u_wall, f_level.u_wall)


@pytest.mark.parametrize("ht,cap", [("single", 1.5), ("multi", 4.8)])
def test_cooling_dominated_n50_switch(ht, cap):
    off, on = scenario_data(switch=[]), scenario_data(switch=["S3", "S4"])
    for scenario, level in (("S3", "A"), ("S4", "F")):
        e_off, e_on = engine(off, "THA", scenario), engine(on, "THA", scenario)
        a = e_off.registry[e_off.retrofit(e_off.registry.register(LEAKY), 2050, ht)]
        b = e_on.registry[e_on.retrofit(e_on.registry.register(LEAKY), 2050, ht)]
        assert a.n50 == LEAKY.n50
        expected = min(LEAKY.n50, max(e_on.level(level, ht).n50, cap))
        assert b.n50 == expected
        assert b == a._replace(n50=expected)  # Only airtightness changes; walls stay P2.
    for scenario in ("S1", "S2"):  # Policy-fact scenarios are unaffected.
        e_off, e_on = engine(off, "THA", scenario), engine(on, "THA", scenario)
        assert (e_off.registry[e_off.retrofit(e_off.registry.register(LEAKY), 2050, ht)]
                == e_on.registry[e_on.retrofit(e_on.registry.register(LEAKY), 2050, ht)])
    e_off, e_on = engine(off, "KOR", "S3"), engine(on, "KOR", "S3")  # Heating-dominated: P3 already.
    assert (e_off.registry[e_off.retrofit(e_off.registry.register(LEAKY), 2050, ht)]
            == e_on.registry[e_on.retrofit(e_on.registry.register(LEAKY), 2050, ht)])


def test_switch_reads_repository_default():
    assert ASSUMPTIONS["scenario"]["cooling_dominated_n50_retrofit"] == ["S3", "S4"]


@pytest.mark.parametrize("scenario", ["S3U", "S4U", "TC", "TCU"])
@pytest.mark.parametrize("country", ["KOR", "THA"])
def test_variant_stock_conservation(country, scenario):
    e = engine(scenario_data(), country, scenario)
    args = dict(initial_f={"1980s": 4e7, "2010s": 6e7},
                targets={t: 1e8 + (t - 2020) * 1e6 for t in range(2020, 2101, 5)},
                lifetime=30., rr_annual=.02, alpha_max=.5, baseline=False,
                type_shares={"single": .3, "multi": .7})
    if scenario.startswith("TC"):
        # TC has its own transition schedule; check realized stock directly.
        on, state = simulate_stock(**args, scenario_engine=e)
        for row in on:
            assert row["realized_stock_m2"] == pytest.approx(args["targets"][row["year"]])
        assert sum(state.values()) == pytest.approx(on[-1]["realized_stock_m2"])
        return
    off, _ = simulate_stock(**args)
    on, state = simulate_stock(**args, scenario_engine=e)
    for expected, actual in zip(off, on):
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-6)


def stock_fixture(e=None, end=2060):
    rate = (ASSUMPTIONS["renovation"]["scenario_params"][e.scenario]
            if e else "Baseline")
    rr, alpha = renovation_params(ASSUMPTIONS, rate, e.iso3 if e else "KOR")
    return simulate_stock(
        {"1980s": 4e7, "2010s": 6e7},
        {t: 1e8 + (t - 2020) * 1e6 for t in range(2020, end + 1, 5)},
        30., rr, alpha, rate == "Baseline",
        type_shares={"single": .3, "multi": .7}, scenario_engine=e)


@pytest.mark.parametrize("country", ["KOR", "JPN", "CHN", "IND", "THA", "SGP", "BGD"])
@pytest.mark.parametrize("suffix", ["", "U"])
@pytest.mark.parametrize("year", [2020, 2025, 2030])
def test_tc_matches_s1_through_2030(country, suffix, year):
    data = scenario_data()
    tc = engine(data, country, "TC" + suffix)
    s1 = engine(data, country, "S1" + suffix)
    assert stock_fixture(tc, year) == stock_fixture(s1, year)
    for ht in ("single", "multi"):
        assert tc.coverage(year, ht) == s1.coverage(year, ht)
        assert vectors(tc, tc.new_build(year, ht)) == vectors(s1, s1.new_build(year, ht))
        assert (tc.registry[tc.retrofit(tc.registry.register(LEAKY), year, ht)]
                == s1.registry[s1.retrofit(s1.registry.register(LEAKY), year, ht)])


@pytest.mark.parametrize("scenario", ["TC", "TCU"])
@pytest.mark.parametrize("country", ["KOR", "THA"])
@pytest.mark.parametrize("step", [1, 5])
def test_tc_renovation_cap_uses_eligible_stock(country, scenario, step):
    from src.core.stock_dynamic import rr_period
    from src.run.stock_dynamic import _eligible
    e = engine(scenario_data(), country, scenario)
    targets = {t: 1e8 + (t - 2020) * 1e6 for t in range(2020, 2061, step)}
    rr, alpha = renovation_params(ASSUMPTIONS, "TC", country)
    for year in targets:
        if year <= 2030:
            continue
        kwargs = dict(initial_f={"1980s": 4e7, "2010s": 6e7},
                      lifetime=30., rr_annual=rr, alpha_max=alpha, baseline=False,
                      type_shares={"single": .3, "multi": .7}, scenario_engine=e, step=step)
        _, previous = simulate_stock(
            targets={t: area for t, area in targets.items() if t < year}, **kwargs)
        rows, state = simulate_stock(
            targets={t: area for t, area in targets.items() if t <= year}, **kwargs)
        eligible = sum(area for cell, area in previous.items() if _eligible(year, cell[1], 25))
        cap = rr_period(.03, step) * eligible
        assert rows[-1]["renovation_activity_m2"] <= cap + 1e-6
        # Fixture has sufficient capacity; also detect a missing/zero retrofit flow.
        assert rows[-1]["renovation_activity_m2"] == pytest.approx(cap)
        assert cap <= .03 * step * eligible + 1e-6
        for ht in ("single", "multi"):
            frontier = e.level("F", ht)
            if scenario == "TCU":
                frontier = frontier._replace(n50=max(frontier.n50, e.level("C", ht).n50))
            assert vectors(e, e.new_build(year, ht)) == [(1.0, frontier)]
        if scenario == "TCU":
            # Every retrofit keeps the incoming cohort's airtightness.
            for cell in previous:
                assert e.registry[e.retrofit(cell[3], year, cell[2])].n50 == e.registry[cell[3]].n50


def test_tc_start_year_is_configurable():
    data = scenario_data()
    data.renovation = deepcopy(data.renovation)
    data.renovation["scenarios"]["TC"]["start_year"] = 2040
    e, s1 = engine(data, "KOR", "TC"), engine(data, "KOR", "S1")
    assert e.transition_scenario(2040) == "S1"
    assert stock_fixture(e, 2040) == stock_fixture(s1, 2040)
    assert e.renovation_parameters(2040) == (0., .373, True)
    assert e.transition_scenario(2045) == "TC"
    assert e.renovation_parameters(2045) == (.03, 1., False)


# Captured from the unmodified implementation on this deterministic fixture.
@pytest.mark.parametrize("scenario,digest", [
    ("Baseline", "3f9fa4b9f186f6c84f1977d92bca8e770865ee90198860e42914fc9f44011486"),
    ("S1", "834afa4014d9c67aaf2729d07131645b29bbaebaf16c50e014bced52c8364d72"),
    ("S2", "ff40179baf3df1b62b4c43330abcfc1527134bc9ec6964f61961635854d96143"),
    ("S3", "99605d45e08f1ab37610ba8fd8116f7d86f69d465cddc3a8f2318d87f74d7907"),
    ("S4", "d9da80ef0e24664d69a940d580aa0fa1bb722eaf4c4079236f4c6537279d3e8e"),
])
def test_existing_stock_outputs_unchanged(scenario, digest):
    e = None if scenario == "Baseline" else engine(scenario_data(), "KOR", scenario)
    rows, state = stock_fixture(e)
    cells = sorted((cell[:3], tuple(e.registry[cell[3]]) if e else (), area)
                   for cell, area in state.items())
    assert hashlib.sha256(repr((rows, cells)).encode()).hexdigest() == digest
