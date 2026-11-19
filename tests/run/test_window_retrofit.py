"""Window retrofit variants S3W/S4W/S3WN/S4WN (2026-11-11)."""
import importlib.util
from pathlib import Path

import pytest

from src.core.retrofit import apply_package
from src.run.scenario import (
    WindowRetrofitEngine, engine_base, make_engine, split_delay, split_window,
)

_spec = importlib.util.spec_from_file_location(
    "_scenario_variants", Path(__file__).with_name("test_scenario_variants.py"))
_sv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sv)
ENVELOPE, envelope_by_vintage, latest_code_performance, pd = (
    _sv.ENVELOPE, _sv.envelope_by_vintage, _sv.latest_code_performance, _sv.pd)
scenario_data, stock_fixture, vectors, engine = (
    _sv.scenario_data, _sv.stock_fixture, _sv.vectors, _sv.engine)

COUNTRIES = ("KOR", "IND", "THA", "CHN", "JPN", "KHM")
VARIANTS = ("S3W", "S4W", "S3WN", "S4WN")


def tables(data, country):
    source = country if country in set(pd.read_csv(ENVELOPE[0]).iso3) else data.assignment(country)[0]
    if source == "ASEAN5":
        source = "THA"
    return (envelope_by_vintage(*ENVELOPE, iso3=source).assign(iso3=country),
            latest_code_performance(*ENVELOPE, iso3=source).assign(iso3=country))


def window(data, country, name, **options):
    base, mode = split_window(name)
    return WindowRetrofitEngine(country, base, data, *tables(data, country),
                                mode=mode, **options)


def retrofit(e, before, year, ht):
    return e.registry[e.retrofit(e.registry.register(before), year, ht)]


@pytest.mark.parametrize("country", COUNTRIES)
@pytest.mark.parametrize("name", VARIANTS)
def test_base_rules_unchanged(country, name):
    data = scenario_data()
    w, b = window(data, country, name), engine(data, country, engine_base(name))
    assert w.label == name and w.scenario == b.scenario and not w.u_only
    for year in range(2020, 2101, 5):
        assert w.renovation_parameters(year) == b.renovation_parameters(year)
        assert w.transition_scenario(year) == b.transition_scenario(year)
        for ht in ("single", "multi"):
            assert w.coverage(year, ht) == b.coverage(year, ht)
            assert vectors(w, w.new_build(year, ht)) == vectors(b, b.new_build(year, ht))


@pytest.mark.parametrize("country", COUNTRIES)
@pytest.mark.parametrize("base", ("S3", "S4"))
def test_window_retrofit_is_p1(country, base):
    data = scenario_data()
    w, b = window(data, country, base + "W"), engine(data, country, base)
    for pid in w.original.values():
        before = w.registry[pid]
        for year in (2020, 2035, 2050, 2100):
            for ht in ("single", "multi"):
                after, full = retrofit(w, before, year, ht), retrofit(b, before, year, ht)
                assert after == before._replace(
                    u_window=full.u_window, shgc=full.shgc, f_shade=full.f_shade)
                target = b.level("A" if base == "S3" else "F", ht)
                assert after == apply_package(before, target, "P1", ht, {})


@pytest.mark.parametrize("country", COUNTRIES)
@pytest.mark.parametrize("base", ("S3", "S4"))
def test_partial_n50_and_endpoints(country, base):
    data = scenario_data()
    w, b = window(data, country, base + "W"), engine(data, country, base)
    partial = window(data, country, base + "WN")
    zero = window(data, country, base + "WN", n50_share=0)
    one = window(data, country, base + "WN", n50_share=1)
    assert partial.n50_share == data.settings["retrofit_window_n50_share"] == .5
    for pid in w.original.values():
        before = w.registry[pid]
        for year in (2020, 2035, 2050, 2100):
            for ht in ("single", "multi"):
                p1, full = retrofit(w, before, year, ht), retrofit(b, before, year, ht)
                after = retrofit(partial, before, year, ht)
                assert min(before.n50, full.n50) <= after.n50 <= max(before.n50, full.n50)
                assert after == p1._replace(n50=before.n50 + .5 * (full.n50 - before.n50))
                assert retrofit(zero, before, year, ht) == p1
                end = retrofit(one, before, year, ht)
                assert end == p1._replace(n50=pytest.approx(full.n50))


@pytest.mark.parametrize("country", ("IND", "THA", "JPN"))
@pytest.mark.parametrize("base", ("S3", "S4"))
@pytest.mark.parametrize("ht", ("single", "multi"))
def test_partial_n50_uses_base_cap(country, base, ht):
    data = scenario_data()
    b, w = engine(data, country, base), window(data, country, base + "WN")
    before = _sv.LEAKY
    kind = "detached" if ht == "single" else "apartment"
    parameter = "retrofit_n50_cap_jpn" if country == "JPN" else "retrofit_n50_cap_cooling"
    cap = float(data.overrides.loc[(parameter, kind), "value"])
    full = retrofit(b, before, 2050, ht)
    target = b.level("A" if base == "S3" else "F", ht)
    assert full.n50 == min(before.n50, max(target.n50, cap))
    assert full.n50 < before.n50
    assert retrofit(w, before, 2050, ht).n50 == before.n50 + .5 * (full.n50 - before.n50)


def test_configured_share():
    data = scenario_data()
    data.settings["retrofit_window_n50_share"] = .25
    e = window(data, "KOR", "S3WN")
    b = engine(data, "KOR", "S3")
    full = retrofit(b, _sv.LEAKY, 2050, "multi")
    assert e.n50_share == .25
    assert retrofit(e, _sv.LEAKY, 2050, "multi").n50 == (
        _sv.LEAKY.n50 + .25 * (full.n50 - _sv.LEAKY.n50))


@pytest.mark.parametrize("share", (-.1, 1.1, float("nan"), float("inf")))
def test_invalid_share(share):
    data = scenario_data()
    with pytest.raises(ValueError, match="share"):
        window(data, "KOR", "S3WN", n50_share=share)
    data.settings["retrofit_window_n50_share"] = share
    with pytest.raises(ValueError, match="share"):
        window(data, "KOR", "S3WN")


def test_stock_changes_only_retrofit_cells():
    data = scenario_data()
    w, b = window(data, "KOR", "S3W"), engine(data, "KOR", "S3")
    wr, ws = stock_fixture(w, 2025)
    br, bs = stock_fixture(b, 2025)
    assert len(wr) == len(br)
    for actual, expected in zip(wr, br):
        assert actual == pytest.approx(expected)

    # One step: only the initial vintages can have been retrofitted.
    def cells(e, state, renovated):
        return sorted((cell[:3], tuple(e.registry[cell[3]]), area)
                      for cell, area in state.items()
                      if (cell[0] in ("1980s", "2010s") and cell[1] != "original") == renovated)

    def areas(state):
        result = {}
        for cell, area in state.items():
            result[cell[:3]] = result.get(cell[:3], 0.) + area
        return result

    assert areas(ws) == pytest.approx(areas(bs))
    assert cells(w, ws, False) == cells(b, bs, False)
    assert cells(w, ws, True) != cells(b, bs, True)
    assert sum(ws.values()) == pytest.approx(wr[-1]["realized_stock_m2"])


@pytest.mark.parametrize("name", VARIANTS)
def test_dispatch_and_grid_names(name):
    from scripts import run_scenarios_grid as grid
    data = scenario_data()
    e = make_engine("KOR", name, data, *tables(data, "KOR"))
    base, mode = split_window(name)
    assert isinstance(e, WindowRetrofitEngine)
    assert (e.scenario, e.label, e.mode) == (base, name, mode)
    assert engine_base(name) == base
    assert split_delay(name) == (name, 0)
    assert grid.SCENARIO_FOLDERS[name] == name
    assert grid.SCENARIO_VARIANTS[name] == (
        "window_retrofit_p1" if mode == "W" else "window_retrofit_p1_partial_n50")
    assert grid._scenario_names(name) == [name]


def test_existing_name_resolution():
    for name in ("S1", "S2", "S3", "S4", "TC", "S1U", "S2U", "S3U", "S4U", "TCU", "other"):
        assert engine_base(name) == name
        assert split_window(name) == (name, None)
    for name, base in (("S2D", "S2"), ("S3D", "S3"), ("S4D", "S4"), ("TCD", "TC")):
        assert engine_base(name) == base
        assert split_delay(name) == (base, 10)


@pytest.mark.parametrize("name", ("S3WU", "S3WD", "TCW", "S4WNU", "S4WND", "TCWN"))
def test_invalid_names(name):
    data = scenario_data()
    with pytest.raises(ValueError, match="Unknown engine scenario"):
        make_engine("KOR", name, data, *tables(data, "KOR"))


def test_grid_builds_window_engine(monkeypatch):
    from scripts import run_grid_vdd as grid
    from src.data import building_stock
    from src.data.config import load_constants
    from src.run import cooling, stock_dynamic
    root = Path(__file__).resolve().parents[2]
    raw = root / "data/raw/envelope"
    captured = []

    def stock_at(*args, **options):
        captured.append(options)
        e = options["scenario_engine"]
        pid = e.original["2010s"]
        return {("2010s", "original", "single", pid): 3e7,
                ("2010s", "original", "multi", pid): 7e7}

    monkeypatch.setattr(cooling, "_state_at", stock_at)
    monkeypatch.setattr(stock_dynamic, "floor_area_targets", lambda d, l, g, years: {t: 1e8 for t in years})
    monkeypatch.setattr(building_stock, "initial_stock", lambda *a: {"2010s": 1e8})
    frame = pd.DataFrame({"iso3": ["KOR"], "ssp": ["SSP2"], "year": [2050],
                          "pop": [1e6], "g_light": [2.], "g_app": [3.]})
    inputs = dict(constants=load_constants(root / "config/constants.yaml"),
                  assumptions={**_sv.ASSUMPTIONS, "building": {"housing_type": {"enabled": True}}},
                  drivers=frame, land=frame, shares=frame, gains=frame,
                  gamma=pd.Series({"KOR": 1.}), envelope_paths=ENVELOPE,
                  geometry_paths=(raw / "asia_country_typology_ratios.csv", raw / "foong_et_al_2025_gfa.csv"),
                  scenario_data=scenario_data())
    prepared = grid.prepare_country("KOR", "SSP2", [2050], inputs, scenario="S3W")
    assert 2050 in prepared and captured
    e = captured[0]["scenario_engine"]
    assert isinstance(e, WindowRetrofitEngine) and e.scenario == "S3" and e.label == "S3W"
