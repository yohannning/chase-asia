"""Policy-delay variants S2D/S3D/S4D/TCD (2026-11-10): base rules 10 years later."""
import pytest

from src.run.scenario import DelayedScenarioEngine, split_delay
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_scenario_variants", Path(__file__).with_name("test_scenario_variants.py"))
_sv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sv)
ENVELOPE, envelope_by_vintage, latest_code_performance, pd = (
    _sv.ENVELOPE, _sv.envelope_by_vintage, _sv.latest_code_performance, _sv.pd)
scenario_data, stock_fixture, vectors, engine = (
    _sv.scenario_data, _sv.stock_fixture, _sv.vectors, _sv.engine)


def delayed(data, country, base):
    source = country if country in set(pd.read_csv(ENVELOPE[0]).iso3) else data.assignment(country)[0]
    if source == "ASEAN5":
        source = "THA"
    vintage = envelope_by_vintage(*ENVELOPE, iso3=source).assign(iso3=country)
    latest = latest_code_performance(*ENVELOPE, iso3=source).assign(iso3=country)
    return DelayedScenarioEngine(country, base, data, vintage, latest)


def cells(e, state):
    return sorted((c[:3], tuple(e.registry[c[3]]), a) for c, a in state.items())


def test_split_delay():
    assert split_delay("S2D") == ("S2", 10) and split_delay("TCD") == ("TC", 10)
    assert split_delay("S2") == ("S2", 0) and split_delay("TCU") == ("TCU", 0)


@pytest.mark.parametrize("country", ["KOR", "IND", "THA", "CHN"])
@pytest.mark.parametrize("base", ["S2", "S3", "TC"])
def test_delayed_matches_s1_through_2030(country, base):
    data = scenario_data()
    d, s1 = delayed(data, country, base), engine(data, country, "S1")
    _, sd = stock_fixture(d, 2030)
    _, ss = stock_fixture(s1, 2030)
    assert cells(d, sd) == cells(s1, ss)
    assert d.scenario == base  # restored after every phase


@pytest.mark.parametrize("country", ["KOR", "IND", "THA"])
@pytest.mark.parametrize("base", ["S2", "S3", "TC"])
def test_delayed_rules_are_shifted(country, base):
    data = scenario_data()
    d, b = delayed(data, country, base), engine(data, country, base)
    for year in (2035, 2045, 2060):
        for ht in ("single", "multi"):
            assert vectors(d, d.new_build(year, ht)) == vectors(b, b.new_build(year - 10, ht))
        assert d.renovation_parameters(year) == b.renovation_parameters(year - 10)
        assert d.transition_scenario(year) == b.transition_scenario(year - 10)
    assert d.renovation_parameters(2030) == engine(data, country, "S1").renovation_parameters(2030)


def test_delayed_tc_starts_2045():
    d = delayed(scenario_data(), "KOR", "TC")
    assert d.transition_scenario(2040) == "S1" and d.transition_scenario(2045) == "TC"
    assert d.renovation_parameters(2040) == (0., .373, True)
    assert d.renovation_parameters(2045) == (.03, 1., False)


@pytest.mark.parametrize("scenario", ["S2D", "S3D", "TCD"])
def test_grid_builds_delayed_engine(monkeypatch, scenario):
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
        return {("2010s", "original", "single", pid): 3e7, ("2010s", "original", "multi", pid): 7e7}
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
    grid.prepare_country("KOR", "SSP2", [2050], inputs, scenario=scenario)
    e = captured[0]["scenario_engine"]
    assert isinstance(e, DelayedScenarioEngine) and e.scenario == split_delay(scenario)[0] and e.delay == 10
