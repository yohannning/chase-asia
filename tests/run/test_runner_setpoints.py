import argparse
import weakref

import numpy as np
import pytest
import xarray as xr

from scripts import run_scenarios_grid as grid
from src.core.cooling import occupant_heat


@pytest.fixture
def runner(monkeypatch):
    cooling = {
        "t_sp": 24., "w_in": .012, "c_q": .024,
        "occupant": {"total_w": 100., "latent_w_by_tsp": {24: 33., 26: 40., 28: 50.}},
    }
    written, reads, preparations, live = {}, [], [], []
    monkeypatch.setattr("src.data.config.load_constants", lambda *a: {"cooling": cooling.copy()})
    mask = xr.DataArray([[1]], dims=("lat", "lon"),
                        coords={"lat": [0.], "lon": [100.]}, attrs={"iso3_order": ["AAA"]})
    monkeypatch.setattr(grid, "prepare_domain", lambda *a: (
        {"GID_0": ["AAA"]}, mask, [99., -1., 101., 1.], None))

    def prepare(args, ssp, *unused):
        assert not any(ref() is not None for ref in live), "Previous block/SSP fields retained"
        preparations.append((ssp, tuple(args.years)))
        fields = {}
        sensible, latent = occupant_heat(cooling)
        for scenario in args.scenarios:
            for year in args.years:
                base = mask.astype(float)
                fpc = base * (19.3 + (year - 2020) / 10)
                light, app = base * 1.1, base * 2.3
                ds = xr.Dataset({
                    "H_field": base * (2. if scenario == "Baseline" else 1.5),
                    "LAM_field": base * 1000., "ALPHA_field": base * .05,
                    "QLW_field": base * .5,
                    "GINT_field": sensible / fpc + light + app,
                    "GLAT_field": latent / fpc,
                }).expand_dims(state=["single", "multi"]).copy(deep=True)
                ds["area_weight"] = xr.DataArray([.35, .65], dims="state") * base
                ds["F_PC"], ds["GLIGHT_field"], ds["GAPP_field"] = fpc, light, app
                ds["OCC_DENS"] = 1. / fpc
                fields[(scenario, year)] = ds
                live.append(weakref.ref(ds))
        return fields, {"cooling": cooling.copy()}, {}

    def discover(root, gcm, ssp, years):
        return [(a, b, {"gcm": gcm, "ssp": ssp}) for a, b in ((2015, 2024), (2025, 2034))
                if any(a <= year <= b for year in years)]

    def climate(resources, paths, years, *unused):
        reads.append((paths["gcm"], paths["ssp"], tuple(years)))
        times = np.concatenate([
            np.arange(np.datetime64(f"{year}-01-01"), np.datetime64(f"{year+1}-01-01"))
            for year in years
        ])
        template = np.ones((len(times), 1, 1))
        return xr.Dataset(
            {name: (("time", "lat", "lon"), template * value)
             for name, value in (("tas", 30.), ("huss", .015), ("rsds", 100.))},
            coords={"time": times.astype("datetime64[ns]"), "lat": [0.], "lon": [100.]},
        )

    def write(path, batch, overwrite=False):
        if path in written and not overwrite:
            batch = xr.concat([written[path], batch], "month_index").sortby("month_index")
        written[path] = batch.copy(deep=True)

    def existing(path, *, decompose=False):
        if path not in written:
            return set()
        if decompose and not grid.DECOMPOSITION_VARIABLES.issubset(written[path]):
            return set()
        return set(written[path].year.values)

    monkeypatch.setattr(grid, "prepare_fields", prepare)
    monkeypatch.setattr(grid, "discover_blocks", discover)
    monkeypatch.setattr(grid, "_load_climate", climate)
    monkeypatch.setattr(grid, "atomic_merge", write)
    monkeypatch.setattr(grid, "existing_years", existing)

    def run(*extra):
        return grid.main([
            "--out-root", "out", "--climate-root", "weather", "--gpkg", "countries",
            "--gcms", "g", "--ssps", "SSP2", "--years", "2020,2030",
            "--scenarios", "Baseline,TC", "--housing-type-axis", "--tag", "demo",
            *extra,
        ])
    return run, written, reads, preparations, cooling, live


@pytest.mark.parametrize("window", [1, 5])
def test_multiple_setpoints_equal_separate_constants(runner, window):
    run, written, reads, preparations, cooling, _ = runner
    options = ["--climate-window", str(window)]
    assert run("--setpoints", "24,26,28", *options) == 0
    expected = {path: ds.copy(deep=True) for path, ds in written.items()}
    assert len(expected) == 6
    assert len(reads) == len(preparations) == 2
    assert preparations == [("SSP2", (2020,)), ("SSP2", (2030,))]
    written.clear()
    for t_sp in (24., 26., 28.):
        cooling["t_sp"] = t_sp
        assert run(*options) == 0
    for path in expected:
        xr.testing.assert_identical(written[path], expected[path])


@pytest.mark.parametrize("window", [1, 5])
def test_decomposition_sibling_and_independent_resume(runner, window):
    run, written, reads, preparations, _, _ = runner
    options = ["--setpoints", "24,26,28", "--climate-window", str(window)]
    run(*options)
    regular = {path: ds.copy(deep=True) for path, ds in written.items()}
    reads.clear()
    run(*options, "--decompose-load")
    siblings = [path for path in written if path.stem.endswith("_dec")]
    assert len(siblings) == 1
    path = siblings[0]
    assert path.name.startswith("Baseline_") and "_24c12g_" in path.name
    ds = written[path]
    assert set(ds) == {"Qcooling", *grid.DECOMPOSITION_VARIABLES}
    xr.testing.assert_equal(ds.Q_HSI, ds.Qcooling)
    regular_path = path.with_name(path.stem.removesuffix("_dec") + ".nc")
    xr.testing.assert_allclose(ds.Qcooling, regular[regular_path].Qcooling)
    for path, expected in regular.items():
        xr.testing.assert_identical(written[path], expected)
        assert not grid.DECOMPOSITION_VARIABLES.intersection(written[path])
        assert "load_decomposition" not in written[path].attrs
    assert len(reads) == 2
    reads.clear()
    run(*options, "--decompose-load")
    assert not reads
    # Resume an individual regular file without recomputing the sibling.
    path = next(path for path in regular if "_26c12g_" in path.name)
    written[path] = written[path].isel(month_index=slice(0, 12))
    reads.clear()
    run(*options, "--decompose-load")
    assert len(reads) == 1
    xr.testing.assert_identical(written[path], regular[path])


@pytest.mark.parametrize("window", [1, 5])
def test_fields_evicted_between_blocks_and_ssps(runner, window):
    run, _, _, preparations, _, live = runner
    run("--ssps", "SSP1,SSP2", "--gcms", "g1,g2",
        "--climate-window", str(window))
    assert preparations == [
        ("SSP1", (2020,)), ("SSP1", (2030,)),
        ("SSP2", (2020,)), ("SSP2", (2030,)),
    ]
    assert not any(ref() is not None for ref in live)


@pytest.mark.parametrize("value", ["nan", "24,24", "24,", "inf"])
def test_invalid_setpoints(value):
    with pytest.raises(argparse.ArgumentTypeError):
        grid._setpoints(value)
