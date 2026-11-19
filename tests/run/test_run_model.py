import sys

import pytest
import yaml

from scripts import run_model as run
from src.util.paths import load_paths


@pytest.fixture
def configured(tmp_path, monkeypatch):
    for key in ("ADVCCR_PATHS", "ADVCCR_OUT", "ADV_OUT", "ADVCCR_RESULTS"):
        monkeypatch.delenv(key, raising=False)
    config = tmp_path / "paths.yaml"
    config.write_text(yaml.safe_dump(dict(out_root="output", results_root="results", climate_root="climate",
                                        gpkg="country.gpkg", rho_nc="rho.nc")),
                      encoding="utf-8")
    return config, load_paths(config)


def test_load_defaults(configured):
    config, paths = configured
    args = run.build_parser().parse_args(["loads", "--gcms", "gfdl-esm4", "--tag", "test", "--paths", str(config)])
    argv = run.build_loads_argv(args, paths)
    scenarios = argv[argv.index("--scenarios") + 1].split(",")
    assert scenarios == run.SCENARIOS.split(",")
    assert set(scenarios).isdisjoint({"S2D", "S3D", "S4D", "TCD", "S3W", "S4W", "S3WN", "S4WN"})
    assert argv[argv.index("--ssps") + 1] == "SSP1,SSP2,SSP3,SSP5"
    assert argv[argv.index("--setpoints") + 1] == "24,26,28"
    assert argv[argv.index("--tag") + 1] == "test"
    assert "--housing-type-axis" in argv and "--decompose-load" not in argv
    for key in ("out_root", "climate_root", "gpkg", "rho_nc"):
        assert argv[argv.index("--" + key.replace("_", "-")) + 1] == str(paths[key])


def test_explicit_window_and_passthrough(configured):
    _, paths = configured
    args = run.build_parser().parse_args([
        "loads", "--gcms", "gfdl-esm4", "--scenarios", "Baseline,S3W",
        "--countries", "IND,IDN", "--tag", "demo", "--decompose-load",
        "--assumptions-yaml", "custom.yaml", "--dry-run", "--overwrite",
    ])
    argv = run.build_loads_argv(args, paths, ["--years", "2020:2030:5"])
    assert argv[argv.index("--scenarios") + 1] == "Baseline,S3W"
    assert argv[argv.index("--countries") + 1] == "IND,IDN"
    assert argv[argv.index("--assumptions-yaml") + 1] == "custom.yaml"
    assert all(f in argv for f in ("--dry-run", "--overwrite", "--decompose-load"))
    assert argv[-2:] == ["--years", "2020:2030:5"]


def test_gcms_required():
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["loads"])


def test_equipment_arguments(configured):
    _, paths = configured
    args = run.build_parser().parse_args(["equipment"])
    argv = run.build_equipment_argv(args, paths)
    assert argv[argv.index("--out") + 1] == str(paths["results_root"] / "equipment/equipment.csv")
    assert argv[argv.index("--ac-penetration-csv") + 1] == str(run.repo_root() / "data/processed/upc.csv")
    assert argv[argv.index("--shares-csv") + 1].endswith("refrigerant_shares.csv")
    assert argv[argv.index("--config") + 1] == str(run.repo_root() / "config/equipment.yaml")
    assert argv[argv.index("--levels") + 1] == "A0,A1,A2,A3"
    assert argv[argv.index("--scenarios") + 1] == "Baseline"
    assert argv[argv.index("--ssps") + 1] == "SSP1,SSP2,SSP3,SSP5"


def test_overwrite_guard(configured, monkeypatch):
    config, paths = configured
    target = paths["results_root"] / "equipment/equipment.csv"
    target.parent.mkdir(parents=True)
    target.write_text("existing", encoding="utf-8")
    calls = []
    monkeypatch.setattr(run.subprocess, "call", lambda argv, **kw: calls.append((argv, kw)) or 0)
    command = ["equipment", "--paths", str(config)]
    with pytest.raises(SystemExit):
        run.main(command)
    assert not calls and target.read_text(encoding="utf-8") == "existing"
    assert run.main(command + ["--overwrite"]) == 0
    assert calls[0][0][:3] == [sys.executable, "-m", "src.run.equipment"]
    assert calls[0][1]["cwd"] == run.repo_root()
