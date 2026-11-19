from pathlib import Path

import pytest
import yaml

from src.util import paths


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("ADVCCR_PATHS", "ADVCCR_OUT", "ADV_OUT", "ADVCCR_RESULTS"):
        monkeypatch.delenv(key, raising=False)


def write_paths(path, out):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(out_root=out, climate_root="climate",
                                        gpkg="country.gpkg", rho_nc="rho.nc")),
                    encoding="utf-8")
    return path


def test_resolution_order(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    local = write_paths(tmp_path / "config/paths.local.yaml", "local")
    env = write_paths(tmp_path / "env.yaml", "env")
    explicit = write_paths(tmp_path / "explicit.yaml", "explicit")
    assert paths.load_paths()["out_root"] == local.parent / "local"
    monkeypatch.setenv("ADVCCR_PATHS", str(env))
    assert paths.load_paths()["out_root"] == tmp_path / "env"
    assert paths.load_paths(explicit)["out_root"] == tmp_path / "explicit"
    assert all(isinstance(v, Path) for v in paths.load_paths(explicit).values())


def test_output_overrides(tmp_path, monkeypatch):
    config = write_paths(tmp_path / "paths.yaml", "output")
    monkeypatch.setenv("ADV_OUT", str(tmp_path / "old"))
    assert paths.load_paths(config)["out_root"] == tmp_path / "old"
    monkeypatch.setenv("ADVCCR_OUT", str(tmp_path / "new"))
    assert paths.load_paths(config)["out_root"] == tmp_path / "new"
    assert paths.load_paths(config)["climate_root"] == tmp_path / "climate"


def test_missing_key(tmp_path):
    config = tmp_path / "missing.yaml"
    config.write_text("out_root: output\n", encoding="utf-8")
    with pytest.raises(ValueError, match="climate_root.*gpkg.*rho_nc.*paths.example.yaml"):
        paths.load_paths(config)


def test_missing_file(tmp_path):
    with pytest.raises(ValueError, match="Copy config/paths.example.yaml"):
        paths.load_paths(tmp_path / "absent.yaml")
