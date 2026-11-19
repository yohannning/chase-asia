import geopandas as gpd
import pytest
from shapely.geometry import box

from src.util.boundaries import country_geometry, load_country_boundaries


def test_iso3_filtering(monkeypatch):
    source = gpd.GeoDataFrame(
        {"GID_0": ["AAA", "BBB"], "NAME_0": ["Alpha", "Beta"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:4326",
    )

    def read_file(path, layer):
        assert str(path) == "unused.gpkg"
        assert layer == "ADM_0"
        return source.copy()

    monkeypatch.setattr(gpd, "read_file", read_file)
    assert len(load_country_boundaries("unused.gpkg")) == 2
    selected = load_country_boundaries("unused.gpkg", iso3="BBB")
    assert selected["GID_0"].tolist() == ["BBB"]
    selected = load_country_boundaries("unused.gpkg", iso3=["BBB", "AAA"])
    assert selected["GID_0"].tolist() == ["AAA", "BBB"]
    assert load_country_boundaries("unused.gpkg", iso3=[]).empty
    with pytest.raises(ValueError, match="XXX, ZZZ"):
        load_country_boundaries("unused.gpkg", iso3=["ZZZ", "AAA", "XXX"])


def test_country_geometry():
    gdf = gpd.GeoDataFrame(
        {"GID_0": ["AAA", "AAA"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:4326",
    )
    assert country_geometry(gdf, "AAA").equals(box(0, 0, 2, 1))
    with pytest.raises(ValueError, match="BBB"):
        country_geometry(gdf, "BBB")
