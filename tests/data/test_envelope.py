"""Synthetic fixtures and hand-computed envelope harmonization checks."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.data.envelope import (
    _band_interval,
    _series_intervals,
    envelope_by_vintage,
    harmonize_series,
    model_vintage_interval,
)


@pytest.mark.parametrize(
    "label,expected",
    [
        ("pre-1970", (-math.inf, 1970)),
        ("1970-1979", (1970, 1980)),
        ("1980+", (1980, math.inf)),
        ("all", (-math.inf, math.inf)),
        ("2010-11", (2010 + 10 / 12, math.inf)),
    ],
)
def test_band_interval(label, expected):
    assert _band_interval(label) == expected


@pytest.mark.parametrize(
    "label",
    ["", "unknown", "2010-00", "2010-13", "1980-1970", "2010s"],
)
def test_invalid_band(label):
    with pytest.raises(ValueError, match="Unparseable band"):
        _band_interval(label)


def test_date_series_intervals():
    expected = [
        (2010 + 10 / 12, 2013 + 8 / 12),
        (2013 + 8 / 12, math.inf),
    ]
    assert _series_intervals(["2010-11", "2013-09"]) == expected
    assert _series_intervals(["2013-09", "2010-11"]) == expected


def test_range_series_intervals():
    assert _series_intervals(
        ["1980+", "pre-1970", "1970-1979"]
    ) == [
        (-math.inf, 1970),
        (1970, 1980),
        (1980, math.inf),
    ]


def test_mixed_series_rejected():
    with pytest.raises(ValueError, match="mix"):
        _series_intervals(["2010-11", "2020+"])


@pytest.mark.parametrize(
    "vintage,expected",
    [
        ("before1970", (1900, 1970)),
        ("1970s", (1970, 1980)),
        ("2010s", (2010, 2020)),
        ("2020s", (2020, 2030)),
    ],
)
def test_model_vintage(vintage, expected):
    assert model_vintage_interval(vintage) == expected


@pytest.mark.parametrize("vintage", ["", "1971s", "2010", "pre-1970"])
def test_invalid_model_vintage(vintage):
    with pytest.raises(ValueError, match="model vintage"):
        model_vintage_interval(vintage)


def test_korea_shaped_date_weighting_with_backward_extension():
    bands = [
        ("2010-11", 2.10, 0),
        ("2013-09", 1.50, 0),
        ("2016-01", 1.35, 0),
        ("2018-09", 1.00, 0),
    ]
    w1 = (2013 + 8 / 12) - 2010
    w2 = 2016 - (2013 + 8 / 12)
    w3 = (2018 + 8 / 12) - 2016
    w4 = 2020 - (2018 + 8 / 12)
    expected = (2.10 * w1 + 1.50 * w2 + 1.35 * w3 + w4) / 10

    value, flag = harmonize_series(list(reversed(bands)), "2010s")

    assert value == pytest.approx(expected)
    assert flag == 1


def test_india_shaped_range_weighting():
    value, flag = harmonize_series(
        [
            ("pre-2010", 15.0, 1),
            ("2010-2017", 14.0, 1),
            ("2018+", 13.0, 0),
        ],
        "2010s",
    )
    assert value == pytest.approx((14 * 8 + 13 * 2) / 10)
    assert flag == 1


@pytest.mark.parametrize("flag", [0, 1])
def test_before1970_all_band(flag):
    assert harmonize_series(
        [("all", 15.0, flag)], "before1970"
    ) == (15.0, flag)


def test_backward_and_forward_extension_flags():
    bands = [("1980-1989", 2.0, 0)]
    assert harmonize_series(bands, "before1970") == (2.0, 1)
    assert harmonize_series(bands, "1980s") == (2.0, 0)
    assert harmonize_series(bands, "2020s") == (2.0, 0)


def test_noncontributing_flag_does_not_propagate():
    assert harmonize_series(
        [("pre-1970", 9.0, 1), ("1970+", 3.0, 0)], "1970s"
    ) == (3.0, 0)


def test_empty_series_rejected():
    with pytest.raises(ValueError, match="empty"):
        harmonize_series([], "2010s")


@pytest.fixture
def csv_paths(tmp_path: Path) -> tuple[str, str, str, str]:
    contents = {
        "u.csv": (
            "iso3,vintage,component,u_value_w_m2k,u_min,u_max,"
            "assumption_flag,source\n"
            "AAA,pre-1970,windows,5.0,,,0,synthetic\n"
            "AAA,1970-1979,windows,4.999,,,0,synthetic\n"
            "AAA,1980+,windows,1.4,,,0,synthetic\n"
            "AAA,pre-1970,walls,2.0,,,0,synthetic\n"
            "AAA,1970-1979,walls,1.5,,,1,synthetic\n"
            "AAA,1980+,walls,1.0,,,0,synthetic\n"
        ),
        "n50.csv": (
            "iso3,vintage,n50_ach,n50_min,n50_max,assumption_flag,source\n"
            "BBB,all,8.0,,,0,synthetic\n"
        ),
        "shgc.csv": (
            "window_u_min,window_u_max,implied_glazing,shgc,f_shade\n"
            "5.0,,single,0.70,0.65\n"
            "4.0,5.0,mixed,0.65,0.65\n"
            ",4.0,efficient,0.35,0.55\n"
        ),
        "default.csv": (
            "window_u_min,window_u_max,envelope_archetype,"
            "n50_ach,n50_min,n50_max\n"
            "5.0,,single,15,8,25\n"
            "4.0,5.0,mixed,10,5,16\n"
            ",4.0,efficient,2.5,1,4\n"
        ),
    }
    for name, content in contents.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    return tuple(str(tmp_path / name) for name in contents)


def test_defaults_and_lookup_boundaries(csv_paths):
    result = envelope_by_vintage(
        *csv_paths,
        vintages=("before1970", "1970s", "1980s"),
        iso3="AAA",
    )
    assert list(result.columns) == [
        "iso3", "vintage",
        "u_walls", "u_roof", "u_floor", "u_windows", "u_envelope",
        "n50", "shgc", "f_shade", "assumption_flag",
    ]
    assert result["iso3"].tolist() == ["AAA"] * 3
    assert result["vintage"].tolist() == ["before1970", "1970s", "1980s"]
    assert result["u_windows"].tolist() == pytest.approx([5.0, 4.999, 1.4])
    assert result["u_walls"].tolist() == pytest.approx([2.0, 1.5, 1.0])
    assert result["n50"].tolist() == pytest.approx([15, 10, 2.5])
    assert result["shgc"].tolist() == pytest.approx([0.70, 0.65, 0.35])
    assert result["f_shade"].tolist() == pytest.approx([0.65, 0.65, 0.55])
    assert result["assumption_flag"].tolist() == [1, 1, 1]
    assert result[["u_roof", "u_floor", "u_envelope"]].isna().all().all()


def test_observed_n50_and_component_flag(csv_paths):
    Path(csv_paths[1]).write_text(
        "iso3,vintage,n50_ach,assumption_flag\n"
        "AAA,all,7,0\n",
        encoding="utf-8",
    )
    result = envelope_by_vintage(
        *csv_paths, vintages=("before1970", "1970s", "1980s")
    )
    assert result["n50"].tolist() == [7, 7, 7]
    assert result["assumption_flag"].tolist() == [0, 1, 0]


@pytest.mark.parametrize("flag_source", ["n50", "shgc"])
def test_source_flags_propagate(csv_paths, flag_source):
    Path(csv_paths[1]).write_text(
        "iso3,vintage,n50_ach,assumption_flag\n"
        f"AAA,all,7,{int(flag_source == 'n50')}\n",
        encoding="utf-8",
    )
    if flag_source == "shgc":
        Path(csv_paths[2]).write_text(
            "window_u_min,window_u_max,shgc,f_shade,assumption_flag\n"
            ",,0.6,0.5,1\n",
            encoding="utf-8",
        )
    result = envelope_by_vintage(*csv_paths, vintages=("1980s",))
    assert result.iloc[0]["assumption_flag"] == 1


def test_lookup_uses_harmonized_window_value(csv_paths):
    Path(csv_paths[0]).write_text(
        "iso3,vintage,component,u_value_w_m2k,assumption_flag\n"
        "AAA,pre-1975,windows,6,0\n"
        "AAA,1975+,windows,4,0\n",
        encoding="utf-8",
    )
    row = envelope_by_vintage(
        *csv_paths, vintages=("1970s",)
    ).iloc[0]
    assert row["u_windows"] == pytest.approx(5.0)
    assert row["n50"] == 15
    assert row["shgc"] == 0.70


def test_date_intervals_built_per_component(csv_paths):
    Path(csv_paths[0]).write_text(
        "iso3,vintage,component,u_value_w_m2k,assumption_flag\n"
        "AAA,2010-01,windows,6,0\n"
        "AAA,2015-01,windows,4,0\n"
        "AAA,2010-01,walls,2,0\n"
        "AAA,2018-01,walls,1,0\n",
        encoding="utf-8",
    )
    row = envelope_by_vintage(
        *csv_paths, vintages=("2010s",)
    ).iloc[0]
    assert row["u_windows"] == pytest.approx((6 * 5 + 4 * 5) / 10)
    assert row["u_walls"] == pytest.approx((2 * 8 + 1 * 2) / 10)


def test_japan_shaped_empty_value_band_is_excluded(csv_paths):
    Path(csv_paths[0]).write_text(
        "iso3,vintage,component,u_value_w_m2k,u_min,u_max,assumption_flag\n"
        "JPN,2010-2019,windows,4.0,,,0\n"
        "JPN,2020-2024,windows,3.0,,,0\n"
        "JPN,2025+,windows,,1.0,2.0,1\n",
        encoding="utf-8",
    )
    Path(csv_paths[1]).write_text(
        "iso3,vintage,n50_ach,assumption_flag\n"
        "JPN,all,2.0,0\n",
        encoding="utf-8",
    )
    result = envelope_by_vintage(
        *csv_paths, vintages=("2020s", "2030s")
    )
    assert result["u_windows"].tolist() == [3.0, 3.0]
    assert result["assumption_flag"].tolist() == [0, 0]


@pytest.mark.parametrize("selected", ["ZZZ", ["AAA", "ZZZ"]])
def test_unknown_iso3(csv_paths, selected):
    with pytest.raises(ValueError, match="Unknown iso3.*ZZZ"):
        envelope_by_vintage(*csv_paths, iso3=selected)


def test_invalid_vintage_in_loader(csv_paths):
    with pytest.raises(ValueError, match="model vintage"):
        envelope_by_vintage(*csv_paths, vintages=("invalid",))


def test_empty_filter_preserves_schema(csv_paths):
    result = envelope_by_vintage(*csv_paths, iso3=[])
    assert result.empty
    assert "assumption_flag" in result.columns


from src.data.envelope import latest_code_performance, performance_for_state


def test_latest_defaults_and_missing_components(csv_paths):
    row = latest_code_performance(*csv_paths, iso3="AAA").iloc[0]

    assert row["iso3"] == "AAA"
    assert row["u_walls"] == 1.0
    assert row["u_windows"] == 1.4
    assert row["n50"] == 2.5
    assert row["shgc"] == 0.35
    assert row["f_shade"] == 0.55
    assert row["assumption_flag"] == 1
    assert row[["u_roof", "u_floor", "u_envelope"]].isna().all()


@pytest.mark.parametrize("flag_source", ["none", "walls", "n50", "shgc"])
def test_latest_selects_each_component_and_propagates_flags(
    csv_paths, flag_source
):
    Path(csv_paths[0]).write_text(
        "iso3,vintage,component,u_value_w_m2k,assumption_flag\n"
        "AAA,2020+,windows,1.4,0\n"
        "AAA,pre-2000,windows,5.0,1\n"
        f"AAA,2010+,walls,0.4,{int(flag_source == 'walls')}\n"
        "AAA,pre-2010,walls,2.0,1\n"
        "AAA,2015+,roof,0.2,0\n"
        "AAA,pre-2015,roof,1.0,1\n"
        "AAA,2018+,floor,0.3,0\n"
        "AAA,pre-2018,floor,1.5,1\n"
        "AAA,all,envelope,0.6,0\n",
        encoding="utf-8",
    )
    Path(csv_paths[1]).write_text(
        "iso3,vintage,n50_ach,assumption_flag\n"
        "AAA,2025+,,1\n"
        f"AAA,2015-2024,3.0,{int(flag_source == 'n50')}\n"
        "AAA,pre-2015,9.0,1\n",
        encoding="utf-8",
    )
    if flag_source == "shgc":
        Path(csv_paths[2]).write_text(
            "window_u_min,window_u_max,shgc,f_shade,assumption_flag\n"
            ",,0.35,0.55,1\n",
            encoding="utf-8",
        )

    row = latest_code_performance(*csv_paths).iloc[0]

    assert row[
        ["u_walls", "u_roof", "u_floor", "u_windows", "u_envelope"]
    ].tolist() == pytest.approx([0.4, 0.2, 0.3, 1.4, 0.6])
    assert row["n50"] == 3.0
    assert row["shgc"] == 0.35
    assert row["f_shade"] == 0.55
    assert row["assumption_flag"] == int(flag_source != "none")


def test_latest_japan_shaped_range_only_band_is_skipped(csv_paths):
    Path(csv_paths[0]).write_text(
        "iso3,vintage,component,u_value_w_m2k,u_min,u_max,assumption_flag\n"
        "JPN,2025+,windows,,1.0,2.0,1\n"
        "JPN,2010-2019,windows,5.0,,,1\n"
        "JPN,2020-2024,windows,3.0,,,0\n",
        encoding="utf-8",
    )
    Path(csv_paths[1]).write_text(
        "iso3,vintage,n50_ach,assumption_flag\n"
        "JPN,all,2.0,0\n",
        encoding="utf-8",
    )

    row = latest_code_performance(*csv_paths, iso3="JPN").iloc[0]

    assert row["u_windows"] == 3.0
    assert row["n50"] == 2.0
    assert row["shgc"] == 0.35
    assert row["f_shade"] == 0.55
    assert row["assumption_flag"] == 0


def test_latest_korea_shaped_code_dates(csv_paths):
    values = {
        "2010-11": (0.36, 0.20, 0.30, 2.10),
        "2013-09": (0.27, 0.18, 0.23, 1.50),
        "2016-01": (0.21, 0.15, 0.18, 1.35),
        "2018-09": (0.17, 0.15, 0.15, 1.00),
    }
    rows = [
        "iso3,vintage,component,u_value_w_m2k,assumption_flag"
    ]
    for date in reversed(values):
        for component, value in zip(
            ("walls", "roof", "floor", "windows"), values[date]
        ):
            rows.append(f"KOR,{date},{component},{value},0")
    Path(csv_paths[0]).write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )
    Path(csv_paths[1]).write_text(
        "iso3,vintage,n50_ach,assumption_flag\n"
        "KOR,2018-09,3.0,0\n"
        "KOR,2010-11,8.0,1\n",
        encoding="utf-8",
    )

    row = latest_code_performance(*csv_paths).iloc[0]

    assert row[
        ["u_walls", "u_roof", "u_floor", "u_windows"]
    ].tolist() == pytest.approx(values["2018-09"])
    assert row["n50"] == 3.0
    assert row["assumption_flag"] == 0


@pytest.mark.parametrize("selected", ["ZZZ", ["AAA", "ZZZ"]])
def test_latest_unknown_iso3(csv_paths, selected):
    with pytest.raises(ValueError, match="Unknown iso3.*ZZZ"):
        latest_code_performance(*csv_paths, iso3=selected)


def test_latest_filter_and_empty_schema(csv_paths):
    assert latest_code_performance(
        *csv_paths, iso3=["AAA", "AAA"]
    )["iso3"].tolist() == ["AAA"]

    result = latest_code_performance(*csv_paths, iso3=[])
    assert result.empty
    assert list(result.columns) == [
        "iso3", "u_walls", "u_roof", "u_floor", "u_windows",
        "u_envelope", "n50", "shgc", "f_shade", "assumption_flag",
    ]


def test_performance_for_original_and_renovated_states(csv_paths):
    vintage = envelope_by_vintage(
        *csv_paths, vintages=("before1970", "1970s")
    )
    latest = latest_code_performance(*csv_paths)
    columns = [
        "u_walls", "u_roof", "u_floor", "u_windows", "u_envelope",
        "n50", "shgc", "f_shade", "assumption_flag",
    ]

    original = performance_for_state(
        vintage, latest, "AAA", "1970s", "original"
    )
    assert original.equals(vintage.iloc[1].loc[columns])
    assert original["u_windows"] == 4.999

    for v in ("1970s", "2030s"):
        renovated = performance_for_state(
            vintage, latest, "AAA", v, "r2035"
        )
        assert renovated.equals(latest.iloc[0].loc[columns])
        assert renovated["u_windows"] == 1.4


@pytest.mark.parametrize(
    "iso3,v,rv,message",
    [
        ("ZZZ", "1970s", "original", "ZZZ.*1970s"),
        ("AAA", "2030s", "original", "AAA.*2030s"),
        ("ZZZ", "1970s", "r2035", "ZZZ"),
    ],
)
def test_performance_for_state_missing_keys(csv_paths, iso3, v, rv, message):
    vintage = envelope_by_vintage(*csv_paths, vintages=("1970s",))
    latest = latest_code_performance(*csv_paths)

    with pytest.raises(KeyError, match=message):
        performance_for_state(vintage, latest, iso3, v, rv)


import yaml

from src.data.config import load_constants
from src.data.envelope import country_component_ratios, load_foong_shares


WWR = {"low": 0.25, "mid": 0.30, "high": 0.40}


@pytest.fixture
def geometry_csv_paths(tmp_path: Path) -> tuple[Path, Path]:
    typology = tmp_path / "typology.csv"
    typology.write_text(
        "country,typology,wall_ratio,floor_ratio\n"
        "CCC,low-rise,2,2\n"
        "CCC,high-rise,6,10\n"
        "AAA,high-rise,5,10\n"
        "AAA,low-rise,1,2\n"
        "AAA,mid-rise,3,4\n"
        "BBB,low-rise,2,2\n"
        "BBB,mid-rise,4,6\n"
        "DDD,low-rise,1,2\n"
        "DDD,high-rise,5,10\n",
        encoding="utf-8",
    )
    shares = tmp_path / "foong.csv"
    shares.write_text(
        "Country,Type,Height,Value\n"
        "AAA,Low,Gross,2\n"
        "AAA,Mid,Gross,3\n"
        "AAA,High,Gross,5\n"
        "AAA,Low,Net,8\n"
        "AAA,Mid,Net,1\n"
        "AAA,High,Net,1\n"
        "CCC,Low,Gross,0\n"
        "CCC,Mid,Gross,0\n"
        "CCC,High,Gross,0\n"
        "DDD,Low,Gross,2\n"
        "DDD,Mid,Gross,100\n"
        "DDD,High,Gross,6\n"
        "ZZZ,Low,Gross,1\n"
        "ZZZ,Mid,Gross,1\n"
        "ZZZ,High,Gross,1\n",
        encoding="utf-8",
    )
    return typology, shares


def test_country_geometry_weighted_mean(geometry_csv_paths):
    result = country_component_ratios(*geometry_csv_paths, wwr_by_class=WWR)

    assert list(result.columns) == [
        "iso3", "r_wall", "r_win", "r_roof_floor", "wall_ratio",
        "assumption_flag",
    ]
    assert result["iso3"].tolist() == ["AAA", "BBB", "CCC", "DDD"]

    row = result.set_index("iso3").loc["AAA"]
    # Opaque: .2*.75*1 + .3*.70*3 + .5*.60*5 = 2.28.
    # Windows: .2*.25*1 + .3*.30*3 + .5*.40*5 = 1.32.
    # Roof/floor: .2/2 + .3/4 + .5/10 = .225, not 1/6.6.
    assert row["r_wall"] == pytest.approx(2.28)
    assert row["r_win"] == pytest.approx(1.32)
    assert row["r_roof_floor"] == pytest.approx(0.225)
    assert row["wall_ratio"] == pytest.approx(3.6)
    assert row["assumption_flag"] == 0
    assert (result["r_wall"] + result["r_win"]).tolist() == pytest.approx(
        result["wall_ratio"].tolist()
    )


@pytest.mark.parametrize(
    "country,wall,opaque,window,roof_floor",
    [
        ("BBB", 3.0, 2.15, 0.85, 1.0 / 3.0),  # Missing country.
        ("CCC", 4.0, 2.55, 1.45, 0.3),  # Zero total GFA.
    ],
)
def test_country_geometry_fallback(
    geometry_csv_paths, country, wall, opaque, window, roof_floor,
):
    row = country_component_ratios(
        *geometry_csv_paths, wwr_by_class=WWR, iso3=country
    ).iloc[0]

    assert row["iso3"] == country
    assert row["wall_ratio"] == pytest.approx(wall)
    assert row["r_wall"] == pytest.approx(opaque)
    assert row["r_win"] == pytest.approx(window)
    assert row["r_roof_floor"] == pytest.approx(roof_floor)
    assert row["assumption_flag"] == 1


@pytest.mark.parametrize("as_string", [False, True])
def test_load_constants_roundtrip(tmp_path: Path, as_string):
    expected = {
        "air": {"rho": 1.15, "cp": 1005.0, "h_fg": 2450000.0},
        "building": {
            "h_ceil": 2.4,
            "n_div": 20.0,
            "wwr_by_class": WWR,
        },
        "cooling": {"c_q": 0.024, "t_sp": 26.0, "f_ori": 0.5},
        "note": "synthetic constants",
    }
    path = tmp_path / "constants.yaml"
    path.write_text(yaml.safe_dump(expected), encoding="utf-8")

    assert load_constants(str(path) if as_string else path) == expected


@pytest.mark.parametrize("missing", ["air", "building", "cooling"])
def test_load_constants_missing_section(tmp_path: Path, missing):
    contents = {"air": {}, "building": {}, "cooling": {}}
    del contents[missing]
    path = tmp_path / "constants.yaml"
    path.write_text(yaml.safe_dump(contents), encoding="utf-8")

    with pytest.raises(ValueError, match=f"Missing required.*{missing}"):
        load_constants(path)


@pytest.mark.parametrize("contents", ["", "null\n", "42\n", "- air\n"])
def test_load_constants_requires_mapping(tmp_path: Path, contents):
    path = tmp_path / "constants.yaml"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="top-level YAML mapping"):
        load_constants(path)




@pytest.mark.parametrize(
    "height,expected",
    [("Gross", (0.2, 0.3, 0.5)), ("Net", (0.8, 0.1, 0.1))],
)
def test_load_foong_shares_height(geometry_csv_paths, height, expected):
    row = load_foong_shares(
        geometry_csv_paths[1], height=height, iso3="AAA",
    ).iloc[0]
    assert row["iso3"] == "AAA"
    assert row[["low_share", "mid_share", "high_share"]].tolist() == pytest.approx(
        expected
    )
    assert row["assumption_flag"] == 0


@pytest.mark.parametrize("country", ["CCC", "BBB"])
def test_load_foong_shares_uniform_fallback(geometry_csv_paths, country):
    row = load_foong_shares(geometry_csv_paths[1], iso3=country).iloc[0]
    assert row[["low_share", "mid_share", "high_share"]].tolist() == pytest.approx(
        [1.0 / 3.0] * 3
    )
    assert row["assumption_flag"] == 1


def test_load_foong_shares_filter_and_schema(geometry_csv_paths):
    path = geometry_csv_paths[1]
    result = load_foong_shares(path)
    assert result["iso3"].tolist() == ["AAA", "CCC", "DDD", "ZZZ"]
    share_columns = ["low_share", "mid_share", "high_share"]
    assert result[share_columns].sum(axis=1).tolist() == pytest.approx([1.0] * 4)

    selected = load_foong_shares(path, iso3=["DDD", "AAA", "DDD"])
    assert selected["iso3"].tolist() == ["AAA", "DDD"]
    empty = load_foong_shares(path, iso3=[])
    assert empty.empty
    assert list(empty.columns) == [
        "iso3", "low_share", "mid_share", "high_share", "assumption_flag",
    ]


def test_load_foong_shares_missing_class(tmp_path):
    path = tmp_path / "foong.csv"
    path.write_text(
        "Country,Type,Height,Value\n"
        "AAA,Low,Gross,2\nAAA,High,Gross,6\n",
        encoding="utf-8",
    )
    row = load_foong_shares(path).iloc[0]
    assert row[["low_share", "mid_share", "high_share"]].tolist() == pytest.approx(
        [0.25, 0.0, 0.75]
    )
    assert row["assumption_flag"] == 1


def test_load_foong_shares_missing_height(geometry_csv_paths):
    row = load_foong_shares(
        geometry_csv_paths[1], height="Net", iso3="DDD",
    ).iloc[0]
    assert row["low_share"] == pytest.approx(1.0 / 3.0)
    assert row["assumption_flag"] == 1


def test_load_foong_shares_invalid_height(geometry_csv_paths):
    with pytest.raises(ValueError, match="height"):
        load_foong_shares(geometry_csv_paths[1], height="gross")


def test_load_foong_shares_unknown_type(tmp_path):
    path = tmp_path / "foong.csv"
    path.write_text(
        "Country,Type,Height,Value\nAAA,Other,Gross,2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown Foong Type"):
        load_foong_shares(path)


def test_country_components_net(geometry_csv_paths):
    row = country_component_ratios(
        *geometry_csv_paths, wwr_by_class=WWR, height="Net", iso3="AAA",
    ).iloc[0]
    assert row["r_wall"] == pytest.approx(1.11)
    assert row["r_win"] == pytest.approx(0.49)
    assert row["r_roof_floor"] == pytest.approx(0.435)
    assert row["wall_ratio"] == pytest.approx(1.6)
    assert row["assumption_flag"] == 0


@pytest.mark.parametrize("name", ["low", "mid", "high"])
@pytest.mark.parametrize("invalid", [-0.1, 1.1, float("nan")])
def test_country_components_invalid_wwr(geometry_csv_paths, name, invalid):
    wwr = dict(WWR, **{name: invalid})
    with pytest.raises(ValueError, match="WWR"):
        country_component_ratios(*geometry_csv_paths, wwr_by_class=wwr)


def test_country_components_missing_wwr(geometry_csv_paths):
    with pytest.raises(ValueError, match="Missing WWR"):
        country_component_ratios(
            *geometry_csv_paths, wwr_by_class={"low": 0.25, "mid": 0.3},
        )


@pytest.mark.parametrize(
    "wall,floor,message",
    [
        (0, 2, "wall_ratio"),
        (-1, 2, "wall_ratio"),
        ("nan", 2, "wall_ratio"),
        ("inf", 2, "wall_ratio"),
        (1, 0, "floor_ratio"),
        (1, 0.5, "floor_ratio"),
        (1, "nan", "floor_ratio"),
        (1, "inf", "floor_ratio"),
    ],
)
def test_country_components_invalid_geometry(
    geometry_csv_paths, wall, floor, message,
):
    geometry_csv_paths[0].write_text(
        f"country,typology,wall_ratio,floor_ratio\nAAA,low-rise,{wall},{floor}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        country_component_ratios(*geometry_csv_paths, wwr_by_class=WWR)
