"""Tests for vintage-share and gamma data plumbing."""

from __future__ import annotations

from io import StringIO

import pandas as pd
import pytest

from src.data.building_stock import initial_stock, load_gamma, load_vintage_shares


SHARES_CSV = (
    "country,before1970,1970s,1980s,1990s,2000s,2010s\n"
    "CHN,10,10,20,20,20,19.99\n"
    "JPN,5,15,20,20,20,20\n"
)

GAMMA_CSV = (
    "iso3,building_type,gamma\n"
    "CHN,res,3.5\n"
    "CHN,nres,7.0\n"
    "JPN,res,4.25\n"
)


def test_shares_are_tidy_and_renormalized() -> None:
    shares = load_vintage_shares(StringIO(SHARES_CSV))
    assert list(shares.columns) == ["iso3", "vintage", "share"]
    assert len(shares) == 12
    assert shares["share"].between(0.0, 1.0).all()
    assert shares.groupby("iso3")["share"].sum().to_dict() == {
        "CHN": 1.0,
        "JPN": 1.0,
    }
    china = shares.loc[shares["iso3"].eq("CHN")].set_index("vintage")["share"]
    assert list(china.index) == [
        "before1970", "1970s", "1980s", "1990s", "2000s", "2010s",
    ]
    assert china["before1970"] == pytest.approx(10.0 / 99.99)
    assert china["2010s"] == pytest.approx(19.99 / 99.99)


@pytest.mark.parametrize("iso3", ["CHN", ["CHN"]])
def test_share_country_filter(iso3: str | list[str]) -> None:
    shares = load_vintage_shares(StringIO(SHARES_CSV), iso3=iso3)
    assert shares["iso3"].unique().tolist() == ["CHN"]
    assert len(shares) == 6


@pytest.mark.parametrize("iso3", ["XXX", ["CHN", "XXX"]])
def test_unknown_share_country(iso3: str | list[str]) -> None:
    with pytest.raises(ValueError, match="XXX"):
        load_vintage_shares(StringIO(SHARES_CSV), iso3=iso3)


def test_initial_stock_hand_calculation() -> None:
    shares = pd.DataFrame({
        "iso3": ["CHN", "CHN"],
        "vintage": ["before1970", "2010s"],
        "share": [0.25, 0.75],
    })
    original = shares.copy(deep=True)
    assert initial_stock(shares, 200.0) == {
        "before1970": 50.0,
        "2010s": 150.0,
    }
    pd.testing.assert_frame_equal(shares, original)


def test_loaded_shares_conserve_initial_total() -> None:
    shares = load_vintage_shares(StringIO(SHARES_CSV), iso3="CHN")
    assert sum(initial_stock(shares, 1234.0).values()) == pytest.approx(1234.0)


@pytest.mark.parametrize("total", [0.0, -1.0])
def test_initial_stock_rejects_nonpositive_total(total: float) -> None:
    shares = load_vintage_shares(StringIO(SHARES_CSV), iso3="CHN")
    with pytest.raises(ValueError, match="f_tot_2020"):
        initial_stock(shares, total)


def test_initial_stock_rejects_empty_or_multiple_countries() -> None:
    shares = load_vintage_shares(StringIO(SHARES_CSV))
    with pytest.raises(ValueError, match="empty"):
        initial_stock(shares.iloc[:0], 100.0)
    with pytest.raises(ValueError, match="one country"):
        initial_stock(shares, 100.0)


def test_load_gamma_is_a_documented_stub() -> None:
    with pytest.raises(NotImplementedError, match="floor_area_pop.csv"):
        load_gamma(StringIO(GAMMA_CSV))
