"""Tests for set-structured stock balances and renovation allocation."""

from __future__ import annotations

import pytest

from src.core.stock_dynamic import (
    avoided_demolition,
    extra_renovation,
    renovation_target_baseline,
    renovation_target_policy,
    rr_period,
)
from src.core.stock_dynamic import demolition_rate
from src.run.stock_dynamic import (
    VINTAGES_2020,
    _allocate,
    _eligible,
    country_lifetime,
    decade_vintage,
    effective_age,
    rv_year,
    simulate_stock,
    vintage_year,
)


def assert_bookkeeping(rows: list[dict]) -> None:
    for index, row in enumerate(rows):
        assert (
            row["original_m2"] + row["new_m2"] + row["renovated_m2"]
        ) == pytest.approx(row["realized_stock_m2"])
        assert row["renovation_activity_m2"] == pytest.approx(
            row["demolition_avoided_m2"] + row["extra_renovation_m2"]
        )
        for key in ("original_m2", "new_m2", "renovated_m2", "demolition_m2"):
            assert row[key] >= -1e-10
        if index:
            assert row["realized_stock_m2"] == pytest.approx(
                rows[index - 1]["realized_stock_m2"]
                - row["demolition_m2"] + row["new_construction_m2"],
                abs=1e-5,
            )


def test_vintage_helpers() -> None:
    assert VINTAGES_2020 == [
        "before1970", "1970s", "1980s", "1990s", "2000s", "2010s",
    ]
    assert decade_vintage(2020) == "2020s"
    assert decade_vintage(2034) == "2030s"
    assert vintage_year("before1970", {"before1970": 1965}) == 1965.0
    assert vintage_year("before1970", {"before1970": 1962}) == 1962.0
    assert vintage_year("2050s") == 2055.0
    assert vintage_year("2020s") == 2025.0
    assert rv_year("original") is None
    assert rv_year("r2040") == 2040
    assert effective_age(2030, "1990s", "original", {"1990s": 1995}) == 35.0
    assert effective_age(2030, "1990s", "r2025", {"1990s": 1995}) == 5.0


@pytest.mark.parametrize(
    ("iso3", "expected"),
    [("JPN", 35.0), ("TWN", 35.0), ("KOR", 30.0), ("CHN", 30.0)],
)
def test_country_lifetime(iso3: str, expected: float) -> None:
    assert country_lifetime(iso3) == expected


def test_explicit_lifetime_overrides() -> None:
    assert country_lifetime("JPN", overrides={"JPN": 42.0}) == 42.0
    assert country_lifetime("JPN", default=28.0, overrides={}) == 28.0
    assert country_lifetime("TWN", overrides={"JPN": 42.0}) == 30.0


def test_baseline_single_vintage_hand_calculation() -> None:
    initial = {"1990s": 100.0}
    targets = {2020: 100.0, 2025: 110.0}
    representative = {"1990s": 1995}
    rows, final = simulate_stock(
        initial, targets, 30.0, 0.0, 0.5, True,
        representative=representative,
    )
    gross = 100.0 * demolition_rate(
        effective_age(2020, "1990s", "original", representative),
        effective_age(2025, "1990s", "original", representative),
        30.0,
    )
    avoided = renovation_target_baseline(0.5, gross)
    construction = 110.0 - (100.0 - gross + avoided)
    row = rows[-1]

    assert rows[0]["original_m2"] == 100.0
    assert rows[0]["renovation_activity_m2"] == 0.0
    assert row["demolition_m2"] == pytest.approx(gross - avoided)
    assert row["demolition_avoided_m2"] == pytest.approx(avoided)
    assert row["extra_renovation_m2"] == 0.0
    assert row["renovated_m2"] == pytest.approx(avoided)
    assert row["new_m2"] == pytest.approx(construction)
    assert row["realized_stock_m2"] == pytest.approx(110.0)
    assert final[("1990s", "original")] == pytest.approx(100.0 - gross)
    assert final[("1990s", "r2025")] == pytest.approx(avoided)
    assert final[("2020s", "r2025")] == pytest.approx(construction)
    assert sum(final.values()) == pytest.approx(110.0)
    assert initial == {"1990s": 100.0}
    assert targets == {2020: 100.0, 2025: 110.0}
    assert_bookkeeping(rows)


def test_policy_newest_rescue_oldest_extra() -> None:
    # A long lifetime leaves enough old survivors for all extra renovation.
    initial = {"before1970": 50.0, "2010s": 50.0}
    rows, final = simulate_stock(
        initial, {2020: 100.0, 2025: 100.0},
        100.0, 0.025, 0.5, False,
    )
    old_demolition = 50.0 * demolition_rate(55.0, 60.0, 100.0)
    young_demolition = 50.0 * demolition_rate(5.0, 10.0, 100.0)
    target = min(100.0, renovation_target_policy(rr_period(0.025, 5), 100.0))
    avoided = avoided_demolition(
        target, 0.5, old_demolition + young_demolition,
    )
    extra = extra_renovation(
        target, avoided, 100.0 - old_demolition - young_demolition,
    )
    young_rescue = min(avoided, young_demolition)
    old_rescue = avoided - young_rescue

    assert target == pytest.approx((1.0 - 0.975**5) * 100.0)
    assert 0.0 < young_rescue < avoided < target
    assert 0.0 < extra < 50.0 - old_demolition
    # Rescue fills the newer vintage's capacity before rescuing older stock.
    assert final[("2010s", "r2025")] == pytest.approx(young_rescue)
    # All extra renovation fits in the oldest structural vintage.
    assert final[("before1970", "r2025")] == pytest.approx(old_rescue + extra)
    assert final[("before1970", "original")] == pytest.approx(
        50.0 - old_demolition - extra
    )
    assert final[("2010s", "original")] == pytest.approx(
        50.0 - young_demolition
    )
    assert rows[-1]["demolition_avoided_m2"] == pytest.approx(avoided)
    assert rows[-1]["extra_renovation_m2"] == pytest.approx(extra)
    assert rows[-1]["renovation_activity_m2"] == pytest.approx(target)
    assert_bookkeeping(rows)


def test_allocation_prorates_eligible_rv_cells_and_caps_vintage() -> None:
    weights = {
        ("1990s", "original"): 2.0,
        ("1990s", "r2025"): 6.0,
        ("2010s", "original"): 3.0,
        ("2010s", "r2025"): 1.0,
    }
    newest = _allocate(6.0, weights, ["2010s", "1990s"])
    assert newest == pytest.approx({
        ("1990s", "original"): 0.5,
        ("1990s", "r2025"): 1.5,
        ("2010s", "original"): 3.0,
        ("2010s", "r2025"): 1.0,
    })
    oldest = _allocate(6.0, weights, ["1990s", "2010s"])
    assert oldest == pytest.approx({
        ("1990s", "original"): 1.5,
        ("1990s", "r2025"): 4.5,
        ("2010s", "original"): 0.0,
        ("2010s", "r2025"): 0.0,
    })
    assert _allocate(100.0, weights, ["1990s", "2010s"]) == pytest.approx(weights)


@pytest.mark.parametrize(
    ("year", "rv", "cycle", "expected"),
    [
        (2030, "original", 25, True),
        (2030, "r2025", 25, False),
        (2049, "r2025", 25, False),
        (2050, "r2025", 25, True),
        (2025, "r2025", 0, True),
    ],
)
def test_repeat_renovation_eligibility(
    year: int, rv: str, cycle: int, expected: bool,
) -> None:
    assert _eligible(year, rv, cycle) is expected


def test_policy_has_no_eligible_stock_five_years_after_full_renovation() -> None:
    initial = {"1990s": 100.0}
    _, at_2025 = simulate_stock(
        initial, {2020: 100.0, 2025: 100.0}, 30.0, 1.0, 1.0, False,
    )
    rows, at_2030 = simulate_stock(
        initial, {2020: 100.0, 2025: 100.0, 2030: 100.0},
        30.0, 1.0, 1.0, False,
    )
    young_rate = demolition_rate(0.0, 5.0, 30.0)
    assert effective_age(2030, "1990s", "r2025") == 5.0
    # The existing normal-survival core exceeds the floor at positive age 5.
    assert young_rate == pytest.approx(0.004866336352008838)
    assert young_rate > 1e-6
    assert demolition_rate(-5.0, 0.0, 30.0) == 1e-6
    assert at_2030[("1990s", "r2025")] == pytest.approx(
        at_2025[("1990s", "r2025")] * (1.0 - young_rate)
    )
    assert rows[-1]["renovation_activity_m2"] == 0.0
    assert ("1990s", "r2030") not in at_2030
    assert_bookkeeping(rows)


def test_policy_repeat_renovation_at_cycle_boundary() -> None:
    initial = {"1990s": 100.0}
    targets = {year: 100.0 for year in range(2020, 2051, 5)}
    _, at_2045 = simulate_stock(
        initial, {year: area for year, area in targets.items() if year <= 2045},
        30.0, 1.0, 1.0, False,
    )
    rows, final = simulate_stock(initial, targets, 30.0, 1.0, 1.0, False)
    eligible_area = sum(
        area for (_, rv), area in at_2045.items()
        if _eligible(2050, rv, 25)
    )
    expected_target = min(
        eligible_area,
        renovation_target_policy(rr_period(1.0, 5), sum(at_2045.values())),
    )
    assert 0.0 < eligible_area < sum(at_2045.values())
    assert rows[-1]["renovation_activity_m2"] == pytest.approx(expected_target)
    assert ("1990s", "r2025") not in final
    assert final[("1990s", "r2050")] == pytest.approx(
        at_2045[("1990s", "r2025")]
    )
    assert_bookkeeping(rows)


def test_baseline_reports_only_allocated_rescue_when_no_cells_eligible() -> None:
    rows, final = simulate_stock(
        {"1990s": 100.0}, {2020: 100.0, 2025: 100.0, 2030: 100.0},
        30.0, 0.0, 1.0, True,
        representative={"1990s": 2025}, renovation_cycle=25,
    )
    # Original stock remains eligible, so compare against its capacity.
    _, previous = simulate_stock(
        {"1990s": 100.0}, {2020: 100.0, 2025: 100.0},
        30.0, 0.0, 1.0, True,
        representative={"1990s": 2025}, renovation_cycle=25,
    )
    eligible_demolition = previous[("1990s", "original")] * demolition_rate(
        0.0, 5.0, 30.0,
    )
    assert rows[-1]["demolition_avoided_m2"] == pytest.approx(eligible_demolition)
    assert rows[-1]["extra_renovation_m2"] == 0.0
    assert final[("1990s", "r2025")] < previous[("1990s", "r2025")]
    assert_bookkeeping(rows)


def test_new_build_and_renovation_merge_without_losing_reporting_split() -> None:
    rows, final = simulate_stock(
        {"2020s": 100.0}, {2020: 100.0, 2025: 110.0},
        30.0, 0.0, 0.5, True,
    )
    gross = 100.0 * demolition_rate(-5.0, 0.0, 30.0)
    rescued = 0.5 * gross
    construction = 10.0 + gross - rescued
    assert final[("2020s", "r2025")] == pytest.approx(rescued + construction)
    assert rows[-1]["renovated_m2"] == pytest.approx(rescued)
    assert rows[-1]["new_m2"] == pytest.approx(construction)
    assert_bookkeeping(rows)


def test_mixed_cell_reporting_survives_demolition() -> None:
    initial = {"2020s": 100.0}
    _, previous = simulate_stock(
        initial, {2020: 100.0, 2025: 110.0}, 30.0, 0.0, 0.5, True,
    )
    rows, final = simulate_stock(
        initial, {2020: 100.0, 2025: 110.0, 2030: 110.0},
        30.0, 0.0, 0.5, True,
    )
    survival_fraction = 1.0 - demolition_rate(0.0, 5.0, 30.0)
    assert final[("2020s", "r2025")] == pytest.approx(
        previous[("2020s", "r2025")] * survival_fraction
    )
    assert rows[-1]["new_m2"] == pytest.approx(
        rows[-2]["new_m2"] * survival_fraction
        + rows[-1]["new_construction_m2"]
    )
    assert_bookkeeping(rows)


def test_new_stock_becomes_renovated_on_repeat_renovation() -> None:
    rows, final = simulate_stock(
        {}, {2020: 0.0, 2025: 100.0, 2030: 100.0},
        30.0, 1.0, 1.0, False, renovation_cycle=5,
    )
    assert rows[1]["new_m2"] == 100.0
    assert rows[-1]["new_m2"] == pytest.approx(0.0)
    assert rows[-1]["renovated_m2"] == pytest.approx(100.0)
    assert final[("2020s", "r2030")] == pytest.approx(100.0)
    assert_bookkeeping(rows)


def test_empty_stock_sorted_targets_and_declining_target() -> None:
    rows, final = simulate_stock(
        {}, {2025: 100.0, 2020: 0.0}, 30.0, 0.025, 1.0, False,
    )
    assert [row["year"] for row in rows] == [2020, 2025]
    assert final == {("2020s", "r2025"): 100.0}
    assert rows[-1]["new_m2"] == 100.0
    assert_bookkeeping(rows)

    rows, _ = simulate_stock(
        {"2010s": 100.0}, {2020: 100.0, 2025: 1.0},
        30.0, 0.0, 0.0, True,
    )
    assert rows[-1]["new_construction_m2"] == 0.0
    assert rows[-1]["realized_stock_m2"] > 1.0
    assert_bookkeeping(rows)


def test_initial_year_preserves_supplied_state() -> None:
    rows, final = simulate_stock(
        {"1990s": 60.0}, {2020: 100.0}, 30.0, 0.0, 0.0, True,
    )
    assert final == {("1990s", "original"): 60.0}
    assert rows[0]["realized_stock_m2"] == 60.0
    assert rows[0]["target_stock_m2"] == 100.0
    assert rows[0]["new_construction_m2"] == 0.0


def test_transition_drops_small_cells() -> None:
    _, final = simulate_stock(
        {"1990s": 1e-7}, {2020: 1e-7, 2025: 0.0},
        30.0, 0.0, 0.0, True,
    )
    assert final == {}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"targets": {}}, "targets"),
        ({"initial_f": {"1990s": -1.0}}, "areas"),
        ({"lifetime": 0.0}, "lifetime"),
        ({"lifetime": -30.0}, "lifetime"),
        ({"step": 0}, "step"),
        ({"step": -5}, "step"),
        ({"renovation_cycle": -1}, "renovation_cycle"),
        ({"n_sd": 0.0}, "n_sd"),
        ({"rr_annual": -0.01}, "rr_annual"),
        ({"alpha_max": 1.1}, "alpha_max"),
    ],
)
def test_simulation_guards(changes: dict, message: str) -> None:
    kwargs = {
        "initial_f": {"1990s": 100.0},
        "targets": {2020: 100.0, 2025: 110.0},
        "lifetime": 30.0,
        "rr_annual": 0.0,
        "alpha_max": 0.5,
        "baseline": True,
    }
    kwargs.update(changes)
    with pytest.raises(ValueError, match=message):
        simulate_stock(**kwargs)

