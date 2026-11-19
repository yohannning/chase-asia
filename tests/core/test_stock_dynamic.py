"""Equation and domain tests for scalar stock kernels."""

from __future__ import annotations

import math

import pytest

from src.core.stock_dynamic import floor_area_total, floor_per_capita, urban_density


def test_urban_density_is_a_documented_stub() -> None:
    with pytest.raises(NotImplementedError, match="floor_area_pop.csv"):
        urban_density(1e6, 0.5, 100.0)


def test_floor_per_capita_is_a_documented_stub() -> None:
    with pytest.raises(NotImplementedError, match="Supplementary Note S2"):
        floor_per_capita(50.0, 20000.0, 3.62)


def test_floor_area_total() -> None:
    result = floor_area_total(2, 30.0)
    assert isinstance(result, float)
    assert result == 60.0


@pytest.mark.parametrize("pop", [0.0, -1.0, math.nan])
def test_floor_area_total_invalid_pop(pop: float) -> None:
    with pytest.raises(ValueError, match="pop"):
        floor_area_total(pop, 30.0)


@pytest.mark.parametrize("f_pc", [0.0, -1.0, math.nan])
def test_floor_area_total_invalid_f_pc(f_pc: float) -> None:
    with pytest.raises(ValueError, match="f_pc"):
        floor_area_total(2.0, f_pc)


from src.core.stock_dynamic import demolition_rate, survival


def test_survival_at_lifetime() -> None:
    result = survival(35.0, 35.0)
    assert isinstance(result, float)
    assert result == 0.5


def test_survival_at_zero() -> None:
    assert survival(0.0, 35.0, 3.0) == pytest.approx(1.0, abs=1e-2)


def test_survival_monotonic() -> None:
    values = [survival(float(age), 35.0) for age in range(0, 71, 10)]
    assert all(previous > current for previous, current in zip(values, values[1:]))


def test_survival_n_sd_sharpens_transition() -> None:
    assert survival(34.0, 35.0, 4.0) > survival(34.0, 35.0, 3.0)
    assert survival(36.0, 35.0, 4.0) < survival(36.0, 35.0, 3.0)


@pytest.mark.parametrize("lifetime", [0.0, -1.0, math.nan])
def test_survival_invalid_lifetime(lifetime: float) -> None:
    with pytest.raises(ValueError, match="lifetime"):
        survival(10.0, lifetime)


@pytest.mark.parametrize("n_sd", [0.0, -1.0, math.nan])
def test_survival_invalid_n_sd(n_sd: float) -> None:
    with pytest.raises(ValueError, match="n_sd"):
        survival(10.0, 35.0, n_sd)


@pytest.mark.parametrize(("age_prev", "age"), [(-5.0, 0.0), (-10.0, -5.0)])
def test_demolition_rate_nonpositive_age(age_prev: float, age: float) -> None:
    assert demolition_rate(age_prev, age, 35.0) == 1e-6


def test_demolition_rate_hand_calculated() -> None:
    sigma = 30.0 / 3.0
    s_prev = 0.5 * math.erfc((25.0 - 30.0) / (sigma * math.sqrt(2.0)))
    s_age = 0.5 * math.erfc((30.0 - 30.0) / (sigma * math.sqrt(2.0)))
    expected = 1.0 - s_age / s_prev
    result = demolition_rate(25.0, 30.0, 30.0)
    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("age_prev", "age", "expected"),
    [(1000.0, 1005.0, 0.99), (0.0, 1e-6, 1e-6)],
)
def test_demolition_rate_clip(age_prev: float, age: float, expected: float) -> None:
    assert demolition_rate(age_prev, age, 35.0) == expected


@pytest.mark.parametrize(
    ("age_prev", "age"),
    [
        (30.0, 30.0),
        (35.0, 30.0),
        (0.0, 0.0),
        (0.0, -5.0),
        (math.nan, 30.0),
        (25.0, math.nan),
    ],
)
def test_demolition_rate_invalid_ages(age_prev: float, age: float) -> None:
    with pytest.raises(ValueError, match="age_prev"):
        demolition_rate(age_prev, age, 35.0)


@pytest.mark.parametrize("lifetime", [0.0, -1.0, math.nan])
def test_demolition_rate_invalid_lifetime(lifetime: float) -> None:
    with pytest.raises(ValueError, match="lifetime"):
        demolition_rate(25.0, 30.0, lifetime)


@pytest.mark.parametrize("n_sd", [0.0, -1.0, math.nan])
def test_demolition_rate_invalid_n_sd(n_sd: float) -> None:
    with pytest.raises(ValueError, match="n_sd"):
        demolition_rate(25.0, 30.0, 35.0, n_sd)




import math

import pytest

from src.core.stock_dynamic import (
    avoided_demolition,
    extra_renovation,
    renovation_target_baseline,
    renovation_target_policy,
    rr_period,
)


@pytest.mark.parametrize(
    ("rr_annual", "expected"),
    [(0.0, 0.0), (1.0, 1.0), (0.025, 1.0 - 0.975**5)],
)
def test_rr_period(rr_annual: float, expected: float) -> None:
    result = rr_period(rr_annual, 5.0)
    assert isinstance(result, float)
    assert result == expected


def test_rr_period_fractional_years() -> None:
    assert rr_period(0.25, 0.5) == pytest.approx(1.0 - math.sqrt(0.75))


@pytest.mark.parametrize("alpha_max", [0.0, 0.14, 0.373, 0.375, 1.0])
@pytest.mark.parametrize("gross_demolition", [0.0, 100.0, 1e6])
def test_baseline_consistency(alpha_max: float, gross_demolition: float) -> None:
    target = renovation_target_baseline(alpha_max, gross_demolition)
    avoided = avoided_demolition(target, alpha_max, gross_demolition)
    assert isinstance(target, float)
    assert isinstance(avoided, float)
    assert target == alpha_max * gross_demolition
    assert avoided == target
    assert extra_renovation(target, avoided, 1e6) == 0.0


@pytest.mark.parametrize(
    ("rr_p", "prev_stock", "expected"),
    [
        (0.0, 1e6, 0.0),
        (1.0, 1e6, 1e6),
        (0.25, 100.0, 25.0),
        (0.25, 0.0, 0.0),
    ],
)
def test_renovation_target_policy(
    rr_p: float, prev_stock: float, expected: float
) -> None:
    result = renovation_target_policy(rr_p, prev_stock)
    assert isinstance(result, float)
    assert result == expected


@pytest.mark.parametrize("target", [0.0, 10.0, 1000.0, 1e6])
@pytest.mark.parametrize("alpha_max", [0.0, 0.14, 0.625, 1.0])
@pytest.mark.parametrize("gross_demolition", [0.0, 100.0, 1e6])
def test_avoided_demolition_bounds(
    target: float, alpha_max: float, gross_demolition: float
) -> None:
    result = avoided_demolition(target, alpha_max, gross_demolition)
    assert 0.0 <= result <= alpha_max * gross_demolition
    assert result <= target


@pytest.mark.parametrize(
    ("target", "alpha_max", "gross_demolition", "expected"),
    [(100.0, 0.25, 200.0, 50.0), (20.0, 0.25, 200.0, 20.0)],
)
def test_avoided_demolition(
    target: float, alpha_max: float, gross_demolition: float, expected: float
) -> None:
    assert avoided_demolition(target, alpha_max, gross_demolition) == expected


@pytest.mark.parametrize(
    ("target", "avoided", "surviving_stock", "expected"),
    [
        (100.0, 30.0, 200.0, 70.0),
        (100.0, 30.0, 50.0, 50.0),
        (100.0, 100.0, 200.0, 0.0),
        (100.0, 120.0, 200.0, 0.0),
        (100.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 100.0, 0.0),
    ],
)
def test_extra_renovation(
    target: float, avoided: float, surviving_stock: float, expected: float
) -> None:
    result = extra_renovation(target, avoided, surviving_stock)
    assert isinstance(result, float)
    assert result == expected


def test_legacy_ind_policy() -> None:
    rate = rr_period(0.0125, 5.0)
    expected_rate = 1.0 - 0.9875**5
    assert rate == pytest.approx(expected_rate, rel=1e-12)
    target = renovation_target_policy(rate, 1e6)
    assert target == pytest.approx(expected_rate * 1e6, rel=1e-12)


@pytest.mark.parametrize("rr_annual", [-0.01, 1.01, math.nan])
def test_rr_period_invalid_rate(rr_annual: float) -> None:
    with pytest.raises(ValueError, match="rr_annual"):
        rr_period(rr_annual, 5.0)


@pytest.mark.parametrize("n_years", [0.0, -1.0, math.nan])
def test_rr_period_invalid_years(n_years: float) -> None:
    with pytest.raises(ValueError, match="n_years"):
        rr_period(0.025, n_years)


@pytest.mark.parametrize("alpha_max", [-0.01, 1.01, math.nan])
def test_baseline_invalid_alpha(alpha_max: float) -> None:
    with pytest.raises(ValueError, match="alpha_max"):
        renovation_target_baseline(alpha_max, 100.0)


@pytest.mark.parametrize("gross_demolition", [-1.0, math.nan])
def test_baseline_invalid_demolition(gross_demolition: float) -> None:
    with pytest.raises(ValueError, match="gross_demolition"):
        renovation_target_baseline(0.5, gross_demolition)


@pytest.mark.parametrize("rr_p", [-0.01, 1.01, math.nan])
def test_policy_invalid_rate(rr_p: float) -> None:
    with pytest.raises(ValueError, match="rr_p"):
        renovation_target_policy(rr_p, 1e6)


@pytest.mark.parametrize("prev_stock", [-1.0, math.nan])
def test_policy_invalid_stock(prev_stock: float) -> None:
    with pytest.raises(ValueError, match="prev_stock"):
        renovation_target_policy(0.1, prev_stock)


@pytest.mark.parametrize("renovation_target", [-1.0, math.nan])
def test_avoided_invalid_target(renovation_target: float) -> None:
    with pytest.raises(ValueError, match="renovation_target"):
        avoided_demolition(renovation_target, 0.5, 100.0)


@pytest.mark.parametrize("alpha_max", [-0.01, 1.01, math.nan])
def test_avoided_invalid_alpha(alpha_max: float) -> None:
    with pytest.raises(ValueError, match="alpha_max"):
        avoided_demolition(100.0, alpha_max, 100.0)


@pytest.mark.parametrize("gross_demolition", [-1.0, math.nan])
def test_avoided_invalid_demolition(gross_demolition: float) -> None:
    with pytest.raises(ValueError, match="gross_demolition"):
        avoided_demolition(100.0, 0.5, gross_demolition)


@pytest.mark.parametrize("renovation_target", [-1.0, math.nan])
def test_extra_invalid_target(renovation_target: float) -> None:
    with pytest.raises(ValueError, match="renovation_target"):
        extra_renovation(renovation_target, 10.0, 100.0)


@pytest.mark.parametrize("avoided", [-1.0, math.nan])
def test_extra_invalid_avoided(avoided: float) -> None:
    with pytest.raises(ValueError, match="avoided"):
        extra_renovation(100.0, avoided, 100.0)


@pytest.mark.parametrize("surviving_stock", [-1.0, math.nan])
def test_extra_invalid_stock(surviving_stock: float) -> None:
    with pytest.raises(ValueError, match="surviving_stock"):
        extra_renovation(100.0, 10.0, surviving_stock)

