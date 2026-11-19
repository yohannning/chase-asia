"""Hand-computed equations and domain checks for envelope coefficients."""

from __future__ import annotations

import pytest

from src.core.envelope import (
    ach_inf,
    alpha_sol,
    h_inf,
    h_total,
    h_tr,
    lam,
)


@pytest.mark.parametrize(
    "function,args,expected",
    [
        # .5*.84 + 2*.36 + (.3+.3)*.25 = 1.29.
        (h_tr, (0.5, 2.0, 0.3, 0.3, 0.84, 0.36, 0.25), 1.29),
        # Unequal component U-values and independently weighted ratios.
        (h_tr, (1.2, 3.0, 0.8, 1.0, 2.28, 1.32, 0.225), 7.101),
        (ach_inf, (10.0, 20.0), 0.5),
        (h_inf, (1.15, 1005.0, 0.5, 2.4), 0.38525),
        (lam, (1.15, 2450000.0, 0.5, 2.4), 939.1666666666666),
        (h_total, (1.29, 0.38525), 1.67525),
        # .36 * .6 * .5 * .5 = .054.
        (alpha_sol, (0.36, 0.6, 0.5, 0.5), 0.054),
    ],
)
def test_hand_computed_coefficients(function, args, expected):
    result = function(*args)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "function,args,expected",
    [
        (h_tr, (0.0, 0.0, 0.0, 0.0, 0.84, 0.36, 1.0), 0.0),
        (h_tr, (0.5, 2.0, 0.3, 0.3, 1.2, 0.0, 0.25), 0.75),
        (h_tr, (0.5, 2.0, 0.3, 0.3, 0.0, 1.2, 0.25), 2.55),
        (h_tr, (0.5, 2.0, 0.3, 0.3, 0.84, 0.36, 1.0), 1.74),
        (h_tr, (0.5, 2.0, 0.3, 0.3, 0.84, 0.36, 0.0), 1.14),
        (ach_inf, (0.0, 20.0), 0.0),
        (h_inf, (1.15, 1005.0, 0.0, 2.4), 0.0),
        (lam, (1.15, 2450000.0, 0.0, 2.4), 0.0),
        (h_total, (0.0, 0.0), 0.0),
        (h_total, (0.0, 1.0), 1.0),
        (h_total, (1.0, 0.0), 1.0),
        (alpha_sol, (1.2, 1.0, 1.0, 1.0), 1.2),
        (alpha_sol, (0.48, 0.6, 0.5, 0.5), 0.072),
    ],
)
def test_valid_boundaries(function, args, expected):
    assert function(*args) == pytest.approx(expected)


@pytest.mark.parametrize("index", range(4))
def test_zero_solar_factor(index):
    args = [0.36, 0.6, 0.5, 0.5]
    args[index] = 0.0
    assert alpha_sol(*args) == 0.0


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("invalid", [-0.1, float("nan")])
def test_negative_or_nan_u_value(index, invalid):
    args = [0.5, 2.0, 0.3, 0.3, 0.84, 0.36, 0.25]
    args[index] = invalid
    with pytest.raises(ValueError):
        h_tr(*args)


@pytest.mark.parametrize("index", [4, 5, 6])
@pytest.mark.parametrize("invalid", [-0.1, float("nan")])
def test_h_tr_geometry_guards(index, invalid):
    args = [0.5, 2.0, 0.3, 0.3, 0.84, 0.36, 0.25]
    args[index] = invalid
    with pytest.raises(ValueError):
        h_tr(*args)


def test_h_tr_requires_positive_facade_area():
    with pytest.raises(ValueError, match="r_wall .* r_win"):
        h_tr(0.5, 2.0, 0.3, 0.3, 0.0, 0.0, 0.25)


@pytest.mark.parametrize(
    "n50,n_div",
    [
        (-1.0, 20.0),
        (float("nan"), 20.0),
        (10.0, 0.0),
        (10.0, -1.0),
        (10.0, float("nan")),
    ],
)
def test_ach_inf_guards(n50, n_div):
    with pytest.raises(ValueError):
        ach_inf(n50, n_div)


@pytest.mark.parametrize(
    "function,args",
    [
        (h_inf, (1.15, 1005.0, 0.5, 2.4)),
        (lam, (1.15, 2450000.0, 0.5, 2.4)),
    ],
)
@pytest.mark.parametrize(
    "index,invalid",
    [
        (0, 0.0), (0, -1.0), (0, float("nan")),
        (1, 0.0), (1, -1.0), (1, float("nan")),
        (2, -0.1), (2, float("nan")),
        (3, 0.0), (3, -1.0), (3, float("nan")),
    ],
)
def test_infiltration_coefficient_guards(function, args, index, invalid):
    values = list(args)
    values[index] = invalid
    with pytest.raises(ValueError):
        function(*values)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("invalid", [-0.1, float("nan")])
def test_h_total_guards(index, invalid):
    args = [1.29, 0.38525]
    args[index] = invalid
    with pytest.raises(ValueError):
        h_total(*args)


@pytest.mark.parametrize("invalid", [-1.0, float("nan")])
def test_alpha_sol_window_ratio_guard(invalid):
    with pytest.raises(ValueError):
        alpha_sol(invalid, 0.6, 0.5, 0.5)


@pytest.mark.parametrize("index", [1, 2, 3])
@pytest.mark.parametrize("invalid", [-0.1, 1.1, float("nan")])
def test_alpha_sol_factor_guards(index, invalid):
    args = [0.36, 0.6, 0.5, 0.5]
    args[index] = invalid
    with pytest.raises(ValueError):
        alpha_sol(*args)
