"""Equation, domain, and consistency tests for scalar VDD kernels."""

from __future__ import annotations

import pytest

from src.core.cooling import (
    dt_lat,
    humidity_ratio,
    t_bal,
    t_eff,
    vdd_day_dry,
    vdd_day_hum,
)


@pytest.mark.parametrize(
    ("q_sh", "expected"),
    [
        (0.0, 0.0),
        (0.02, 0.02 / 0.98),
        (0.5, 1.0),
    ],
)
def test_humidity_ratio(q_sh: float, expected: float) -> None:
    result = humidity_ratio(q_sh)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("w", "w_in", "g_lat", "expected"),
    [
        (0.020, 0.012, 0.0, 600.0 * 0.008 / 3.0),
        (0.012, 0.012, 0.0, 0.0),
        (0.008, 0.012, 0.0, 0.0),
        # Latent gain offsets a drier outdoor state before clipping (Eq. 2).
        (0.008, 0.012, 3.0, (600.0 * -0.004 + 3.0) / 3.0),
        (0.008, 0.012, 1.0, 0.0),
        (0.012, 0.012, 1.5, 0.5),
    ],
)
def test_dt_lat_manuscript_eq2(w: float, w_in: float, g_lat: float, expected: float) -> None:
    result = dt_lat(600.0, w, w_in, g_lat, 3.0)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


def test_t_bal() -> None:
    # 26 - (0.1 * 100 + 5) / 3 = 21 °C.
    result = t_bal(26.0, 0.1, 100.0, 5.0, 3.0)
    assert isinstance(result, float)
    assert result == pytest.approx(21.0)


def test_dt_lat() -> None:
    # 600 * 0.01 / 3 = 2 K.
    result = dt_lat(600.0, 0.02, 0.01, 0.0, 3.0)
    assert isinstance(result, float)
    assert result == pytest.approx(2.0)


def test_t_eff() -> None:
    result = t_eff(23.0, 2.0)
    assert isinstance(result, float)
    assert result == pytest.approx(25.0)


@pytest.mark.parametrize(
    ("t_out", "tb", "expected"),
    [
        (27.0, 24.0, 3.0),
        (24.0, 24.0, 0.0),
        (21.0, 24.0, 0.0),
    ],
)
def test_vdd_day_dry(t_out: float, tb: float, expected: float) -> None:
    result = vdd_day_dry(t_out, tb)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("effective", "tb", "expected"),
    [
        (29.0, 24.0, 5.0),
        (24.0, 24.0, 0.0),
        (22.0, 24.0, 0.0),
    ],
)
def test_vdd_day_hum(effective: float, tb: float, expected: float) -> None:
    result = vdd_day_hum(effective, tb)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("q_sh", [-0.01, 1.0, 1.1])
def test_humidity_ratio_invalid_domain(q_sh: float) -> None:
    with pytest.raises(ValueError):
        humidity_ratio(q_sh)


def test_dt_lat_negative_reference() -> None:
    with pytest.raises(ValueError):
        dt_lat(600.0, 0.02, -0.01, 0.0, 3.0)


@pytest.mark.parametrize("h", [0.0, -1.0])
def test_t_bal_invalid_h(h: float) -> None:
    with pytest.raises(ValueError):
        t_bal(26.0, 0.1, 100.0, 5.0, h)


@pytest.mark.parametrize("h", [0.0, -1.0])
def test_dt_lat_invalid_h(h: float) -> None:
    with pytest.raises(ValueError):
        dt_lat(600.0, 0.01, 0.0, 0.0, h)


def test_dt_lat_negative_lam() -> None:
    with pytest.raises(ValueError):
        dt_lat(-1.0, 0.01, 0.0, 0.0, 3.0)


def test_dt_lat_negative_g_lat() -> None:
    with pytest.raises(ValueError):
        dt_lat(600.0, 0.01, 0.0, -1.0, 3.0)


@pytest.mark.parametrize(
    ("lam", "dw"),
    [(600.0, 0.0), (0.0, 0.01), (0.0, 0.0)],
)
def test_dt_lat_zero_latent_term(lam: float, dw: float) -> None:
    assert dt_lat(lam, dw, 0.0, 0.0, 3.0) == 0.0


@pytest.mark.parametrize("t_sp", [20.0, 24.0, 28.0])
@pytest.mark.parametrize("h", [0.5, 3.0, 10.0])
def test_t_bal_without_gains(t_sp: float, h: float) -> None:
    assert t_bal(t_sp, 0.0, 200.0, 0.0, h) == t_sp


@pytest.mark.parametrize("t", [18.0, 24.0, 30.0])
@pytest.mark.parametrize("tb", [20.0, 24.0, 28.0])
@pytest.mark.parametrize("h", [0.5, 3.0])
@pytest.mark.parametrize(
    ("lam", "dw"),
    [(600.0, 0.0), (0.0, 0.01), (0.0, 0.0)],
)
def test_dry_humid_equality_without_latent_term(
    t: float,
    tb: float,
    h: float,
    lam: float,
    dw: float,
) -> None:
    effective = t_eff(t, dt_lat(lam, dw, 0.0, 0.0, h))
    assert vdd_day_hum(effective, tb) == vdd_day_dry(t, tb)


@pytest.mark.parametrize("t", [15.0, 23.0, 24.0, 32.0])
@pytest.mark.parametrize("tb", [20.0, 24.0, 28.0])
@pytest.mark.parametrize("h", [0.5, 3.0, 10.0])
@pytest.mark.parametrize("lam", [100.0, 600.0])
@pytest.mark.parametrize("dw", [0.001, 0.01, 0.02])
def test_humid_vdd_at_least_dry_vdd(
    t: float,
    tb: float,
    h: float,
    lam: float,
    dw: float,
) -> None:
    effective = t_eff(t, dt_lat(lam, dw, 0.0, 0.0, h))
    assert vdd_day_hum(effective, tb) >= vdd_day_dry(t, tb)


def test_humidity_initiates_cooling() -> None:
    t = 23.0
    tb = 24.0
    effective = t_eff(t, dt_lat(600.0, 0.01, 0.0, 0.0, 3.0))

    assert t <= tb < effective
    assert vdd_day_dry(t, tb) == 0.0
    assert vdd_day_hum(effective, tb) == pytest.approx(1.0)


def test_monthly_vdd_over_five_synthetic_days() -> None:
    # The run layer performs these sums; core supplies daily kernels.
    temperatures = [20.0, 23.0, 24.0, 26.0, 28.0]
    outdoor_ratios = [0.005, 0.020, 0.010, 0.015, 0.025]
    specific_humidities = [w / (1.0 + w) for w in outdoor_ratios]
    w_in = 0.010
    h = 3.0
    lam = 600.0
    tb = t_bal(26.0, 0.02, 150.0, 3.0, h)
    assert tb == pytest.approx(24.0)

    dry_daily = [vdd_day_dry(t, tb) for t in temperatures]
    humid_daily = [
        vdd_day_hum(
            t_eff(
                t,
                dt_lat(lam, humidity_ratio(q), w_in, 0.0, h),
            ),
            tb,
        )
        for t, q in zip(temperatures, specific_humidities)
    ]

    # dw = [0, .010, 0, .005, .015]; dT = [0, 2, 0, 1, 3] K.
    # Effective temperatures = [20, 25, 24, 27, 31] °C.
    assert dry_daily == pytest.approx([0.0, 0.0, 0.0, 2.0, 4.0])
    assert humid_daily == pytest.approx([0.0, 1.0, 0.0, 3.0, 7.0])
    assert sum(dry_daily) == pytest.approx(6.0)
    assert sum(humid_daily) == pytest.approx(11.0)


    from src.core.cooling import saturation_vapor_pressure

    result = saturation_vapor_pressure(0.0)
    assert isinstance(result, float)
    assert result == 610.94


def test_saturation_vapor_pressure_at_25() -> None:
    from src.core.cooling import saturation_vapor_pressure

    assert saturation_vapor_pressure(25.0) == pytest.approx(3161.7, rel=1e-3)


def test_saturation_vapor_pressure_monotonic() -> None:
    from src.core.cooling import saturation_vapor_pressure

    temperatures = [-40.0, -20.0, 0.0, 25.0, 50.0]
    pressures = [saturation_vapor_pressure(t) for t in temperatures]
    assert all(a < b for a, b in zip(pressures, pressures[1:]))


@pytest.mark.parametrize("t", [-41.0, 51.0])
def test_psychrometric_invalid_temperature(t: float) -> None:
    from src.core.cooling import (
        humidity_ratio_from_rh,
        saturation_vapor_pressure,
        vapor_pressure,
    )

    with pytest.raises(ValueError):
        saturation_vapor_pressure(t)
    with pytest.raises(ValueError):
        vapor_pressure(t, 60.0)
    with pytest.raises(ValueError):
        humidity_ratio_from_rh(t, 60.0)


@pytest.mark.parametrize("rh", [-1.0, 101.0])
def test_psychrometric_invalid_relative_humidity(rh: float) -> None:
    from src.core.cooling import humidity_ratio_from_rh, vapor_pressure

    with pytest.raises(ValueError):
        vapor_pressure(25.0, rh)
    with pytest.raises(ValueError):
        humidity_ratio_from_rh(25.0, rh)


@pytest.mark.parametrize(
    ("rh", "expected"),
    [(0.0, 0.0), (50.0, 305.47), (100.0, 610.94)],
)
def test_vapor_pressure(rh: float, expected: float) -> None:
    from src.core.cooling import vapor_pressure

    result = vapor_pressure(0.0, rh)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("p", [0.0, -1.0])
def test_humidity_ratio_from_rh_invalid_pressure(p: float) -> None:
    from src.core.cooling import humidity_ratio_from_rh

    with pytest.raises(ValueError):
        humidity_ratio_from_rh(25.0, 60.0, p)


@pytest.mark.parametrize(
    ("t", "rh", "p"),
    [(50.0, 100.0, 5000.0), (0.0, 100.0, 610.94)],
)
def test_humidity_ratio_from_rh_vapor_pressure_not_below_total(
    t: float, rh: float, p: float
) -> None:
    from src.core.cooling import humidity_ratio_from_rh

    with pytest.raises(ValueError):
        humidity_ratio_from_rh(t, rh, p)


def test_humidity_ratio_from_rh_at_25_and_60_percent() -> None:
    from src.core.cooling import humidity_ratio_from_rh

    result = humidity_ratio_from_rh(25.0, 60.0)
    assert isinstance(result, float)
    assert result == pytest.approx(0.011868, rel=1e-3)


def test_humidity_ratio_from_rh_zero_relative_humidity() -> None:
    from src.core.cooling import humidity_ratio_from_rh

    result = humidity_ratio_from_rh(25.0, 0.0)
    assert isinstance(result, float)
    assert result == 0.0


def test_humidity_ratio_from_rh_custom_pressure() -> None:
    from src.core.cooling import humidity_ratio_from_rh

    # At 0 °C and 100% RH, e = 610.94 Pa.
    expected = 0.62198 * 610.94 / (90000.0 - 610.94)
    assert humidity_ratio_from_rh(0.0, 100.0, 90000.0) == pytest.approx(expected)


def test_dt_lat_with_reference_from_rh() -> None:
    from src.core.cooling import humidity_ratio_from_rh

    w_in = humidity_ratio_from_rh(26.0, 60.0)
    rise = dt_lat(1.0, 0.020, w_in, 0.0, 1.0)
    assert rise > 0.0
    assert rise == pytest.approx(0.020 - w_in)
    assert dt_lat(1.0, 0.008, w_in, 0.0, 1.0) == 0.0
    assert dt_lat(1.0, w_in, w_in, 0.0, 1.0) == 0.0


@pytest.mark.parametrize("t", [-40.0, 0.0, 25.0, 50.0])
def test_humidity_ratio_from_rh_increases_with_relative_humidity(t: float) -> None:
    from src.core.cooling import humidity_ratio_from_rh

    assert humidity_ratio_from_rh(t, 100.0) > humidity_ratio_from_rh(t, 50.0)


@pytest.mark.parametrize(
    ("q_person_sens", "f_pc", "expected"),
    [(70.0, 35.0, 2.0), (70.0, 70.0, 1.0), (0.0, 35.0, 0.0)],
)
def test_g_occ(
    q_person_sens: float, f_pc: float, expected: float
) -> None:
    from src.core.cooling import g_occ

    result = g_occ(q_person_sens, f_pc)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("f_pc", [0.0, -35.0])
def test_g_occ_invalid_floor_area(f_pc: float) -> None:
    from src.core.cooling import g_occ

    with pytest.raises(ValueError, match="f_pc"):
        g_occ(70.0, f_pc)


def test_g_occ_negative_person_gain() -> None:
    from src.core.cooling import g_occ

    with pytest.raises(ValueError, match="q_person_sens"):
        g_occ(-1.0, 35.0)


@pytest.mark.parametrize(
    ("occupant", "lighting", "appliances", "expected"),
    [(2.0, 3.5, 4.0, 9.5), (0.0, 0.0, 0.0, 0.0)],
)
def test_g_int(
    occupant: float,
    lighting: float,
    appliances: float,
    expected: float,
) -> None:
    from src.core.cooling import g_int

    result = g_int(occupant, lighting, appliances)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("occupant", "lighting", "appliances", "invalid"),
    [
        (-1.0, 2.0, 3.0, "g_occ"),
        (1.0, -2.0, 3.0, "g_light"),
        (1.0, 2.0, -3.0, "g_app"),
    ],
)
def test_g_int_negative_inputs(
    occupant: float,
    lighting: float,
    appliances: float,
    invalid: str,
) -> None:
    from src.core.cooling import g_int

    with pytest.raises(ValueError, match=invalid):
        g_int(occupant, lighting, appliances)
