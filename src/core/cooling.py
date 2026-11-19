"""Scalar dry and humid VDD equations from docs/cooling.md.

Monthly summation belongs to the run layer and is not implemented here.
"""

from __future__ import annotations

from math import exp


def humidity_ratio(q_sh: float) -> float:
    """w_d = q_d / (1 - q_d), in kg/kg dry air."""
    if not 0.0 <= q_sh < 1.0:
        raise ValueError("q_sh must satisfy 0 <= q_sh < 1.")
    return float(q_sh / (1.0 - q_sh))


def t_bal(
    t_sp: float,
    alpha_sol: float,
    i_sol: float,
    g_int: float,
    h: float,
    *,
    q_lw: float = 0.0,
) -> float:
    """T_d^bal = T_sp - (α_sol I_d + g_int* - q_lw) / H, in °C."""
    if not h > 0.0:
        raise ValueError("h must be positive.")
    if not q_lw >= 0.0:
        raise ValueError("q_lw must be nonnegative.")
    return float(t_sp - (alpha_sol * i_sol + g_int - q_lw) / h)


def dt_lat(lam: float, w: float, w_in: float, g_lat: float, h: float) -> float:
    """ΔT_d^lat = [Λ (w_d - w_in) + g_lat]^+ / H, in K (manuscript Eq. 2).

    Λ in W/m2 floor per kg/kg (latent coefficient), w_d and w_in in
    kg/kg dry air, g_lat in W/m2 floor, H in W/(m2·K).
    """
    if not h > 0.0:
        raise ValueError("h must be positive.")
    if not lam >= 0.0:
        raise ValueError("lam must be nonnegative.")
    if w_in < 0.0:
        raise ValueError("w_in must be nonnegative.")
    if not g_lat >= 0.0:
        raise ValueError("g_lat must be nonnegative.")
    return float(max(lam * (w - w_in) + g_lat, 0.0) / h)


def t_eff(t_out: float, dt: float) -> float:
    """T_d + ΔT_d^lat, the latent-adjusted outdoor temperature, in °C."""
    return float(t_out + dt)


def vdd_day_dry(t_out: float, t_bal: float) -> float:
    """vdd_d^dry = max(T_d - T_m^bal, 0), in K·day."""
    return float(max(t_out - t_bal, 0.0))


def vdd_day_hum(t_eff: float, t_bal: float) -> float:
    """vdd_d^hum = max(T_d + ΔT_d^lat - T_m^bal, 0), in K·day."""
    return float(max(t_eff - t_bal, 0.0))


def saturation_vapor_pressure(t: float) -> float:
    """e_s(T) = 610.94 exp(17.625 T / (T + 243.04)), in Pa; T in °C."""
    if not -40.0 <= t <= 50.0:
        raise ValueError("t must satisfy -40 <= t <= 50 degrees Celsius.")
    return float(610.94 * exp(17.625 * t / (t + 243.04)))


def vapor_pressure(t: float, rh: float) -> float:
    """e = (RH / 100) e_s(T), in Pa; T in °C and RH in %."""
    if not 0.0 <= rh <= 100.0:
        raise ValueError("rh must satisfy 0 <= rh <= 100 percent.")
    return float((rh / 100.0) * saturation_vapor_pressure(t))


def humidity_ratio_from_rh(t: float, rh: float, p: float = 101325.0) -> float:
    """w = ε e / (P - e), ε = 0.62198, in kg/kg dry air; e and P in Pa."""
    if not p > 0.0:
        raise ValueError("p must be positive.")
    e = vapor_pressure(t, rh)
    if not e < p:
        raise ValueError("vapor pressure e must be less than p.")
    return float(0.62198 * e / (p - e))


def occupant_split(t_sp: float, occupant_cfg: dict) -> tuple[float, float]:
    """Return sensible/latent W per person, interpolating and clamping t_sp."""
    from math import isfinite

    total = float(occupant_cfg["total_w"])
    table = sorted((float(t), float(q))
                   for t, q in occupant_cfg["latent_w_by_tsp"].items())
    if (not isfinite(t_sp) or not isfinite(total) or total < 0 or not table
            or any(not isfinite(t) or not isfinite(q) or not 0 <= q <= total
                   for t, q in table)
            or any(a[0] == b[0] for a, b in zip(table, table[1:]))):
        raise ValueError("Invalid occupant heat table or set-point.")
    latent = table[0][1]
    for (lo, q_lo), (hi, q_hi) in zip(table, table[1:]):
        if t_sp <= lo:
            break
        latent = q_lo + (q_hi - q_lo) * min((t_sp - lo) / (hi - lo), 1.0)
        if t_sp <= hi:
            break
    return total - latent, latent


def occupant_heat(cooling: dict) -> tuple[float, float]:
    """Resolve occupant heat, retaining sensible-only legacy configs."""
    if "occupant" in cooling:
        return occupant_split(float(cooling["t_sp"]), cooling["occupant"])
    return float(cooling["q_person_sens"]), 0.0


def indoor_humidity(cooling: dict) -> float:
    """Use fixed humidity ratio when configured; otherwise resolve legacy RH."""
    if "w_in" in cooling:
        return float(cooling["w_in"])
    return humidity_ratio_from_rh(float(cooling["t_sp"]), float(cooling["rh_in"]))


def g_lat(latent_w: float, f_pc: float) -> float:
    """Occupant latent gain per floor area, in W/m2 floor."""
    if not f_pc > 0.0:
        raise ValueError("f_pc must be positive.")
    if not latent_w >= 0.0:
        raise ValueError("latent_w must be nonnegative.")
    return float(latent_w / f_pc)


def g_occ(q_person_sens: float, f_pc: float) -> float:
    """g_occ = q_person_sens / F, in W/m² floor.

    q_person_sens is sensible heat in W/person from occupant_split.
    f_pc is residential floor area per capita in m²/person.
    """
    if not f_pc > 0.0:
        raise ValueError("f_pc must be positive.")
    if not q_person_sens >= 0.0:
        raise ValueError("q_person_sens must be nonnegative.")
    return float(q_person_sens / f_pc)


def g_int(g_occ: float, g_light: float, g_app: float) -> float:
    """g_int* = g_occ + g_light + g_app, in W/m² floor."""
    if not g_occ >= 0.0:
        raise ValueError("g_occ must be nonnegative.")
    if not g_light >= 0.0:
        raise ValueError("g_light must be nonnegative.")
    if not g_app >= 0.0:
        raise ValueError("g_app must be nonnegative.")
    return float(g_occ + g_light + g_app)
