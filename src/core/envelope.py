"""Scalar envelope coefficients from docs/envelope.md section 4."""

from __future__ import annotations


def h_tr(
    u_wall: float,
    u_win: float,
    u_roof: float,
    u_floor: float,
    r_wall: float,
    r_win: float,
    r_roof_floor: float,
) -> float:
    """Component conduction coefficient, in W/K per m2 floor."""
    if not all(u >= 0.0 for u in (u_wall, u_win, u_roof, u_floor)):
        raise ValueError("All U-values must be nonnegative.")
    if not all(r >= 0.0 for r in (r_wall, r_win, r_roof_floor)):
        raise ValueError("All component ratios must be nonnegative.")
    if not r_wall + r_win > 0.0:
        raise ValueError("r_wall + r_win must be positive.")
    return float(
        u_wall * r_wall
        + u_win * r_win
        + (u_roof + u_floor) * r_roof_floor
    )


def ach_inf(n50: float, n_div: float) -> float:
    """ACH_inf = n50 / n_div, in 1/h."""
    if not n50 >= 0.0:
        raise ValueError("n50 must be nonnegative.")
    if not n_div > 0.0:
        raise ValueError("n_div must be positive.")
    return float(n50 / n_div)


def h_inf(rho: float, cp: float, ach: float, h_ceil: float) -> float:
    """H_inf = rho cp ach h_ceil / 3600, in W/K per m2 floor."""
    if not rho > 0.0:
        raise ValueError("rho must be positive.")
    if not cp > 0.0:
        raise ValueError("cp must be positive.")
    if not ach >= 0.0:
        raise ValueError("ach must be nonnegative.")
    if not h_ceil > 0.0:
        raise ValueError("h_ceil must be positive.")
    return float(rho * cp * ach * h_ceil / 3600.0)


def lam(rho: float, h_fg: float, ach: float, h_ceil: float) -> float:
    """Lambda = rho h_fg ach h_ceil / 3600, in W/(kg/kg) per m2 floor."""
    if not rho > 0.0:
        raise ValueError("rho must be positive.")
    if not h_fg > 0.0:
        raise ValueError("h_fg must be positive.")
    if not ach >= 0.0:
        raise ValueError("ach must be nonnegative.")
    if not h_ceil > 0.0:
        raise ValueError("h_ceil must be positive.")
    return float(rho * h_fg * ach * h_ceil / 3600.0)


def h_total(htr: float, hinf: float) -> float:
    """H = htr + hinf, in W/K per m2 floor."""
    if not htr >= 0.0:
        raise ValueError("htr must be nonnegative.")
    if not hinf >= 0.0:
        raise ValueError("hinf must be nonnegative.")
    return float(htr + hinf)


def alpha_sol(
    r_win: float,
    shgc: float,
    f_shade: float,
    f_ori: float,
) -> float:
    """alpha_sol = r_win shgc f_shade f_ori, dimensionless [-]."""
    if not r_win >= 0.0:
        raise ValueError("r_win must be nonnegative.")
    for name, value in (
        ("shgc", shgc),
        ("f_shade", f_shade),
        ("f_ori", f_ori),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must satisfy 0 <= {name} <= 1.")
    return float(r_win * shgc * f_shade * f_ori)


def alpha_roof_sol(
    r_rf: float,
    u_roof: float,
    alpha_roof: float,
    r_se: float,
) -> float:
    """Roof solar coefficient = r_rf U_roof alpha_roof R_se, dimensionless."""
    for name, value in (("r_rf", r_rf), ("u_roof", u_roof), ("r_se", r_se)):
        if not value >= 0.0:
            raise ValueError(f"{name} must be nonnegative.")
    if not 0.0 <= alpha_roof <= 1.0:
        raise ValueError("alpha_roof must satisfy 0 <= alpha_roof <= 1.")
    return float(r_rf * u_roof * alpha_roof * r_se)


def q_lw_roof(
    r_rf: float,
    u_roof: float,
    r_se: float,
    eps_dr: float,
) -> float:
    """Roof longwave loss = r_rf U_roof R_se eps_dr, in W/m2 floor."""
    for name, value in (
        ("r_rf", r_rf), ("u_roof", u_roof),
        ("r_se", r_se), ("eps_dr", eps_dr),
    ):
        if not value >= 0.0:
            raise ValueError(f"{name} must be nonnegative.")
    return float(r_rf * u_roof * r_se * eps_dr)
