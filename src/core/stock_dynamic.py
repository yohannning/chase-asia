"""Scalar building stock-dynamics equations (floor area, survival/demolition, renovation).

Notation: ``alpha_max`` is the diversion share kappa of the manuscript, the
maximum share of gross demolition diverted to renovation.
"""

from __future__ import annotations

from math import erfc, sqrt


_STUB = (
    "Floor-area projections are supplied precomputed in "
    "data/processed/floor_area_pop.csv; see Supplementary Note S2."
)


def urban_density(pop: float, urb_rate: float, urban_land_km2: float) -> float:
    """rho_urb = pop * urb_rate / (100 * urban_land_km2).

    Units: persons per hectare, with the urbanization rate as a fraction
    (1 km2 = 100 ha).
    """
    raise NotImplementedError(_STUB)


def floor_per_capita(density: float, gdp_pc: float, gamma: float) -> float:
    """Residential floor area per capita (m2/person), Gueneralp-type regression.

    F = a + b * ln(rho_urb) + c * G + gamma_r, where rho_urb is urban
    population density, G is GDP per capita (constant 2015 USD) and gamma_r
    is the country calibration term. Coefficients are given in
    Supplementary Note S2.
    """
    raise NotImplementedError(_STUB)


def floor_area_total(pop: float, f_pc: float) -> float:
    """F_tot = pop * f_pc, in m2."""
    if not pop > 0.0:
        raise ValueError("pop must be positive.")
    if not f_pc > 0.0:
        raise ValueError("f_pc must be positive.")
    return float(pop * f_pc)


def survival(age: float, lifetime: float, n_sd: float = 3.0) -> float:
    """S = 0.5 * erfc((age - lifetime) / (sigma * sqrt(2))), dimensionless; ages in yr."""
    if not lifetime > 0.0:
        raise ValueError("lifetime must be positive.")
    if not n_sd > 0.0:
        raise ValueError("n_sd must be positive.")
    sigma = lifetime / n_sd
    return float(0.5 * erfc((age - lifetime) / (sigma * sqrt(2.0))))


def demolition_rate(
    age_prev: float,
    age: float,
    lifetime: float,
    n_sd: float = 3.0,
) -> float:
    """d = clip(1 - S(age) / max(1e-12, S(age_prev)), 1e-6, 0.99), dimensionless; ages in yr."""
    if not age_prev < age:
        raise ValueError("age_prev must be less than age.")
    if age <= 0.0:
        return 1e-6
    rate = 1.0 - survival(age, lifetime, n_sd) / max(
        1e-12, survival(age_prev, lifetime, n_sd)
    )
    return float(min(0.99, max(1e-6, rate)))



def rr_period(rr_annual: float, n_years: float) -> float:
    """rr_p = 1 - (1 - rr_annual)**n_years, dimensionless; rr_annual in 1/yr, n_years in yr."""
    if not 0.0 <= rr_annual <= 1.0:
        raise ValueError("rr_annual must satisfy 0 <= rr_annual <= 1.")
    if not n_years > 0.0:
        raise ValueError("n_years must be positive.")
    return float(1.0 - (1.0 - rr_annual) ** n_years)


def renovation_target_baseline(
    alpha_max: float,
    gross_demolition: float,
) -> float:
    """R_target = alpha_max * gross_demolition (alpha_max = kappa), in m2."""
    if not 0.0 <= alpha_max <= 1.0:
        raise ValueError("alpha_max must satisfy 0 <= alpha_max <= 1.")
    if not gross_demolition >= 0.0:
        raise ValueError("gross_demolition must be nonnegative.")
    return float(alpha_max * gross_demolition)


def renovation_target_policy(rr_p: float, prev_stock: float) -> float:
    """R_target = min(prev_stock, rr_p * prev_stock), in m2."""
    if not 0.0 <= rr_p <= 1.0:
        raise ValueError("rr_p must satisfy 0 <= rr_p <= 1.")
    if not prev_stock >= 0.0:
        raise ValueError("prev_stock must be nonnegative.")
    return float(min(prev_stock, rr_p * prev_stock))


def avoided_demolition(
    renovation_target: float,
    alpha_max: float,
    gross_demolition: float,
) -> float:
    """R_avoid = min(renovation_target, alpha_max * gross_demolition) (alpha_max = kappa), in m2."""
    if not renovation_target >= 0.0:
        raise ValueError("renovation_target must be nonnegative.")
    if not 0.0 <= alpha_max <= 1.0:
        raise ValueError("alpha_max must satisfy 0 <= alpha_max <= 1.")
    if not gross_demolition >= 0.0:
        raise ValueError("gross_demolition must be nonnegative.")
    return float(min(renovation_target, alpha_max * gross_demolition))


def extra_renovation(
    renovation_target: float,
    avoided: float,
    surviving_stock: float,
) -> float:
    """R_extra = min(surviving_stock, max(0, renovation_target - avoided)), in m2."""
    if not renovation_target >= 0.0:
        raise ValueError("renovation_target must be nonnegative.")
    if not avoided >= 0.0:
        raise ValueError("avoided must be nonnegative.")
    if not surviving_stock >= 0.0:
        raise ValueError("surviving_stock must be nonnegative.")
    return float(min(surviving_stock, max(0.0, renovation_target - avoided)))
