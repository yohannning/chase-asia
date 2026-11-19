"""Pure scalar scenario trajectories; no country or file lookups."""

from __future__ import annotations


def lambda_t(year: float, horizon: float = 2035.0, end: float = 2050.0) -> float:
    """Clamped linear progress from horizon to end."""
    if end <= horizon:
        raise ValueError("end must exceed horizon.")
    return min(1.0, max(0.0, (year - horizon) / (end - horizon)))


def s2_level_weight(year: float, policy_year: float | None,
                    horizon: float = 2035.0) -> tuple[float, float, float]:
    """Return C/P/A property weights, holding C for absent policy."""
    if policy_year is not None and year < policy_year:
        return 1.0, 0.0, 0.0
    weight = lambda_t(year, horizon)
    return ((1.0 - weight, 0.0, weight) if policy_year is None
            else (0.0, 1.0 - weight, weight))


def share_A(year: float) -> float:
    return lambda_t(year, 2030.0, 2040.0)


def share_F(year: float) -> float:
    return 0.0 if year < 2040 else 0.5 + 0.5 * lambda_t(year, 2040.0)


def coverage_t(year: float, start_value: float, end_value: float | None = None,
               start_year: float = 2026.0, end_year: float = 2037.0) -> float:
    """Constant coverage or a bounded linear ramp between supplied values."""
    if not 0.0 <= start_value <= 1.0 or (
        end_value is not None and not 0.0 <= end_value <= 1.0
    ):
        raise ValueError("Coverage values must be between zero and one.")
    if end_value is None:
        return float(start_value)
    return start_value + lambda_t(year, start_year, end_year) * (end_value - start_value)
