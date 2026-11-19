"""Residential AC equipment cohorts: stock COP and refrigerant bank together.

Pure scalar functions (no file I/O), following
docs/equipment.md. Each sales cohort tau keeps
the COP, unit capacity and refrigerant mix it was sold with until it retires
on a Weibull survival curve. Stock-average COP is the capacity-weighted
harmonic mean, so electricity = cooling load / COP is conserved; the
refrigerant bank is capacity x charge intensity (Supplementary Note S6).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Optional
import math


REFRIGERANTS = ("R22", "R410A", "R32", "R290")


# --------------------------------------------------------------------------
# Survival
# --------------------------------------------------------------------------

def weibull_scale(mean_lifetime: float, shape: float, delay: float = 0.0) -> float:
    """Weibull scale giving the requested mean lifetime [yr].

    Three-parameter (delayed) Weibull as in CLASP Mepsy / LBNL (Lutz et al.
    2011): mean = delay + scale * Gamma(1 + 1/shape).
    """
    if not mean_lifetime > delay or not shape > 0.0 or delay < 0.0:
        raise ValueError("Weibull mean lifetime must exceed the delay; shape must be positive.")
    return (mean_lifetime - delay) / math.gamma(1.0 + 1.0 / shape)


def survival(age: float, mean_lifetime: float, shape: float, delay: float = 0.0) -> float:
    """Fraction of a cohort still operating at age [yr]; 1 before sale and
    during the delay: S(a) = exp(-((a - delay) / scale) ** shape)."""
    if age <= delay:
        return 1.0
    return math.exp(-(((age - delay) / weibull_scale(mean_lifetime, shape, delay)) ** shape))


def initial_sales(stock_units: float, base_year: int, mean_lifetime: float,
                  shape: float, growth: float, max_age: int = 40,
                  delay: float = 0.0) -> dict[int, float]:
    """Historic sales by year that leave stock_units operating in base_year.

    Sales are assumed to grow geometrically at `growth` per year up to the
    base year (sales_tau proportional to (1+growth)^(tau-base)), which fixes
    the age structure of the initial stock instead of treating the whole
    stock as new in the base year.
    """
    if stock_units < 0.0:
        raise ValueError("stock_units must be nonnegative.")
    if growth <= -1.0:
        raise ValueError("growth must exceed -1.")
    weights = {
        base_year - age: (1.0 + growth) ** (-age) * survival(age, mean_lifetime, shape, delay)
        for age in range(0, max_age + 1)
    }
    total = sum(weights.values())
    scale = stock_units / total if total > 0.0 else 0.0
    return {
        year: scale * (1.0 + growth) ** (year - base_year)
        for year in weights
    }


def cohort_history(installs: Mapping[int, float], base_year: int, stock_units: float,
                   mean_lifetime: float, shape: float, delay: float = 0.0) -> dict[int, float]:
    """Historic sales from observed installation increments.

    installs: units added by vintage (e.g. the first-year stock plus annual
    increases in AC penetration, with no retirement assumed inside the
    window). The vintage profile is kept and scaled so that its survivors
    in base_year equal stock_units, which sets the base-year age structure.
    """
    clean = {int(y): max(0.0, float(v)) for y, v in installs.items() if int(y) <= base_year}
    clean.setdefault(int(base_year), 0.0)
    alive = sum(v * survival(base_year - y, mean_lifetime, shape, delay) for y, v in clean.items())
    if not alive > 0.0:
        raise ValueError("Installation history leaves no surviving stock.")
    scale = float(stock_units) / alive
    return {y: scale * v for y, v in sorted(clean.items())}


# --------------------------------------------------------------------------
# D2 efficiency and D3 refrigerant trajectories for new sales
# --------------------------------------------------------------------------

def _interp(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """Piecewise-linear interpolation; edge values held outside."""
    if x <= xs[0]:
        return float(ys[0])
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if x <= x1:
            return float(y0 + (x - x0) / (x1 - x0) * (y1 - y0))
    return float(ys[-1])


def recovery_path(year: int, path: Mapping[int, float]) -> float:
    """End-of-life recovery rate on a linear path between anchor years."""
    xs = sorted(int(k) for k in path)
    return _interp(year, xs, [float(path[k]) for k in xs])


def _ramp(year: float, start: float, end: float) -> float:
    if end <= start:
        return 1.0 if year >= end else 0.0
    return min(1.0, max(0.0, (year - start) / (end - start)))


def cop_new(year: int, level: str, cop_new_ref: float, ref_year: int,
            params: Mapping[str, float]) -> float:
    """Rated seasonal COP of equipment sold in `year` under D2 level.

    A0 frozen at the reference-year stock average; A1 autonomous improvement;
    A2 and A3 absolute new-sales targets (params["cop_targets"], e.g. Global
    Cooling Pledge 6.0 in 2030 and IEA SEA SDS-based 7.5 in 2040), never
    below A1 and capped at cop_max.
    Before ref_year every level follows the historic back-cast, or, when
    params carry cop_old/cop_old_year, a linear rise from that pre-reform
    anchor (older standards) to cop_new_ref.
    """
    g_hist = float(params["historic_growth"])
    g_ref = float(params["autonomous_growth"])
    stock_ref = float(params["cop_stock_ref"])
    if year <= ref_year:
        # Optional pre-reform anchor: linear rise from cop_old (cop_old_year)
        # to cop_new_ref (ref_year); historic growth before the anchor.
        old, old_year = params.get("cop_old"), params.get("cop_old_year")
        if old is not None and old_year is not None and int(old_year) < ref_year:
            old, old_year = float(old), int(old_year)
            if year >= old_year:
                return old + (year - old_year) / (ref_year - old_year) * (cop_new_ref - old)
            return old * (1.0 + g_hist) ** (year - old_year)
        return cop_new_ref * (1.0 + g_hist) ** (year - ref_year)
    a1 = cop_new_ref * (1.0 + g_ref) ** (year - ref_year)
    if level == "A0":
        return stock_ref
    if level == "A1":
        value = a1
    elif level in ("A2", "A3"):
        # Absolute new-sales targets (e.g. 6.0 in 2030, 7.5 in 2040), linear
        # from the country's reference-year value and held after the last
        # target; a country already above the target keeps its A1 path.
        # policy_delay (years, default 0) shifts the path start and every target
        # year; used for the "AC measures +10 years" variant (analysis/06_delay).
        dly = int(params.get("policy_delay", 0))
        targets = {int(k) + dly: float(v) for k, v in params["cop_targets"].items()}
        xs = [ref_year + dly] + sorted(targets)
        ys = [cop_new_ref] + [targets[k] for k in sorted(targets)]
        value = max(a1, _interp(year, xs, ys))
    else:
        raise ValueError(f"Unknown D2 level {level!r}.")
    return min(value, float(params["cop_max"]))


def refrigerant_mix(year: int, level: str, reference: Callable[[int], Mapping[str, float]],
                    ref_year: int, params: Mapping[str, float]) -> dict[str, float]:
    """New-sales refrigerant shares under D3 level (sum to one).

    R0 freezes the reference-year mix; R1 follows the reference (Kigali)
    trajectory; R2 and R3 move new sales linearly over `low_gwp_ramp_years`
    from `low_gwp_year` to `low_gwp_target_mix` (default 100 % R290).
    """
    if year <= ref_year or level == "R1":
        mix = dict(reference(year))
    elif level == "R0":
        mix = dict(reference(ref_year))
    elif level in ("R2", "R3"):
        base = dict(reference(year))
        start = int(params["low_gwp_year"])
        weight = _ramp(year, start - 1, start - 1 + int(params["low_gwp_ramp_years"]))
        target = {k: float(v) for k, v in params.get("low_gwp_target_mix", {"R290": 1.0}).items()}
        if not math.isclose(sum(target.values()), 1.0, abs_tol=1e-9):
            raise ValueError("low_gwp_target_mix must sum to one.")
        mix = {k: (1.0 - weight) * base.get(k, 0.0) + weight * target.get(k, 0.0)
               for k in REFRIGERANTS}
    else:
        raise ValueError(f"Unknown D3 level {level!r}.")
    total = sum(mix.values())
    if not math.isclose(total, 1.0, abs_tol=1e-9):
        raise ValueError(f"Refrigerant shares for {year} sum to {total}, not 1.")
    return {k: float(mix.get(k, 0.0)) for k in REFRIGERANTS}


def lifecycle_rates(year: int, level: str, base: Mapping[str, float],
                    params: Mapping[str, float]) -> dict[str, float]:
    """Leak and recovery rates for a calendar year; R3 adds lifecycle management."""
    rates = {name: float(base[name]) for name in
             ("initial_leak", "operating_leak", "eol_remaining", "recovery")}
    if level == "R3":
        weight = _ramp(year, int(params["lifecycle_start"]), int(params["lifecycle_full"]))
        for name in ("initial_leak", "operating_leak"):
            rates[name] *= 1.0 - weight * (1.0 - float(params["leak_factor"]))
        rates["recovery"] += weight * (float(params["recovery_target"]) - rates["recovery"])
    return rates


# --------------------------------------------------------------------------
# Cohort simulation
# --------------------------------------------------------------------------

@dataclass
class Cohort:
    year: int
    units: float          # units sold
    cop: float            # rated seasonal COP at sale
    capacity_kw: float    # cooling capacity per unit
    mix: Mapping[str, float]  # refrigerant shares of the cohort
    life: float           # mean lifetime of this vintage [yr]
    keep: dict = field(default_factory=dict)  # share of each refrigerant part not replaced early
    keep_prev: dict = field(default_factory=dict)  # keep at the start of the year (before early replacement)


def simulate(years: Sequence[int], target_units: Mapping[int, float],
             history: Mapping[int, float],
             attributes: Callable[[int], tuple[float, float, Mapping[str, float]]],
             rates: Callable[[int], Mapping[str, float]],
             charge_kg_per_kw: Mapping[str, float], gwp: Mapping[str, float],
             mean_lifetime: float, shape: float, delay: float = 0.0,
             lifetime: Optional[Callable[[int], float]] = None,
             early: Optional[Mapping] = None) -> list[dict]:
    """Stock-driven cohort accounting over consecutive annual years.

    history: units sold by year up to and including years[0] (e.g. from
    initial_sales); their attributes also come from `attributes(tau)`.
    lifetime(tau) gives the mean lifetime of vintage tau (default
    mean_lifetime). Early replacement (early: start_year, cap_share,
    refrigerants, recovery) removes in-service units charged with the listed
    refrigerants, oldest vintage first, up to cap_share of the stock per
    year; their charge is recovered at early["recovery"]. New sales then top
    the stock up to the target (never negative), so replaced units are
    resold. Returns one dict per year with stock, flows, the
    capacity-weighted harmonic-mean COP, the bank by refrigerant [kg] and
    leakage by stage [kg] and in tCO2-eq.
    """
    ordered = list(years)
    if any(b - a != 1 for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Equipment accounting requires consecutive annual years.")
    if not ordered or max(history, default=ordered[0]) != ordered[0]:
        raise ValueError("history must end in the first simulated year.")
    missing = set(REFRIGERANTS) - set(charge_kg_per_kw) | set(REFRIGERANTS) - set(gwp)
    if missing:
        raise ValueError(f"Missing refrigerant parameters: {sorted(missing)}")
    life_of = lifetime or (lambda tau: mean_lifetime)

    def make(tau, units):
        cop, cap, mix = attributes(tau)
        return Cohort(tau, float(units), cop, cap, dict(mix), float(life_of(tau)),
                      dict.fromkeys(REFRIGERANTS, 1.0), dict.fromkeys(REFRIGERANTS, 1.0))

    def surv(c, year):
        return survival(year - c.year, c.life, shape, delay)

    def alive_part(c, k, year):
        return c.units * c.mix[k] * c.keep[k] * surv(c, year)

    cohorts = [make(tau, history[tau]) for tau in sorted(history)]
    rows = []
    for year in ordered:
        early_units = 0.0
        early_charge = dict.fromkeys(REFRIGERANTS, 0.0)
        for c in cohorts:
            c.keep_prev = dict(c.keep)
        if year > ordered[0]:
            surviving = sum(alive_part(c, k, year) for c in cohorts for k in REFRIGERANTS)
            if early and year >= int(early["start_year"]):
                budget = float(early["cap_share"]) * surviving
                for c in sorted(cohorts, key=lambda c: c.year):
                    for k in early["refrigerants"]:
                        if budget <= 0.0:
                            break
                        part = alive_part(c, k, year)
                        if part <= 1e-12:
                            continue
                        x = min(part, budget)
                        c.keep[k] *= 1.0 - x / part
                        budget -= x
                        early_units += x
                        early_charge[k] += x * c.capacity_kw * charge_kg_per_kw[k]
                    if budget <= 0.0:
                        break
                surviving -= early_units
            new_units = max(0.0, float(target_units[year]) - surviving)
            cohorts.append(make(year, new_units))
        r = rates(year)
        stock = capacity = inverse_cop = 0.0
        bank = dict.fromkeys(REFRIGERANTS, 0.0)
        retired_charge = dict.fromkeys(REFRIGERANTS, 0.0)
        new_charge = dict.fromkeys(REFRIGERANTS, 0.0)
        retired_units = new_sales = 0.0
        for c in cohorts:
            s_now = surv(c, year)
            s_prev = survival(year - 1 - c.year, c.life, shape, delay) if c.year < year else s_now
            for k in REFRIGERANTS:
                alive = c.units * c.mix[k] * c.keep[k] * s_now
                # Normal retirements of the year use the pre-replacement stock.
                leaving = c.units * c.mix[k] * c.keep_prev[k] * (s_prev - s_now)
                per_unit = c.capacity_kw * charge_kg_per_kw[k]
                stock += alive
                capacity += alive * c.capacity_kw
                inverse_cop += alive * c.capacity_kw / c.cop
                retired_units += leaving
                bank[k] += alive * per_unit
                retired_charge[k] += leaving * per_unit
                if c.year == year:
                    new_charge[k] += c.units * c.mix[k] * per_unit
            if c.year == year:
                new_sales += c.units
        early_rec = float(early["recovery"]) if early else 0.0
        leak = {}
        for k in REFRIGERANTS:
            leak[k] = {
                "initial": new_charge[k] * r["initial_leak"],
                "operating": bank[k] * r["operating_leak"],
                "eol": retired_charge[k] * r["eol_remaining"] * (1.0 - r["recovery"]),
                "early": early_charge[k] * r["eol_remaining"] * (1.0 - early_rec),
            }
        row = {
            "year": year,
            "target_units": float(target_units.get(year, stock)),
            "stock_units": stock,
            "new_units": new_sales,
            "retired_units": retired_units,
            "early_replaced_units": early_units,
            "capacity_kw": capacity,
            "cop_stock": capacity / inverse_cop if inverse_cop > 0.0 else float("nan"),
            "bank_kg": sum(bank.values()),
            "leak_initial_kg": sum(v["initial"] for v in leak.values()),
            "leak_operating_kg": sum(v["operating"] for v in leak.values()),
            "leak_eol_kg": sum(v["eol"] for v in leak.values()),
            "leak_early_kg": sum(v["early"] for v in leak.values()),
            "recovery_rate": r["recovery"],
            "ghg_ref_tco2e": sum(sum(v.values()) * gwp[k] for k, v in leak.items()) / 1000.0,
        }
        for k in REFRIGERANTS:
            row[f"bank_{k}_kg"] = bank[k]
            row[f"leak_{k}_kg"] = sum(leak[k].values())
        rows.append(row)
    return rows
