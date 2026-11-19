"""Recursive stock simulation over structural and thermal vintage sets."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math

import pandas as pd

from src.core.stock_dynamic import (
    avoided_demolition,
    extra_renovation,
    renovation_target_baseline,
    renovation_target_policy,
    rr_period,
)
from src.core.stock_dynamic import demolition_rate


VINTAGES_2020 = [
    "before1970", "1970s", "1980s", "1990s", "2000s", "2010s",
]

Cell = tuple[str, ...]  # (v, rv), or (v, rv, ht) when the axis is enabled.
Stock = dict[Cell, float]


def country_lifetime(
    iso3: str,
    default: float = 30.0,
    overrides: dict[str, float] | None = None,
) -> float:
    """Return the constant country lifetime; explicit overrides replace defaults."""
    if overrides is None:
        overrides = {"JPN": 35.0, "TWN": 35.0}
    return float(overrides.get(iso3, default))


def decade_vintage(year: int) -> str:
    """Return the structural decade containing year."""
    return f"{year // 10 * 10}s"


def vintage_year(
    v: str,
    representative: Mapping[str, float] | None = None,
) -> float:
    """Use configured years, otherwise 1965 or a decade's midpoint."""
    if representative is not None and v in representative:
        return float(representative[v])
    if v == "before1970":
        return 1965.0
    if len(v) == 5 and v[:4].isdigit() and v.endswith("0s"):
        return float(int(v[:4]) + 5)
    raise ValueError(f"Invalid structural vintage: {v!r}.")


def rv_year(rv: str) -> int | None:
    """Return the thermal vintage year, or None for original stock."""
    if rv == "original":
        return None
    if len(rv) == 5 and rv.startswith("r") and rv[1:].isdigit():
        return int(rv[1:])
    raise ValueError(f"Invalid renovation vintage: {rv!r}.")


def effective_age(
    year: int,
    v: str,
    rv: str,
    representative: Mapping[str, float] | None = None,
) -> float:
    """Return age since original construction or the thermal vintage."""
    renovated_year = rv_year(rv)
    start = vintage_year(v, representative) if renovated_year is None else renovated_year
    return float(year - start)


def _eligible(year: int, rv: str, renovation_cycle: int) -> bool:
    """Original stock is always eligible; other stock must reach the cycle."""
    start = rv_year(rv)
    return start is None or year - start >= renovation_cycle


def _allocate(
    budget: float,
    weights: Stock,
    vintages: list[str],
) -> Stock:
    """Allocate by vintage priority, prorating within each vintage."""
    allocation = dict.fromkeys(weights, 0.0)
    remaining = budget
    for v in vintages:
        cells = [cell for cell in weights if cell[0] == v]
        capacity = sum(weights[cell] for cell in cells)
        if capacity <= 0.0:
            continue
        amount = min(capacity, max(0.0, remaining))
        for cell in cells:
            allocation[cell] = amount * weights[cell] / capacity
        remaining = max(0.0, remaining - amount)
        if remaining == 0.0:
            break
    return allocation


def _stock_row(
    year: int,
    target: float,
    state: Stock,
    new_stock: Stock,
    demolition: float = 0.0,
    construction: float = 0.0,
    avoided: float = 0.0,
    extra: float = 0.0,
) -> dict:
    """Report exclusive stock categories and actual period flows."""
    original = sum(area for cell, area in state.items() if cell[1] == "original")
    thermal = sum(area for cell, area in state.items() if cell[1] != "original")
    new = sum(new_stock.values())
    return {
        "year": year,
        "target_stock_m2": float(target),
        "realized_stock_m2": sum(state.values()),
        "demolition_m2": demolition,
        "new_construction_m2": construction,
        "renovation_activity_m2": avoided + extra,
        "demolition_avoided_m2": avoided,
        "extra_renovation_m2": extra,
        "original_m2": original,
        "new_m2": new,
        "renovated_m2": thermal - new,
    }


def simulate_stock(
    initial_f: dict[str, float],
    targets: dict[int, float],
    lifetime: float,
    rr_annual: float,
    alpha_max: float,
    baseline: bool,
    representative: Mapping[str, float] | None = None,
    renovation_cycle: int = 25,
    step: int = 5,
    n_sd: float = 3.0,
    type_shares: Mapping[str, float] | None = None,
    new_build_shares: Mapping[str, float] | None = None,
    scenario_engine=None,
) -> tuple[list[dict], Stock]:
    """Simulate F[(v, rv)] over sorted targets without modifying inputs.

    With type_shares, keys are (v, rv, ht); renovation preserves ht.
    New construction uses new_build_shares, defaulting to type_shares.
    Both mappings contain single/multi fractions summing to one.
    None retains the original two-tuple path and arithmetic.
    An engine requires type_shares and adds a registry pid as the fourth key.

    Each transition uses [year - step, year], including sparse targets.
    The initial year reports supplied stock without adjusting its level.

    Baseline reserves its entire target for demolition-linked renovation.
    Allocation is capped by eligible demolition; any unallocated baseline
    budget is neither reported as rescue nor converted to extra renovation.

    new_stock tracks surviving construction that has not subsequently been
    renovated. Within a mixed cell, losses and renovation withdrawals are
    proportional to each reporting category's share. Renovation inflows
    are classified as renovated, including renovation of new-build stock.
    """
    if scenario_engine is not None and type_shares is None:
        raise ValueError("scenario_engine requires the housing-type axis.")
    if not targets:
        raise ValueError("targets must not be empty.")
    if not lifetime > 0.0:
        raise ValueError("lifetime must be positive.")
    if not step > 0:
        raise ValueError("step must be positive.")
    if any(not area >= 0.0 for area in initial_f.values()):
        raise ValueError("initial areas must be nonnegative.")
    if not renovation_cycle >= 0:
        raise ValueError("renovation_cycle must be nonnegative.")
    if not n_sd > 0.0:
        raise ValueError("n_sd must be positive.")

    for shares in (type_shares, new_build_shares):
        if shares is not None and (
            set(shares) != {"single", "multi"}
            or any(not math.isfinite(x) or x < 0 for x in shares.values())
            or not math.isclose(sum(shares.values()), 1.0, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError("Housing shares require single/multi fractions summing to 1.")
    if type_shares is None and new_build_shares is not None:
        raise ValueError("new_build_shares requires type_shares.")
    if new_build_shares is None:
        new_build_shares = type_shares

    period_rate = rr_period(rr_annual, step)
    renovation_target_baseline(alpha_max, 0.0)  # Validate even with no transitions.
    state: Stock = {
        (v, "original"): float(area) for v, area in initial_f.items()
    }
    if type_shares is not None:
        state = {(v, "original", ht): float(area) * share
                 for v, area in initial_f.items()
                 for ht, share in type_shares.items() if share > 0}
    if scenario_engine is not None:
        state = {(*cell, scenario_engine.original[cell[0]]): area
                 for cell, area in state.items()}
    for v in initial_f:
        vintage_year(v, representative)
    new_stock: Stock = {}
    years = sorted(targets)
    rows = [_stock_row(years[0], targets[years[0]], state, new_stock)]

    for year in years[1:]:
        # Only TC/TCU override the caller's scalar parameters. Other scenarios
        # retain their original rate, recovery fraction and arithmetic.
        transition_rate, transition_alpha, transition_baseline = period_rate, alpha_max, baseline
        tc_active = False
        # Policy-delay engines (scenario.DelayedScenarioEngine) also switch rates by year.
        if scenario_engine is not None and (scenario_engine.scenario == "TC"
                                            or getattr(scenario_engine, "delay", 0)):
            rr, transition_alpha, transition_baseline = scenario_engine.renovation_parameters(year)
            transition_rate = rr_period(rr, step)
            renovation_target_baseline(transition_alpha, 0.0)
            tc_active = scenario_engine.transition_scenario(year) == "TC"
        virtual = {
            cell: area * demolition_rate(
                effective_age(year - step, *cell[:2], representative),
                effective_age(year, *cell[:2], representative),
                lifetime,
                n_sd,
            )
            for cell, area in state.items()
        }
        eligible = {
            cell: area for cell, area in state.items()
            if _eligible(year, cell[1], renovation_cycle)
        }
        eligible_demolition = {cell: virtual[cell] for cell in eligible}
        survivors = {
            cell: max(0.0, area - virtual[cell])
            for cell, area in eligible.items()
        }
        if transition_baseline:
            target = renovation_target_baseline(transition_alpha, sum(virtual.values()))
            avoided_total = target
        else:
            target = min(
                sum(eligible.values()),
                renovation_target_policy(
                    transition_rate, sum(eligible.values()) if tc_active else sum(state.values()),
                ),
            )
            avoided_total = avoided_demolition(
                target, transition_alpha, sum(eligible_demolition.values()),
            )

        oldest_first = sorted(
            {cell[0] for cell in eligible},
            key=lambda v: (vintage_year(v, representative), v),
        )
        rescued = _allocate(
            avoided_total, eligible_demolition, list(reversed(oldest_first)),
        )
        extra_total = extra_renovation(
            target, avoided_total, sum(survivors.values()),
        )
        extra = _allocate(extra_total, survivors, oldest_first)

        next_state: Stock = {}
        next_new: Stock = {}
        actual_demolition = 0.0
        new_rv = f"r{year}"
        for cell, area in state.items():
            rescue = rescued.get(cell, 0.0)
            added = extra.get(cell, 0.0)
            flow = rescue + added
            demolition = max(0.0, virtual[cell] - rescue)
            actual_demolition += demolition
            retained = max(0.0, area - virtual[cell] - added)
            next_state[cell] = next_state.get(cell, 0.0) + retained
            if area > 0.0 and cell in new_stock:
                next_new[cell] = new_stock[cell] * retained / area
            if flow > 0.0:
                destination = (cell[0], new_rv) + cell[2:]
                if scenario_engine is not None:
                    destination = (cell[0], new_rv, cell[2],
                                   scenario_engine.retrofit(cell[3], year, cell[2]))
                next_state[destination] = next_state.get(destination, 0.0) + flow

        construction = max(0.0, targets[year] - sum(next_state.values()))
        destination = (decade_vintage(year), new_rv)
        if construction > 0.0:
            additions = {destination: construction} if type_shares is None else {
                (*destination, ht): construction * share
                for ht, share in new_build_shares.items() if share > 0
            }
            if scenario_engine is not None:
                split = {}
                for cell, area in additions.items():
                    for share, pid in scenario_engine.new_build(year, cell[2]):
                        key = (*cell, pid)
                        split[key] = split.get(key, 0.0) + area * share
                additions = split
            for cell, area in additions.items():
                next_state[cell] = next_state.get(cell, 0.0) + area
                next_new[cell] = next_new.get(cell, 0.0) + area

        state = {
            cell: area for cell, area in next_state.items() if area >= 1e-6
        }
        if scenario_engine is not None:
            # Performance splitting must not discard small positive cohorts.
            state = {cell: area for cell, area in next_state.items() if area > 0.0}
        new_stock = {
            cell: min(area, state[cell])
            for cell, area in next_new.items()
            if cell in state and area > 0.0
        }
        rows.append(_stock_row(
            year, targets[year], state, new_stock,
            demolition=actual_demolition,
            construction=construction,
            avoided=sum(rescued.values()),
            extra=sum(extra.values()),
        ))

    return rows, state


def floor_area_targets(
    drivers: pd.DataFrame,
    urban_land: pd.DataFrame | None = None,
    gamma: float | None = None,
    years: Iterable[int] = (),
) -> dict[int, float]:
    """Return target residential floor area (m2) by requested year.

    Floor area is precomputed (data/processed/floor_area_pop.csv); the
    estimation equations are given in Supplementary Note S2. ``drivers``
    must be filtered to one (iso3, ssp) and carry ``year`` and ``floor_m2``.
    ``urban_land`` and ``gamma`` are kept for signature compatibility and
    ignored (None allowed). Requested years are returned in sorted order
    without interpolation; duplicate or missing years raise ValueError.
    """
    requested = sorted(set(int(year) for year in years))
    if not requested:
        return {}

    selected = drivers.loc[
        drivers["year"].isin(requested), ["year", "floor_m2"],
    ]
    duplicate_years = sorted(
        selected.loc[selected["year"].duplicated(), "year"].unique().tolist()
    )
    if duplicate_years:
        raise ValueError(f"Duplicate years in drivers: {duplicate_years}.")

    merged = pd.DataFrame({"year": requested}).merge(
        selected, on="year", how="left", validate="one_to_one",
    )
    missing = merged.loc[merged["floor_m2"].isna(), "year"].tolist()
    if missing:
        raise ValueError(f"Missing floor-area inputs for years: {missing}.")
    return {
        int(row.year): float(row.floor_m2) for row in merged.itertuples(index=False)
    }
