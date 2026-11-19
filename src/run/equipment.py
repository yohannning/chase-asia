"""Country-year AC equipment cohorts: stock COP and refrigerant emissions.

Usage (repository root):
    python -m src.run.equipment --ssps SSP2 --countries THA,JPN \
        --levels A0,A1,A2,A3 --out output/equipment/equipment.csv

A levels bundle AC efficiency and refrigerant measures (config scenarios):
new-sales COP, new-sales refrigerant mix, lifetime of 2030+ vintages,
end-of-life recovery path and early replacement of high-GWP units.

Target units = population x AC penetration, where penetration is read as AC
units per capita (it already includes multiple units per household, so it may
exceed 1). Penetration comes from --ac-penetration-csv (columns iso3, ssp,
year, ac_penetration; precomputed wet-bulb AC ownership projection,
GCM-ensemble mean 2010-2100, Supplementary Note S5). An optional
--design-load-csv scales unit capacity by envelope scenario; without it
every scenario label shares index 1.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.core import equipment as eq  # noqa: E402

SSP_ALIASES = {"ssp126": "SSP1", "ssp245": "SSP2", "ssp370": "SSP3", "ssp585": "SSP5"}
DEFAULTS = {
    "config": "config/equipment.yaml",
    "technology_csv": "data/raw/equipment/refrigerant_technology.csv",
    "shares_csv": "data/raw/equipment/refrigerant_shares.csv",
    "country_csv": "data/raw/equipment/country_equipment.csv",
    "drivers_csv": "data/processed/floor_area_pop.csv",
    "drivers_supplement_csv": None,  # accepted for compatibility; unused
    "ac_penetration_csv": "data/raw/equipment/ac_penetration.csv",
    # Historical penetration (2010-2020) that sets the base-year age structure.
    "history_penetration_csv": "data/raw/equipment/ac_penetration.csv",
    # Historical residential floor area (2010-2020) for the spin-up target
    # (columns iso3, year, floor_m2; precomputed with the Supplementary Note S2 regression).
    "history_floor_csv": "data/raw/equipment/history_floor_2010_2020.csv",
}


def _ssp(value: str) -> str:
    return SSP_ALIASES.get(str(value).lower(), str(value).upper())


def load_config(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def region_of(iso3: str, config: Mapping) -> str:
    for region, members in config["regions"].items():
        if iso3 in members:
            return region
    raise KeyError(f"{iso3} has no refrigerant region in config/equipment.yaml.")


def reference_shares(path: Path) -> dict[str, pd.DataFrame]:
    """Annual reference new-sales shares by region, linearly interpolated."""
    table = pd.read_csv(path)
    out = {}
    for region, frame in table.groupby("region"):
        frame = frame.set_index("year")[list(eq.REFRIGERANTS)].astype(float).sort_index()
        totals = frame.sum(axis=1)
        if not np.allclose(totals, 1.0, atol=1e-9):
            raise ValueError(f"{region} reference shares do not sum to one.")
        years = range(int(frame.index.min()), int(frame.index.max()) + 1)
        out[region] = frame.reindex(years).interpolate(method="index")
    return out


def country_cop(path: Path, iso3: str, config: Mapping) -> dict:
    """New-sales seasonal COP anchors (ISO 16358 CSPF basis); regional fallback.

    Returns cop_new_2022 and, when given, the pre-reform anchor cop_old at
    cop_old_year; new-sales COP rises linearly between the two anchors.
    """
    table = pd.read_csv(path).set_index("iso3")
    try:
        region = "DEFAULT_" + region_of(iso3, config)
    except KeyError:
        region = "DEFAULT"
    for key in (iso3, region, "DEFAULT"):
        if key in table.index:
            row = table.loc[key]
            out = {"cop_new_2022": float(row["cop_new_2022"])}
            if "cop_old" in row.index and pd.notna(row.get("cop_old")):
                out["cop_old"] = float(row["cop_old"])
                out["cop_old_year"] = int(row["cop_old_year"])
            return out
    raise KeyError(f"No cop_new_2022 for {iso3}.")


def annual_series(points: Mapping[int, float], years: Sequence[int]) -> dict[int, float]:
    """Interpolate between supplied years; hold the edge values outside."""
    known = sorted((int(k), float(v)) for k, v in points.items() if np.isfinite(v))
    if not known:
        raise ValueError("No finite values to interpolate.")
    xs, ys = zip(*known)
    return {int(y): float(np.interp(y, xs, ys)) for y in years}


def penetration(path: Path, iso3: str, ssp: str, years: Sequence[int]) -> dict[int, float]:
    table = pd.read_csv(path)
    table["ssp"] = table["ssp"].map(_ssp)
    table = table[table.iso3.eq(iso3) & table.ssp.eq(ssp)]
    if table.empty:
        raise KeyError(f"No AC penetration for {iso3}/{ssp} in {path}.")
    points = table.groupby("year").ac_penetration.first().to_dict()
    values = annual_series(points, years)
    if any(not v >= 0.0 for v in values.values()):
        raise ValueError(f"Negative AC units per capita for {iso3}/{ssp}.")
    return values


def history_penetration(path: Path, iso3: str, ssp: str, start: int, base: int,
                        step: int) -> dict[int, float]:
    """Historical AC penetration on a `step`-year grid, interpolated annually.

    v3 penetration has 2019 = 2020, so a 2-year grid 2010, 2012, ..., 2020 is
    read and interpolated in between. Only ratios to the base year are used.
    """
    table = pd.read_csv(path)
    table["ssp"] = table["ssp"].map(_ssp)
    table = table[table.iso3.eq(iso3) & table.ssp.eq(ssp)]
    grid = list(range(start, base + 1, step))
    if grid[-1] != base:
        grid.append(base)
    points = table.groupby("year").ac_penetration.first()
    if table.empty or any(y not in points.index for y in grid):
        raise KeyError(f"No historical AC penetration for {iso3}/{ssp} on {grid}.")
    values = annual_series(points.loc[grid].to_dict(), range(start, base + 1))
    if not values[base] > 0.0:
        raise ValueError(f"Zero base-year penetration for {iso3}/{ssp}.")
    return values


def history_floor(path: Path, iso3: str, start: int, base: int) -> Optional[dict[int, float]]:
    """Annual residential floor area start..base, or None when not available."""
    if not Path(path).exists():
        return None
    table = pd.read_csv(path)
    table = table[table.iso3.eq(iso3)].dropna(subset=["floor_m2"])
    if table.empty or not {start, base} <= set(table.year.astype(int)):
        return None
    values = annual_series(table.set_index("year").floor_m2.to_dict(), range(start, base + 1))
    return values if all(v > 0.0 for v in values.values()) else None


def design_index(path: Optional[Path], iso3: str, ssp: str, scenario: str,
                 years: Sequence[int]) -> dict[int, float]:
    if path is None:
        return dict.fromkeys(years, 1.0)
    table = pd.read_csv(path)
    table["ssp"] = table["ssp"].map(_ssp)
    table = table[table.iso3.eq(iso3) & table.ssp.eq(ssp) & table.scenario.eq(scenario)]
    if table.empty:
        raise KeyError(f"No design-load index for {iso3}/{ssp}/{scenario}.")
    values = annual_series(table.set_index("year").design_load_index.to_dict(), years)
    if any(not v > 0.0 for v in values.values()):
        raise ValueError("design_load_index must be positive.")
    return values


def run_country(iso3: str, ssp: str, level: str, scenario: str, *, config: Mapping,
                technology: pd.DataFrame, shares: Mapping[str, pd.DataFrame],
                cop_new_2022: float, population: Mapping[int, float], pen: Mapping[int, float],
                cop_anchor: Optional[Mapping[str, float]] = None,
                history_pen: Optional[Mapping[int, float]] = None,
                history_floor_m2: Optional[Mapping[int, float]] = None,
                index: Mapping[int, float]) -> pd.DataFrame:
    base, ref, end = int(config["base_year"]), int(config["reference_year"]), int(config["end_year"])
    life = config["lifetime"]
    mean, shape = float(life["mean_years"]), float(life["weibull_shape"])
    delay = float(life.get("weibull_delay_years", 0.0))
    growth = float(life["historic_sales_growth"].get("overrides", {}).get(
        iso3, life["historic_sales_growth"]["default"]))
    target = {y: population[y] * pen[y] for y in range(base, end + 1)}
    start = base
    if history_pen:
        # Spin-up: run the same stock model from the first historical year.
        # Target units follow c x F(t) x pi(t) x 0.175 / 3.5 with c held at its
        # calibrated value, i.e. N(t) = N(base) F(t) pi(t) / (F(base) pi(base)),
        # using annual historical floor area when supplied (otherwise F is held
        # at the base year); sales = stock increase + retirements.
        start = min(history_pen)
        floor = history_floor_m2 or {}
        for y in range(start, base):
            f_ratio = floor[y] / floor[base] if y in floor and base in floor else 1.0
            target[y] = target[base] * f_ratio * history_pen[y] / history_pen[base]
    years = list(range(start, end + 1))
    # Start-year stock spread over earlier vintages by the growth back-cast.
    history = eq.initial_sales(target[start], start, mean, shape, growth,
                               int(life["history_max_age"]), delay)
    # Country-specific new-sales mix when available, else the regional reference.
    region = shares[iso3] if iso3 in shares else shares[region_of(iso3, config)]

    def reference(year):
        year = min(max(year, int(region.index.min())), int(region.index.max()))
        return region.loc[year].to_dict()

    cap_ref = float(config["capacity"]["reference_kw"])
    charge = technology.set_index("refrigerant").charge_kg_per_kw.astype(float).to_dict()
    gwp = technology.set_index("refrigerant").gwp100.astype(float).to_dict()
    ref_cfg, eff_cfg = config["refrigerant"], dict(config["efficiency"])
    cop_anchor = dict(cop_anchor or {})
    life_2020 = float(life.get("life_2020", mean))

    def run(name, cop_stock_ref):
        spec = config["scenarios"][name]
        params = {**eff_cfg, **cop_anchor, "cop_stock_ref": cop_stock_ref}
        life_2030 = float(spec["life_2030"])

        def attributes(tau):
            capacity = cap_ref * index.get(tau, 1.0) if tau >= base else cap_ref
            return (eq.cop_new(tau, spec["cop"], cop_new_2022, ref, params), capacity,
                    eq.refrigerant_mix(tau, spec["refrigerant"], reference, ref, ref_cfg))

        # The scenario lifetime applies from 2030 (+ policy_delay, default 0).
        switch = 2030 + int(eff_cfg.get("policy_delay", 0))

        def lifetime(tau):
            return mean if tau < 2020 else life_2020 if tau < switch else life_2030

        def rates(year):
            r = dict(ref_cfg["base_rates"])
            if spec["recovery"] == "path" and year > ref:
                r["recovery"] = eq.recovery_path(year, ref_cfg["recovery_path"])
            return r

        early = None
        if spec.get("early_replacement"):
            e = ref_cfg["early_replacement"]
            early = {"start_year": e["start_year"], "cap_share": e["cap_share"],
                     "refrigerants": tuple(e["refrigerants"]), "recovery": e["recovery"]}
        return eq.simulate(years, target, history, attributes, rates, charge, gwp,
                           mean, shape, delay, lifetime=lifetime, early=early)

    # A0 refers to the reference-year stock average, which all levels share
    # because they coincide up to the reference year.
    pre = run("A1", cop_new_2022)
    cop_stock_ref = next(r["cop_stock"] for r in pre if r["year"] == ref)
    rows = pre if level == "A1" else run(level, cop_stock_ref)
    frame = pd.DataFrame(rows)
    frame.insert(0, "iso3", iso3)
    frame.insert(1, "ssp", ssp)
    frame.insert(2, "envelope_scenario", scenario)
    frame.insert(3, "level", level)
    frame.insert(4, "d3", config["scenarios"][level]["refrigerant"])
    frame["population"] = [population.get(y, np.nan) for y in frame.year]
    frame["ac_units_per_capita"] = [pen.get(y, np.nan) for y in frame.year]
    frame["spin_up"] = frame.year < base
    frame["cop_stock_ref_2022"] = cop_stock_ref
    return frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ssps", default="SSP1,SSP2,SSP3,SSP5")
    parser.add_argument("--countries", default="")
    parser.add_argument("--levels", "--d2", dest="levels", default="A0,A1,A2,A3",
                        help="Bundled AC equipment + refrigerant levels (config scenarios).")
    parser.add_argument("--scenarios", default="Baseline",
                        help="Envelope scenario labels; capacity differs only with --design-load-csv.")
    parser.add_argument("--design-load-csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output/equipment/equipment.csv"))
    for name, default in DEFAULTS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=Path,
                            default=Path(default) if default else None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    root = REPO

    def path(p: Path) -> Path:
        return p if p.is_absolute() else root / p

    config = load_config(path(args.config))
    technology = pd.read_csv(path(args.technology_csv))
    shares = reference_shares(path(args.shares_csv))
    pen_table = pd.read_csv(path(args.ac_penetration_csv))
    countries = [c for c in args.countries.split(",") if c] or sorted(pen_table.iso3.unique())
    ssps = [_ssp(s) for s in args.ssps.split(",") if s]
    years = list(range(int(config["base_year"]), int(config["end_year"]) + 1))

    from src.data.urban import load_ssp_drivers
    # No iso3 filter here: countries without SSP population are reported as skipped.
    drivers = load_ssp_drivers(path(args.drivers_csv), ssp=ssps)
    frames, skipped = [], {}
    for iso3 in countries:
        cop_info = country_cop(path(args.country_csv), iso3, config)
        cop_ref = cop_info.pop("cop_new_2022")
        for ssp in ssps:
            try:
                d = drivers[drivers.iso3.eq(iso3) & drivers.ssp.eq(ssp)]
                if d.empty:
                    raise KeyError(f"No SSP population for {iso3}/{ssp}.")
                population = annual_series(d.set_index("year")["pop"].to_dict(), years)
                pen = penetration(path(args.ac_penetration_csv), iso3, ssp, years)
                hist_cfg = config["lifetime"].get("history", {})
                history_pen = None
                if hist_cfg.get("source") == "penetration":
                    try:
                        history_pen = history_penetration(
                            path(args.history_penetration_csv), iso3, ssp,
                            int(hist_cfg["start_year"]), int(config["base_year"]),
                            int(hist_cfg["step_years"]))
                    except (KeyError, ValueError) as exc:
                        skipped[f"{iso3}/{ssp}/history"] = f"{exc}; growth back-cast at base year used"
                    floor_hist = history_floor(path(args.history_floor_csv), iso3,
                                               int(hist_cfg["start_year"]), int(config["base_year"]))
                    if history_pen and floor_hist is None:
                        skipped[f"{iso3}/{ssp}/history_floor"] = "no historical floor area; F held at base year"
                else:
                    floor_hist = None
            except (KeyError, ValueError) as exc:
                skipped[f"{iso3}/{ssp}"] = str(exc)
                continue
            for scenario in args.scenarios.split(","):
                index = design_index(args.design_load_csv and path(args.design_load_csv),
                                     iso3, ssp, scenario, years)
                for level in args.levels.split(","):
                    frames.append(run_country(
                        iso3, ssp, level, scenario, config=config, technology=technology,
                        shares=shares, cop_new_2022=cop_ref, cop_anchor=cop_info,
                        population=population, pen=pen, history_pen=history_pen,
                        history_floor_m2=floor_hist,
                        index=index))
    if not frames:
        raise SystemExit(f"Nothing computed. Skipped: {skipped}")
    out = path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    print(f"wrote {out} ({sum(len(f) for f in frames)} rows)")
    if skipped:
        print("SKIPPED", skipped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
