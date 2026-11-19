"""Load scenario tables and assemble scalar performance vectors."""

from dataclasses import dataclass, field
import math
import warnings

import pandas as pd

from src.core.retrofit import Performance


ASEAN5 = {"MYS", "IDN", "THA", "VNM", "PHL"}
ASSIGNMENTS = {
    "KOR": ("other", "cool_temperate"),
    "JPN": ("other", "warm_temperate"),
    "CHN": ("other", "cool_temperate"),
    "IND": ("cooling_dominated", "warm_hot"),
    "SGP": ("cooling_dominated", "warm_hot"),
    "ASEAN5": ("cooling_dominated", "warm_hot"),
}


def _load(path, keys, columns):
    frame = pd.read_csv(path)
    if frame.empty or not set(keys + columns) <= set(frame.columns):
        raise ValueError(f"Missing scenario columns or rows: {path}")
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate scenario keys: {path}")
    return frame.set_index(keys)


@dataclass
class ScenarioData:
    levels: pd.DataFrame
    solar: pd.DataFrame
    diffusion: pd.DataFrame
    proxies: pd.DataFrame
    overrides: pd.DataFrame
    settings: dict
    renovation: dict = field(default_factory=dict)

    def assignment(self, iso3):
        proxy = iso3 not in ASSIGNMENTS and iso3 not in ASEAN5
        source = self.proxies.loc[iso3, "proxy"] if proxy else iso3
        landed = source == "ASEAN_C-L"
        table = ("ASEAN5" if source in ASEAN5 or landed else
                 "CHN" if source == "CHN_cold" else source)
        regime, zone = ASSIGNMENTS[table]
        return table, regime, zone, proxy, landed

    def level(self, iso3, level, ht, u_floor):
        table, regime, _, _, landed = self.assignment(iso3)
        row_level = level
        if level == "C" and table == "ASEAN5":
            row_level = "C-L" if landed or ht == "single" else "C-A"
        row = self.levels.loc[table, row_level]
        solar = self.solar.loc[regime, level]
        return Performance(float(row.u_wall), float(row.u_roof), float(row.u_window),
                           u_floor, float(row.shgc), float(solar.f_shade),
                           float(row.n50), float(solar.alpha_roof))


def load_scenario_data(levels_csv, solar_csv, diffusion_csv, proxy_csv,
                       overrides_csv, assumptions):
    """All file paths and coverage assumptions are supplied by the caller."""
    levels = _load(levels_csv, ["country", "level"],
                   ["u_wall", "u_roof", "u_window", "shgc", "n50"])
    solar = _load(solar_csv, ["regime", "level"], ["f_shade", "alpha_roof"])
    diffusion = _load(diffusion_csv, ["country"], ["policy_year", "horizon"])
    proxies = _load(proxy_csv, ["iso3"], ["proxy", "rationale"])
    overrides = _load(overrides_csv, ["parameter", "zone_or_type"], ["value"])
    for frame, columns in ((levels, ["u_wall", "u_roof", "u_window", "shgc", "n50"]),
                           (solar, ["f_shade", "alpha_roof"]), (overrides, ["value"])):
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
            if any(not math.isfinite(x) or x < 0 for x in frame[column]):
                raise ValueError(f"Invalid scenario property: {column}")
            if column in ("shgc", "f_shade", "alpha_roof") and (frame[column] > 1).any():
                raise ValueError(f"Scenario fraction exceeds one: {column}")
    for row in diffusion.itertuples():
        if not math.isfinite(row.horizon) or row.horizon >= 2050:
            raise ValueError("Scenario horizons must be finite and earlier than 2050.")
        if not pd.isna(row.policy_year) and (
            not math.isfinite(row.policy_year) or row.policy_year > row.horizon
        ):
            raise ValueError("Policy year must be finite and no later than horizon.")
    for country in levels.index.get_level_values(0).unique():
        ordered = [level for level in ("C", "P", "A", "F") if (country, level) in levels.index]
        for before, after in zip(ordered, ordered[1:]):
            if levels.loc[(country, after), "shgc"] > levels.loc[(country, before), "shgc"]:
                warnings.warn(f"{country} SHGC increases from {before} to {after}; source retained.",
                              UserWarning, stacklevel=2)
    return ScenarioData(levels, solar, diffusion, proxies, overrides,
                        assumptions["scenario"], assumptions["renovation"])
