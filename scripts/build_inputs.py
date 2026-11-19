"""Build the post-processing inputs in data/processed from raw data.

Outputs (default folder data/processed):
  cap_input_full.csv  iso3, ssp, year (2020-2100, 5-yr), floor_m2, pop,
                      ac_penetration, c, upc
  upc.csv          iso3, ssp, year, ac_penetration (= upc; AC units per
                      person, the input of the AC stock model)
  mask.npz            country grid (0.5 deg) of the 25 countries in the
                      climate domain: mask, codes, lat, lon
  pop_weight.npz      gridded population on the same grid, 2020-2100 by decade;
                      within-country weights for the country means of the grid
                      loads (one SSP for all scenarios, --pop-ssp, default ssp2)

Sources:
  floor_m2, pop   data/processed/floor_area_pop.csv (precomputed floor area and
                  SSP population; estimation in Supplementary Note S2)
  ac_penetration  data/raw/equipment/ac_penetration.csv
  c               config/cooled_area_share.yaml (share of floor area cooled
                  in AC-owning households)
  upc             floor_m2 * ac_penetration * c / AREA_PER_UNIT / pop
  mask            GADM 4.1 boundaries (paths YAML key gpkg)
  pop_weight      <population_dir or out_root>/population_0p5_<pop-ssp>.nc
                  (src/data/population.build_population_0p5)

Usage (repository root):
  python scripts/build_inputs.py                    # all four files
  python scripts/build_inputs.py --only cap         # tables only
  python scripts/build_inputs.py --out /tmp/chk      # write elsewhere
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.urban import load_ssp_drivers  # noqa: E402
from src.run.stock_dynamic import floor_area_targets  # noqa: E402
from src.util.paths import load_paths  # noqa: E402

COUNTRIES = ["BGD", "BTN", "CHN", "IDN", "IND", "JPN", "KHM", "KOR", "LAO", "LKA",
             "MNG", "MYS", "NPL", "PAK", "PHL", "THA", "TLS", "TWN", "VNM"]
SSPS = ["SSP1", "SSP2", "SSP3", "SSP5"]
YEARS = list(range(2020, 2101, 5))
AREA_PER_UNIT = 20.0  # m2 of cooled floor area served by one AC unit

# Climate domain of the grid runs (order defines the mask values 1..25).
GRID_CODES = ["CHN", "JPN", "KOR", "PRK", "MNG", "TWN", "BRN", "IDN", "KHM", "LAO", "MMR",
              "MYS", "PHL", "SGP", "THA", "TLS", "VNM", "AFG", "BGD", "BTN", "IND", "LKA",
              "MDV", "NPL", "PAK"]
LAT = np.arange(53.75, -11.26, -0.5)   # 131 cell centres, north to south
LON = np.arange(60.25, 154.26, 0.5)    # 189 cell centres
POP_YEARS = list(range(2020, 2101, 10))


def build_cap(raw: Path) -> pd.DataFrame:
    drivers = load_ssp_drivers(REPO / "data/processed/floor_area_pop.csv",
                               iso3=COUNTRIES, ssp=SSPS)
    rows = []
    for iso in COUNTRIES:
        for ssp in SSPS:
            d = drivers[(drivers.iso3 == iso) & (drivers.ssp == ssp)]
            floor = floor_area_targets(d, None, None, YEARS)
            pop = d.set_index("year")["pop"]
            for y in YEARS:
                rows.append(dict(iso3=iso, ssp=ssp, year=y, floor_m2=floor[y], pop=float(pop[y])))
    cap = pd.DataFrame(rows)

    pen = pd.read_csv(raw / "equipment/ac_penetration.csv")
    cap = cap.merge(pen[["iso3", "ssp", "year", "ac_penetration"]], on=["iso3", "ssp", "year"],
                    how="left", validate="one_to_one")
    if cap.ac_penetration.isna().any():
        raise ValueError("ac_penetration missing for some iso3/ssp/year")

    share = yaml.safe_load(open(REPO / "config/cooled_area_share.yaml", encoding="utf-8"))["c"]
    cap["c"] = cap.iso3.map(share)
    if cap.c.isna().any():
        raise ValueError("config/cooled_area_share.yaml lacks a country")
    cap["upc"] = cap.floor_m2 * cap.ac_penetration * cap.c / AREA_PER_UNIT / cap["pop"]
    # Row order of the manuscript file: country blocks in the order below, then SSP, year.
    order = ["CHN", "JPN", "KOR", "TWN", "MNG", "IDN", "KHM", "LAO", "MYS", "PHL", "THA",
             "TLS", "VNM", "BGD", "BTN", "IND", "LKA", "NPL", "PAK"]
    cap["_o"] = cap.iso3.map({c: i for i, c in enumerate(order)})
    return cap.sort_values(["_o", "ssp", "year"]).drop(columns="_o").reset_index(drop=True)


def build_mask(gpkg: Path) -> dict:
    import geopandas as gpd
    from src.data.climate import country_mask

    g = gpd.read_file(gpkg)
    g = g[g.GID_0.isin(GRID_CODES)].set_index("GID_0").loc[GRID_CODES].reset_index()
    m = country_mask(g, LAT, LON)
    return dict(mask=m.values.astype(np.int16), codes=np.array(GRID_CODES), lat=LAT, lon=LON)


def build_pop(nc: Path) -> dict:
    import xarray as xr

    with xr.open_dataset(nc) as ds:
        p = ds["pop"].sel(year=POP_YEARS, lat=LAT, lon=LON).values.astype(np.float32)
    return dict(pop=p, year=np.array(POP_YEARS, dtype=np.int32))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "data/processed")
    ap.add_argument("--only", choices=["cap", "grid"], help="Build only the tables or only the grids.")
    ap.add_argument("--pop-ssp", default="ssp2",
                    help="SSP of the gridded population used as within-country weights (default ssp2)")
    ap.add_argument("--paths", type=Path, help="Paths YAML (default: ADVCCR_PATHS or config/paths.local.yaml)")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    raw = REPO / "data/raw"

    if args.only in (None, "cap"):
        cap = build_cap(raw)
        cap.to_csv(args.out / "cap_input_full.csv", index=False)
        cap[["iso3", "ssp", "year"]].assign(ac_penetration=cap.upc) \
            .to_csv(args.out / "upc.csv", index=False)
        print("cap_input_full.csv, upc.csv:", cap.shape)

    if args.only in (None, "grid"):
        paths = load_paths(args.paths) if args.paths else load_paths()
        np.savez(args.out / "mask.npz", **build_mask(Path(paths["gpkg"])))
        pop_dir = Path(paths.get("population_dir") or "")
        nc = pop_dir / f"population_0p5_{args.pop_ssp}.nc"
        if not nc.exists():
            nc = Path(paths["out_root"]) / f"population_0p5_{args.pop_ssp}.nc"
        np.savez(args.out / "pop_weight.npz", **build_pop(nc))
        print("mask.npz, pop_weight.npz from", nc)


if __name__ == "__main__":
    main()
