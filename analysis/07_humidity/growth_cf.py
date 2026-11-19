"""Growth of No Action emissions from 2022 to a target year, split into
socioeconomic and climate parts (input of the waterfalls, Fig. 5 and Figs. S9, S11, S12).

For each country the emissions of No Action (2020 technology, 2022 NDC factor) in the
target year are evaluated in four states that combine the climate of the load (2020
climate, run with --climate-fixed-year 2020, or the projected climate) with the
climate of AC ownership (2020 or projected):

  soc   2020 climate in the load and in ownership  (socioeconomic change only)
  qcl   projected load, ownership at 2020 climate
  cmc   2020-climate load, projected ownership
  full  projected load and ownership

The climate part is split between load and ownership by Shapley, and the load part
between temperature and humidity in proportion to the change in the load with and
without the latent term. The socioeconomic part from 2022 to the target year is
split by LMDI into population, floor area per capita, availability (Av) and the
load per floor area. I = indirect (electricity) emissions, D = direct (refrigerant).

Inputs (results_root):
  aggregate/country_cf2020.csv          python pipeline.py growth --with-loads
  aggregate/country.csv                 analysis/01_aggregate/aggregate.py
  access_cm/cap_input_access.csv        analysis/04_access/access_cm
  equipment/equipment.csv, emissions/ef_country.csv
Outputs (results_root/humidity):
  growth_cf2020_ID_<year>.csv, and with --all also growth_cf2020_ID_all.csv
  (2025-2100 in 5-year steps; growth_cf2020_ID.csv = 2050)

Usage (repository root):
  python analysis/07_humidity/growth_cf.py --year 2050
  python analysis/07_humidity/growth_cf.py --all
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import RES  # noqa: E402



def load():
    cf = pd.read_csv(f"{RES}/aggregate/country_cf2020.csv")
    fu = pd.read_csv(f"{RES}/aggregate/country.csv")
    fu = fu[(fu.scenario == "Baseline") & (fu.ssp == "ssp245") & (fu.setpoint == "24c12g")]

    def q(d):
        return d.groupby(["iso3", "year"])[["Qcooling", "QcoolingwoHum"]].mean()

    cap = pd.read_csv(f"{RES}/access_cm/cap_input_access.csv")
    cap = cap[cap.ssp == "SSP2"].set_index(["iso3", "year"]).select_dtypes("number")
    eqb = pd.read_csv(f"{RES}/equipment/equipment.csv")
    eqb = eqb[(~eqb.spin_up) & (eqb.ssp == "SSP2") & (eqb.level == "A1")].set_index(["iso3", "year"])
    ef = pd.read_csv(f"{RES}/emissions/ef_country.csv")
    ef22 = ef[(ef.case == "NDC") & (ef.year == 2022)].set_index("iso3").ef_g_per_kwh
    return q(cf), q(fu), cap, eqb, ef22


def growth(YR, Qc, Qf, cap, eqb, EF22):
    c20 = eqb.xs(2020, level="year")
    cop20 = c20.cop_stock
    k20 = c20.ghg_ref_tco2e / c20.capacity_kw
    isos = sorted(set(cap.index.get_level_values(0)) & set(EF22.index))

    def val(r, y, Q, CMy):
        x = cap.loc[(r, y)]
        qq = Q.loc[(r, y)]
        pi = x.CM if CMy is None else cap.loc[(r, CMy)].CM
        pi = pi * x.Av
        piF = x.ac_penetration
        I = qq.Qcooling * x.floor_m2 * pi * x.c / cop20[r] / 1e9 * EF22[r] / 1000
        D = k20[r] * eqb.loc[(r, y)].capacity_kw * (pi / piF if piF > 0 else 1) / 1e6
        return I, D

    def lerp22(f):
        a = np.array(f(2020))
        b = np.array(f(2025))
        return a + 0.4 * (b - a)

    def L(a, b):
        return a if np.isclose(a, b) else (b - a) / (np.log(b) - np.log(a))

    rows = []
    for r in isos:
        I_full, D_full = val(r, YR, Qf, None)
        I_soc, D_soc = val(r, YR, Qc, 2020)
        I_qcl, D_qcl = val(r, YR, Qf, 2020)
        I_cmc, D_cmc = val(r, YR, Qc, None)
        full, soc, ql, cm = I_full + D_full, I_soc + D_soc, I_qcl + D_qcl, I_cmc + D_cmc
        clim_load = 0.5 * ((ql - soc) + (full - cm))
        clim_own = 0.5 * ((cm - soc) + (full - ql))
        dQ = Qf.loc[(r, YR)] - Qc.loc[(r, YR)]
        dH = dQ.Qcooling - dQ.QcoolingwoHum
        share_h = dH / dQ.Qcooling if abs(dQ.Qcooling) > 1e-9 else 0
        I22, D22 = lerp22(lambda y: val(r, y, Qc, 2020))
        x22 = cap.loc[(r, 2020)] + 0.4 * (cap.loc[(r, 2025)] - cap.loc[(r, 2020)])
        x50 = cap.loc[(r, YR)]
        q22 = Qc.loc[(r, 2020)].Qcooling + 0.4 * (Qc.loc[(r, 2025)].Qcooling - Qc.loc[(r, 2020)].Qcooling)
        q50 = Qc.loc[(r, YR)].Qcooling
        fac = {"pop": (x22["pop"], x50["pop"]),
               "fpc": (x22.floor_m2 / x22["pop"], x50.floor_m2 / x50["pop"]),
               "Av": (x22.Av, x50.Av), "q": (q22, q50)}
        out = dict(iso3=r, I22=I22, D22=D22, I_soc=I_soc, D_soc=D_soc, I_full=I_full, D_full=D_full,
                   I_qcl=I_qcl, D_qcl=D_qcl, I_cmc=I_cmc, D_cmc=D_cmc, share_h=share_h,
                   tot22=I22 + D22, soc50=soc, full50=full, clim_load=clim_load, clim_own=clim_own,
                   clim_load_hum=clim_load * share_h, clim_load_temp=clim_load * (1 - share_h))
        for tot0, tot1, keys in [(I22, I_soc, ["pop", "fpc", "Av", "q"]), (D22, D_soc, ["pop", "fpc", "Av"])]:
            w = L(tot0, tot1)
            for k in keys:
                a, b = fac[k]
                out[k] = out.get(k, 0) + (w * np.log(b / a) if a > 0 and b > 0 else 0)
        rows.append(out)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--year", type=int)
    g.add_argument("--all", action="store_true", help="2025-2100 by 5 years and the combined file")
    ap.add_argument("--out", type=Path, default=Path(RES) / "humidity")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    data = load()
    years = list(range(2025, 2101, 5)) if args.all else [args.year]
    frames = []
    for y in years:
        G = growth(y, *data)
        G.to_csv(args.out / f"growth_cf2020_ID_{y}.csv", index=False)
        if y == 2050:
            G.to_csv(args.out / "growth_cf2020_ID.csv", index=False)
        frames.append(G.assign(year=y))
        print(y, "No Action total", round(G.full50.sum(), 1), "Mt", flush=True)
    if args.all:
        pd.concat(frames).to_csv(args.out / "growth_cf2020_ID_all.csv", index=False)


if __name__ == "__main__":
    main()
