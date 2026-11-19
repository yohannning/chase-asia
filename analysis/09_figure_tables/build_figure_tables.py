"""Tables behind the manuscript figures.

Rebuilds every table in ``<results_root>/tables`` that the
figure scripts in ``analysis/10_figures`` read. The definitions are the ones
used for the submitted manuscript; this file consolidates the scripts that
were run step by step at the time (ext1-ext10, lever_emis).

Inputs (all under results_root):
  electricity/E.pkl                            02_electricity/build.py
  equipment/equipment.csv                      scripts/run_model.py equipment
  emissions/ef_country.csv                     03_emissions/build_ef.py
  aggregate/country.csv                        01_aggregate/aggregate.py
  aggregate/country_dec.csv                    01_aggregate/aggregate_dec.py
  aggregate/map_Baseline_ssp245_*_24c12g.npz   01_aggregate/aggregate.py
and data/processed/{mask,pop_weight}.npz in the repository.

Usage (from the repository root):
  python analysis/09_figure_tables/build_figure_tables.py            # all tables
  python analysis/09_figure_tables/build_figure_tables.py --only shapley,levers
  python analysis/09_figure_tables/build_figure_tables.py --out <dir>
"""
import argparse
import glob
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _paths import RES, INPUTS  # noqa: E402

# Combined scenarios: (envelope, AC equipment level, set-point path).
SC = {
    "Current Policies": ("S1", "A1", "P0"),
    "Pledge": ("S2", "A2", "P0"),
    "Pledge+": ("S3", "A3", "P1"),
    "Maximum Feasible": ("TC", "A3", "P2"),
}
MIT = {k: v for k, v in SC.items() if k != "Current Policies"}
SSPS = ["SSP1", "SSP2", "SSP3", "SSP5"]


# ---------------------------------------------------------------- inputs
class Inputs:
    """Lazy loader so that a partial run reads only what it needs."""

    def __init__(self, results_root):
        self.U = Path(results_root)
        self._cache = {}

    def _get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @property
    def E(self):
        return self._get("E", lambda: pd.read_pickle(self.U / "electricity/E.pkl"))

    @property
    def eq(self):
        def load():
            d = pd.read_csv(self.U / "equipment/equipment.csv")
            return d[~d.spin_up].rename(columns={"ssp": "SSP"})
        return self._get("eq", load)

    @property
    def ef(self):
        return self._get("ef", lambda: pd.read_csv(self.U / "emissions/ef_country.csv"))


def gcm_mean(df, keys, cols):
    """Sum over rows within each GCM, then average over GCMs."""
    return df.groupby(keys + ["gcm"])[cols].sum().groupby(keys).mean()


def shapley3(f):
    """Shapley values of three on/off levers for a value function f(e, q, p)."""
    sh = [0.0, 0.0, 0.0]
    for i in range(3):
        others = [j for j in range(3) if j != i]
        for mm in itertools.product([0, 1], repeat=2):
            st = [0, 0, 0]
            st[others[0]], st[others[1]] = mm
            w = 1 / 3 if sum(mm) in (0, 2) else 1 / 6
            hi = st.copy()
            hi[i] = 1
            sh[i] += w * (f(*hi) - f(*st))
    return sh


# ---------------------------------------------------------------- tables
def t_asia_combos(I, F):
    """All envelope x equipment x set-point combinations, Asia, GCM mean (TWh)."""
    K = ["SSP", "scenario", "level", "P", "year"]
    A = gcm_mean(I.E, K, ["E_Qcooling", "E_Qsensible", "E_Qlatent"]).reset_index()
    A.to_csv(F / "asia_combos.csv", index=False)
    return A


def t_country_env(I, F):
    """Envelope scenarios with/without airtightness by country (A1, P0, SSP2)."""
    E = I.E
    s = E[(E.SSP == "SSP2") & (E.level == "A1") & (E.P == "P0")
          & E.scenario.isin(["S1", "S2", "S2U", "S3", "S3U", "S4", "S4U", "TC", "TCU"])]
    gcm_mean(s, ["iso3", "scenario", "year"], ["E_Qcooling", "E_Qsensible", "E_Qlatent"]) \
        .reset_index().to_csv(F / "country_env.csv", index=False)


def _shapley_vs_cp(a, keys):
    """Shapley split of (scenario - Current Policies) electricity over levers."""
    rows = []
    for n, (sv, av, pv) in MIT.items():
        for k in keys:
            def f(e, q, p, k=k):
                return a[(sv if e else "S1", av if q else "A1", pv if p else "P0") + k]
            env, eq_, sp = shapley3(f)
            rows.append(dict(scen=n, key=k, cp=f(0, 0, 0), env=env, eq=eq_, sp=sp, tot=f(1, 1, 1)))
    return rows


def t_shapley(I, F, A=None):
    """Shapley split vs Current Policies, Asia (shapley_ts) and by country."""
    if A is None:
        A = gcm_mean(I.E, ["SSP", "scenario", "level", "P", "year"], ["E_Qcooling"]).reset_index()
    a = A[A.SSP == "SSP2"].set_index(["scenario", "level", "P", "year"]).E_Qcooling
    rows = _shapley_vs_cp(a, [(y,) for y in sorted(A.year.unique())])
    S = pd.DataFrame([dict(scen=r["scen"], year=r["key"][0], **{c: r[c] for c in ("cp", "env", "eq", "sp", "tot")}) for r in rows])
    S.to_csv(F / "shapley_ts.csv", index=False)

    E = I.E[I.E.SSP == "SSP2"]
    c = gcm_mean(E, ["iso3", "scenario", "level", "P", "year"], ["E_Qcooling"]).E_Qcooling
    c = c.reorder_levels(["scenario", "level", "P", "iso3", "year"])
    keys = sorted({(i, y) for i, y in zip(c.index.get_level_values("iso3"), c.index.get_level_values("year"))})
    rows = _shapley_vs_cp(c, keys)
    C = pd.DataFrame([dict(iso3=r["key"][0], scen=r["scen"], year=r["key"][1],
                           **{k: r[k] for k in ("cp", "env", "eq", "sp")}) for r in rows])
    C = C.sort_values(["iso3", "scen", "year"]).reset_index(drop=True)
    C.to_csv(F / "shapley_country_ts.csv", index=False)
    return C


def t_emis_lever(I, F, C=None):
    """Shapley electricity split valued at the NDC emission factor, plus refrigerant."""
    if C is None:
        C = pd.read_csv(F / "shapley_country_ts.csv")
    ef = I.ef[I.ef.case == "NDC"][["iso3", "year", "ef_g_per_kwh"]]
    eq = I.eq[I.eq.SSP == "SSP2"]
    d = eq.pivot_table(index=["iso3", "year"], columns="level", values="ghg_ref_tco2e") / 1e6
    LV = {n: v[1] for n, v in MIT.items()}
    x = C.merge(ef, on=["iso3", "year"])
    for k in ["env", "eq", "sp"]:
        x[k + "_Mt"] = x[k] * x.ef_g_per_kwh / 1000
    x["ref_Mt"] = [d.loc[(i, y), LV[s]] - d.loc[(i, y), "A1"] for i, s, y in zip(x.iso3, x.scen, x.year)]
    x["cp_Mt"] = x.cp * x.ef_g_per_kwh / 1000 + [d.loc[(i, y), "A1"] for i, y in zip(x.iso3, x.year)]
    x.to_csv(F / "emis_lever_country.csv", index=False)
    x.groupby(["scen", "year"])[["env_Mt", "eq_Mt", "sp_Mt", "ref_Mt", "cp_Mt"]].sum() \
        .reset_index().to_csv(F / "emis_lever_asia.csv", index=False)


def t_lever_emis_asia(I, F):
    """Single levers added to Current Policies, total emissions, Asia, SSP2 (Mt)."""
    E = I.E[I.E.SSP == "SSP2"]
    eq = I.eq[I.eq.SSP == "SSP2"]
    D = eq.groupby(["level", "year"]).ghg_ref_tco2e.sum() / 1e6
    EF = {c: I.ef[I.ef.case == c].set_index(["iso3", "year"]).ef_g_per_kwh
          for c in ["CurrentPolicies", "NDC", "NetZero"]}

    def twh(s, a, p):
        d = E[(E.scenario == s) & (E.level == a) & (E.P == p)]
        return gcm_mean(d, ["iso3", "year"], ["E_Qcooling"]).E_Qcooling

    def ind(t, case):
        return (t * EF[case].reindex(t.index) / 1000).groupby("year").sum()

    cpT = twh("S1", "A1", "P0")
    rows = {"Current Policies": ind(cpT, "CurrentPolicies") + D["A1"]}
    for s in ["S2", "S3", "S4", "TC"]:
        rows[f"env_{s}"] = ind(twh(s, "A1", "P0"), "CurrentPolicies") + D["A1"]
    for a in ["A2", "A3"]:
        rows[f"eff_{a}"] = ind(twh("S1", a, "P0"), "CurrentPolicies") + D["A1"]
        rows[f"ref_{a}"] = ind(cpT, "CurrentPolicies") + D[a]
    for p in ["P1", "P2"]:
        rows[f"sp_{p}"] = ind(twh("S1", "A1", p), "CurrentPolicies") + D["A1"]
    for c in ["NDC", "NetZero"]:
        rows[f"grid_{c}"] = ind(cpT, c) + D["A1"]
    R = pd.DataFrame(rows)
    R = R[R.index.isin(range(2020, 2101, 5))]
    R.to_csv(F / "lever_emis_asia.csv")


def t_reduction_ts(I, F, airtight=True):
    """Five-way split of each scenario vs Frozen (2020 technology), by country.

    frz + env + eff + sp + ref + grid = scenario, exactly. Electricity terms
    are valued at the 2022 NDC factor; grid = scenario electricity x change in
    the factor since 2022. airtight=False uses the variants with airtightness
    held constant (S2U, S3U, TCU) and writes the *_U files.
    """
    E = I.E[I.E.SSP == "SSP2"].copy()
    eq = I.eq[I.eq.SSP == "SSP2"]
    c20 = eq[(eq.year == 2020) & (eq.level == "A1")].set_index("iso3")
    cop20 = c20.cop_stock
    k20 = c20.ghg_ref_tco2e / c20.capacity_kw
    E["E_frz"] = E.E_Qcooling * E.cop_stock / E.iso3.map(cop20)
    a = gcm_mean(E, ["iso3", "scenario", "level", "P", "year"], ["E_Qcooling", "E_frz"])
    d = eq.pivot_table(index=["iso3", "year"], columns="level", values="ghg_ref_tco2e") / 1e6
    cap = eq[eq.level == "A1"].set_index(["iso3", "year"]).capacity_kw
    ef = I.ef
    e22 = ef[(ef.case == "NDC") & (ef.year == 2022)].set_index("iso3").ef_g_per_kwh / 1000
    eN = ef[ef.case == "NDC"].set_index(["iso3", "year"]).ef_g_per_kwh / 1000
    sc = SC if airtight else {"Pledge": ("S2U", "A2", "P0"), "Pledge+": ("S3U", "A3", "P1"),
                              "Maximum Feasible": ("TCU", "A3", "P2")}
    rows = []
    for iso in a.index.get_level_values(0).unique():
        if iso not in cop20.index or iso not in e22.index:
            continue
        for y in sorted(E.year.unique()):
            dfrz = k20[iso] * cap[(iso, y)] / 1e6
            for n, (sv, av, pv) in sc.items():
                def f(e, q, p):
                    r = a.loc[(iso, sv if e else "Baseline", av if q else "A1", pv if p else "P0", y)]
                    return r.E_Qcooling if q else r.E_frz
                sh = shapley3(f)
                Ex = f(1, 1, 1)
                rows.append(dict(
                    iso3=iso, scen=n, year=y, frz_TWh=f(0, 0, 0), env_TWh=sh[0], eff_TWh=sh[1],
                    sp_TWh=sh[2], scen_TWh=Ex, frz_Mt=f(0, 0, 0) * e22[iso] + dfrz,
                    env_Mt=sh[0] * e22[iso], eff_Mt=sh[1] * e22[iso], sp_Mt=sh[2] * e22[iso],
                    ref_Mt=d.loc[(iso, y), av] - dfrz, grid_Mt=Ex * (eN[(iso, y)] - e22[iso]),
                    scen_Mt=Ex * eN[(iso, y)] + d.loc[(iso, y), av]))
    X = pd.DataFrame(rows)
    sfx = "" if airtight else "_U"
    X.to_csv(F / f"reduction_ts_country{sfx}.csv", index=False)
    X.groupby(["scen", "year"]).sum(numeric_only=True).reset_index() \
        .to_csv(F / f"reduction_ts_asia{sfx}.csv", index=False)


def t_airtight_ssp(I, F):
    """Combined scenarios with and without airtightness, Asia, all SSPs (NDC factor)."""
    E, eq = I.E, I.eq
    f = I.ef[I.ef.case == "NDC"][["iso3", "year", "ef_g_per_kwh"]]
    out = []
    for S in SSPS:
        for n, (s, a, p) in SC.items():
            dr = eq[(eq.SSP == S) & (eq.level == a)].groupby("year").ghg_ref_tco2e.sum() / 1e6
            for env in [s, s + "U"]:
                d = E[(E.SSP == S) & (E.scenario == env) & (E.level == a) & (E.P == p)]
                d = gcm_mean(d, ["iso3", "year"], ["E_Qcooling"]).E_Qcooling.rename("E") \
                    .reset_index().merge(f, on=["iso3", "year"])
                g = d.assign(ind=d.E * d.ef_g_per_kwh / 1000).groupby("year")[["E", "ind"]].sum().reset_index()
                g["dir"] = g.year.map(dr)
                g["tot"] = g.ind + g["dir"]
                g["SSP"] = S
                g["scen"] = n
                g["env"] = "with" if env == s else "without"
                out.append(g)
    pd.concat(out).to_csv(F / "airtight_ssp_ts.csv", index=False)


def t_load_composition(I, F):
    """Shapley split of the cooling load into temperature (T), humidity (H),
    solar (S) and internal gains (I), from the decomposition runs."""
    d = pd.read_csv(I.U / "aggregate/country_dec.csv")
    v = d.groupby(["ssp", "iso3", "year"])[[c for c in d.columns if c.startswith("Q_")]].mean().reset_index()

    def V(h, s, i):
        return v["Q_" + ("H" if h else "x") + ("S" if s else "x") + ("I" if i else "x")]

    out = v[["ssp", "iso3", "year"]].copy()
    out["T"] = v.Q_xxx
    for idx, k in enumerate("HSI"):
        tot = 0
        o = [j for j in range(3) if j != idx]
        for others in itertools.product([0, 1], repeat=2):
            st = [0, 0, 0]
            st[o[0]], st[o[1]] = others
            w = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}[sum(others)]
            hi = st.copy()
            hi[idx] = 1
            tot = tot + w * (V(*hi) - V(*st))
        out[k] = tot
    out["total"] = v.Q_HSI
    out.to_csv(F / "load_composition.csv", index=False)


def t_frozen_and_baseline(I, F):
    """Frozen (2020 COP) Asia by SSP and Baseline electricity by country (GCM range)."""
    E, eq = I.E, I.eq
    c20 = eq[(eq.year == 2020) & (eq.level == "A1")].set_index(["iso3", "SSP"]).cop_stock
    b = E[(E.scenario == "Baseline") & (E.P == "P0") & (E.level == "A1")].copy()
    b["E_frz"] = b.E_Qcooling * b.cop_stock / c20.reindex(pd.MultiIndex.from_frame(b[["iso3", "SSP"]])).values
    b.groupby(["SSP", "year", "gcm"]).E_frz.sum().groupby(["SSP", "year"]).agg(["mean", "min", "max"]) \
        .reset_index().to_csv(F / "r101_frozen_by_ssp.csv", index=False)
    (F / "redo").mkdir(exist_ok=True)
    b.groupby(["SSP", "iso3", "year", "gcm"]).E_Qcooling.sum().groupby(["SSP", "iso3", "year"]) \
        .agg(["mean", "min", "max"]).reset_index().to_csv(F / "redo/country_baseline.csv", index=False)


def t_humidity_map(I, F):
    """Gridded Baseline loads with and without the latent term, ssp245, 24 C, GCM mean."""
    fs = sorted(glob.glob(str(I.U / "aggregate/map_Baseline_ssp245_*_24c12g.npz")))
    if not fs:
        raise FileNotFoundError("map_Baseline_ssp245_*_24c12g.npz not found in <results_root>/aggregate")
    Q = np.mean([np.load(f)["Qcooling"] for f in fs], 0)
    Qw = np.mean([np.load(f)["QcoolingwoHum"] for f in fs], 0)
    M = np.load(f"{INPUTS}/mask.npz", allow_pickle=True)
    P = np.load(f"{INPUTS}/pop_weight.npz")
    np.savez(F / "r104_map.npz", Q=Q, Qw=Qw, lat=M["lat"], lon=M["lon"], mask=M["mask"],
             pop2020=P["pop"][0], pop2050=P["pop"][list(P["year"]).index(2050)])


STEPS = {
    "combos": t_asia_combos,
    "country_env": t_country_env,
    "shapley": t_shapley,
    "emis_lever": t_emis_lever,
    "levers": t_lever_emis_asia,
    "reduction": lambda I, F: (t_reduction_ts(I, F, True), t_reduction_ts(I, F, False)),
    "airtight": t_airtight_ssp,
    "load_composition": t_load_composition,
    "frozen_baseline": t_frozen_and_baseline,
    "map": t_humidity_map,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="Output folder (default <results_root>/tables).")
    ap.add_argument("--only", help="Comma-separated subset of: " + ",".join(STEPS))
    args = ap.parse_args(argv)
    I = Inputs(RES)
    F = args.out or I.U / "tables"
    F.mkdir(parents=True, exist_ok=True)
    steps = args.only.split(",") if args.only else list(STEPS)
    for s in steps:
        if s not in STEPS:
            raise SystemExit(f"unknown step {s!r}; choose from {', '.join(STEPS)}")
    for s in steps:
        print(f"[{s}]", flush=True)
        STEPS[s](I, F)
    print(f"done -> {F}")


if __name__ == "__main__":
    main()
