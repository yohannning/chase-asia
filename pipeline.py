"""Single entry point for the analysis of the manuscript.

    python pipeline.py <stage> [<stage> ...] [options]
    python pipeline.py all --dry-run          # print every command in order
    python pipeline.py list                   # stages and the manuscript parts they feed

Every stage runs scripts from the repository root. Grid runs of the load model
(large .nc files) and their logs go to out_root (config/paths.local.yaml); all
post-processing results go to results_root (default <repo>/results). Stages that start grid runs of the cooling-load model
(loads, and the --with-loads parts of growth, delay and retrofit) need the ISIMIP3b
climate files and take hours per GCM; all other stages take minutes.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from src.util.paths import GRID_TAG, WINDOW_TAG, load_paths  # noqa: E402

GCMS = ["gfdl-esm4", "ipsl-cm6a-lr", "mpi-esm1-2-hr", "mri-esm2-0", "ukesm1-0-ll"]
ALL_SSPS = "ssp126,ssp245,ssp370,ssp585"
ENVELOPES = "Baseline,S1,S2,S3,S4,S1U,S2U,S3U,S4U,TC,TCU"
A = "analysis"


class Runner:
    def __init__(self, args):
        self.dry = args.dry_run
        self.gcms = args.gcms.split(",")
        self.parallel = args.parallel
        self.with_loads = args.with_loads
        paths = load_paths(args.paths) if args.paths else load_paths()
        self.out = Path(paths["out_root"])
        self.res = Path(paths["results_root"])
        self.env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        if args.paths:
            self.env["ADVCCR_PATHS"] = str(Path(args.paths).resolve())

    def py(self, script, *argv, env=None):
        cmd = [sys.executable, str(script), *map(str, argv)]
        print("$", " ".join(cmd) if not env else " ".join(f"{k}={v}" for k, v in env.items()) + " " + " ".join(cmd), flush=True)
        if self.dry:
            return
        r = subprocess.run(cmd, cwd=REPO, env={**self.env, **(env or {})})
        if r.returncode:
            sys.exit(f"failed ({r.returncode}): {' '.join(cmd)}")

    def loads(self, log_dir, argv_for_gcm):
        """Grid runs of the load model, one process per GCM (in parallel with --parallel)."""
        log_dir = self.out / log_dir
        procs = []
        for g in self.gcms:
            cmd = [sys.executable, "scripts/run_model.py", "loads", "--gcms", g, *map(str, argv_for_gcm(g))]
            print("$", " ".join(cmd), f"> {log_dir / (g + '.log')}", flush=True)
            if self.dry:
                continue
            log_dir.mkdir(parents=True, exist_ok=True)
            f = open(log_dir / f"{g}.log", "a", encoding="utf-8")
            p = subprocess.Popen(cmd, cwd=REPO, env=self.env, stdout=f, stderr=subprocess.STDOUT)
            procs.append((g, p, f))
            if not self.parallel:
                p.wait()
        bad = []
        for g, p, f in procs:
            p.wait()
            f.close()
            if p.returncode:
                bad.append(g)
        if bad:
            sys.exit(f"load runs failed for {bad}; see {log_dir}")


# ------------------------------------------------------------------ stages
def s_inputs(r):
    """data/processed (floor area, ownership, cooled share, grids)."""
    r.py("scripts/build_inputs.py")


def s_loads(r):
    """Methods 2.1-2.2: cooling loads, 11 envelopes x 24/26/28 C x 4 SSPs (grid files in out_root)."""
    r.loads("logs/loads", lambda g: ["--ssps", "SSP1,SSP2,SSP3,SSP5", "--scenarios", ENVELOPES,
                                      "--setpoints", "24,26,28", "--decompose-load", "--tag", GRID_TAG])


def s_aggregate(r):
    """Country means of the grid loads (population-weighted) and the load decomposition."""
    lg = r.res / "aggregate"
    r.py(f"{A}/01_aggregate/aggregate.py", ALL_SSPS, lg / "country.csv", f"*c12g_housing_type_{GRID_TAG}.nc")
    r.py(f"{A}/01_aggregate/aggregate_dec.py", ALL_SSPS, lg / "country_dec.csv", f"*c12g_housing_type_{GRID_TAG}.nc")


def s_equipment(r):
    """Methods 2.3: AC stock (efficiency, refrigerant, lifetime), A0-A3 x 4 SSPs."""
    r.py("scripts/run_model.py", "equipment", "--overwrite")


def s_electricity(r):
    """Methods 2.4: cooling electricity for all combinations (E.pkl) and summary tables."""
    for s in ["build.py", "ana.py", "frozen.py"]:
        r.py(f"{A}/02_electricity/{s}")


def s_emissions(r):
    """Methods 2.4: AR6 emission factors and emissions (with the first access variant)."""
    r.py(f"{A}/03_emissions/build_ef.py")
    r.py(f"{A}/04_access/access/build_access_inputs.py")
    r.py(f"{A}/04_access/access/access_results.py")
    r.py(f"{A}/03_emissions/emissions.py")


def s_access(r):
    """Methods 2.5: expanded access to cooling (climate-maximum ownership; WBGT exposure)."""
    for s in ["build_access_inputs.py", "access_results.py", "emissions.py"]:
        r.py(f"{A}/04_access/access_cm/{s}")
    for s in ["need_all.py", "build_access_inputs.py", "access_results.py", "emissions.py"]:
        r.py(f"{A}/04_access/access_wbgt/{s}")


def s_growth(r):
    """Results 3.1: growth of No Action split into socioeconomic and climate parts."""
    if r.with_loads:
        r.loads("logs/growth_cf2020", lambda g: ["--ssps", "SSP2", "--scenarios", "Baseline", "--setpoints", "24",
                                                      "--tag", "cf2020", "--", "--climate-fixed-year", "2020"])
        r.py(f"{A}/01_aggregate/aggregate.py", "ssp245", r.res / "aggregate/country_cf2020.csv",
             "*cf2020_housing_type_cf2020.nc", env={"AGG_MAPS": "0"})
    r.py(f"{A}/07_humidity/growth_cf.py", "--all")


def s_waterfall(r):
    """Results 3.2: waterfall steps 2025-2100 (Fig. 5)."""
    r.py(f"{A}/04_access/access_wbgt/steps_all.py")


def s_delay(r):
    """Supplementary Fig. S2: envelope and AC measures delayed by 10 years."""
    d = r.res / "delay"
    r.py("scripts/run_model.py", "equipment", "--ssps", "SSP2", "--overwrite", "--out", d / "eq_equipment.csv")
    r.py("scripts/run_model.py", "equipment", "--ssps", "SSP2", "--overwrite", "--out", d / "eq_equipment_delay10.csv",
         "--config", f"{A}/06_delay/equipment_delay10.yaml")
    r.py(f"{A}/06_delay/delay.py")
    if r.with_loads:  # exact envelope delay (not used in the manuscript, which shifts the S1 ratio by 10 years)
        r.loads("logs/delay", lambda g: ["--ssps", "SSP2", "--scenarios", "S2D,S3D,TCD",
                                         "--setpoints", "24,26,28", "--tag", GRID_TAG])
        r.py(f"{A}/01_aggregate/aggregate.py", "ssp245", d / "country_delay.csv",
             f"*D_ssp245_*c12g_housing_type_{GRID_TAG}.nc", env={"AGG_MAPS": "0"})
        r.py(f"{A}/06_delay/envelope_delay_post.py")


def s_humidity(r):
    """Results 3.4 and Supplementary Fig. S1: humidity and airtightness diagnostics; efficiency in use."""
    h = r.res / "humidity"
    for s in ["hum_lever.py", "hum_ts.py", "hum_ts2.py"]:
        r.py(f"{A}/07_humidity/{s}")
    r.py("scripts/run_model.py", "equipment", "--ssps", "SSP2", "--overwrite", "--out", h / "eq_base.csv")
    r.py("scripts/run_model.py", "equipment", "--ssps", "SSP2", "--overwrite", "--out", h / "eq_a2lite.csv",
         "--config", f"{A}/07_humidity/equipment_a2lite.yaml")
    r.py(f"{A}/07_humidity/sens.py")


def s_retrofit(r):
    """Results 3.4: envelope retrofit limited to windows and solar control (S3W/S4W/S3WN/S4WN)."""
    w = r.res / "retrofit_window"
    if r.with_loads:
        r.loads("logs/retrofit_window", lambda g: ["--ssps", "SSP2", "--scenarios", "S3W,S4W,S3WN,S4WN",
                                                   "--setpoints", "24", "--tag", WINDOW_TAG])
        for f in (25, 75):  # share of the n50 gain kept by window-only retrofit (assumptions.yaml)
            cfg = w / f"assumptions_f{f}.yaml"
            if not r.dry:
                import re
                txt = (REPO / "config/assumptions.yaml").read_text(encoding="utf-8")
                cfg.write_text(re.sub(r"(?m)^(\s*retrofit_window_n50_share:\s*)[^#\s]+", rf"\g<1>0.{f}", txt),
                               encoding="utf-8")
            r.loads("logs/retrofit_window", lambda g, cfg=cfg, f=f: [
                "--ssps", "SSP2", "--scenarios", "S3WN,S4WN", "--setpoints", "24", "--countries", "IND,IDN",
                "--assumptions-yaml", cfg, "--tag", f"{WINDOW_TAG}f{f}"])
    for name, tag in [("window", WINDOW_TAG), ("window_f25", f"{WINDOW_TAG}f25"), ("window_f75", f"{WINDOW_TAG}f75")]:
        r.py(f"{A}/08_retrofit_window/agg_cropped.py", "ssp245", w / f"country_{name}.csv", f"*_{tag}.nc")
    r.py(f"{A}/08_retrofit_window/retrofit_window.py")


def s_tables(r):
    """Tables behind Figs. 3-9 and S3, S6, S7 (results/tables)."""
    r.py(f"{A}/09_figure_tables/build_figure_tables.py")


def s_cumulative(r):
    """Results 3.2 and Supplementary Figs. S11-S12: cumulative emissions 2022-2050/2100."""
    for s in ["cumwf.py", "c09.py", "cumfigs.py"]:
        r.py(f"{A}/05_cumulative/{s}")


def s_figures(r):
    """All manuscript and Supplementary figures (1000 dpi)."""
    r.py(f"{A}/10_figures/run_all.py", "--dpi", "1000")


STAGES = {
    "inputs": s_inputs, "loads": s_loads, "aggregate": s_aggregate, "equipment": s_equipment,
    "electricity": s_electricity, "emissions": s_emissions, "access": s_access, "growth": s_growth,
    "waterfall": s_waterfall, "delay": s_delay, "humidity": s_humidity, "retrofit": s_retrofit,
    "tables": s_tables, "cumulative": s_cumulative, "figures": s_figures,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", help="'all', 'list', or stage names: " + ", ".join(STAGES))
    ap.add_argument("--gcms", default=",".join(GCMS), help="GCMs for grid runs (default: all five)")
    ap.add_argument("--parallel", action="store_true", help="run the GCMs of a grid run at the same time")
    ap.add_argument("--with-loads", action="store_true",
                    help="also start the extra grid runs of growth, delay and retrofit")
    ap.add_argument("--paths", help="paths YAML (default: ADVCCR_PATHS or config/paths.local.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = ap.parse_args(argv)
    if args.stages == ["list"]:
        for k, f in STAGES.items():
            print(f"{k:12s} {f.__doc__}")
        return
    todo = list(STAGES) if args.stages == ["all"] else args.stages
    for s in todo:
        if s not in STAGES:
            ap.error(f"unknown stage {s!r}")
    r = Runner(args)
    for s in todo:
        print(f"\n=== {s}: {STAGES[s].__doc__}", flush=True)
        STAGES[s](r)


if __name__ == "__main__":
    main()
