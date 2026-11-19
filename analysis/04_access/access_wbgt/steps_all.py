"""Waterfall steps for every target year (2025-2100, 5-year steps) -> steps_all.csv.

Runs wf_year.py once per year (WF_YEAR=<year>), which writes steps_<year>.csv to
<results_root>/access_wbgt, then concatenates them with a year column.
Input of analysis/05_cumulative (cumulative waterfalls) and of Fig. 5.
Run analysis/07_humidity/growth_cf.py --all as well; the waterfalls need both.

usage (repository root): python analysis/04_access/access_wbgt/steps_all.py
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _paths import RES  # noqa: E402

HERE = Path(__file__).resolve().parent
D = Path(RES) / "access_wbgt"
YEARS = range(2025, 2101, 5)
for y in YEARS:
    r = subprocess.run([sys.executable, str(HERE / "wf_year.py")], env={**os.environ, "WF_YEAR": str(y)},
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"wf_year.py failed for {y}:\n{r.stderr[-2000:]}")
    print(y, "ok", flush=True)
pd.concat([pd.read_csv(D / f"steps_{y}.csv").assign(year=y) for y in YEARS]) \
    .to_csv(D / "steps_all.csv", index=False)
print("wrote", D / "steps_all.csv")
