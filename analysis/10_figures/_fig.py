"""Locations used by the figure scripts in analysis/10_figures.

Every script starts with ``from _fig import *``. Data folders are under results_root
(default <repo>/results), as written by the analysis steps 01-09.
"""
import os
import sys
from pathlib import Path

HERE = str(Path(__file__).resolve().parent)
_ANALYSIS = Path(HERE).parent
sys.path.insert(0, str(_ANALYSIS))
from _paths import RES  # noqa: E402

_S = Path(RES)
FIG = str(_S / "tables") + "/"                             # analysis/09_figure_tables
EMIS = str(_S / "emissions") + "/"                         # 03_emissions
HUM = str(_S / "humidity") + "/"                           # 07_humidity
ACC = str(_S / "access_wbgt") + "/"                        # 04_access/access_wbgt
CUM = str(_S / "cumulative") + "/"                         # 05_cumulative
DELAY = str(_S / "delay") + "/"                            # 06_delay
CUMCODE = str(_ANALYSIS / "05_cumulative")                 # wfmod.py
os.environ.setdefault("MPLBACKEND", "Agg")
