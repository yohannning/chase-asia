"""Build refrigerant_shares.csv (2026-11-09).

Rules applied to every series (country or regional) of the reference table:
  1. Up to the last observed year L the series is unchanged.
     L = last year whose basis is not a legacy regional anchor (countries);
     L = 2022 for the regional series (CJK, SA, ASEAN).
  2. R22 declines linearly from its value in L to zero in 2025 and stays zero
     (bans on R22 room-AC production/import and the Montreal Protocol HCFC
     schedule; see Supplementary).
  3. The R22 share removed relative to the original path is allocated to R32
     and R410A in proportion to their shares in L (to R32 if both are zero).
  4. After L, R410A never increases (no re-emergence of a phased-out HFC);
     any excess goes to R32. R290 follows the original reference path.
  5. R32 closes the sum to one.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "data/raw/equipment/refrigerant_shares_reference.csv"
OUT = REPO / "data/raw/equipment/refrigerant_shares.csv"
REF = ["R22", "R410A", "R32", "R290"]
REGIONAL = {"CJK", "SA", "ASEAN"}
R22_ZERO_YEAR = 2025

table = pd.read_csv(SRC)
rows = []
for key, f in table.groupby("region"):
    f = f.sort_values("year")
    if key in REGIONAL:
        last = 2022
    else:
        obs = f[~f.basis.str.contains("legacy regional anchor", na=False)]
        last = int(obs.year.max())
    s = f.set_index("year")[REF].astype(float)
    years = range(int(s.index.min()), int(s.index.max()) + 1)
    s = s.reindex(years).interpolate(method="index")
    new = s.copy()
    at_l = s.loc[last]
    hfc = at_l["R410A"] + at_l["R32"]
    w410 = at_l["R410A"] / hfc if hfc > 0 else 0.0
    prev410 = at_l["R410A"]
    for y in years:
        if y <= last:
            continue
        r = s.loc[y].copy()
        if y >= R22_ZERO_YEAR:
            r22 = 0.0
        else:
            r22 = at_l["R22"] * (R22_ZERO_YEAR - y) / (R22_ZERO_YEAR - last)
        released = max(r["R22"] - r22, 0.0)
        r410 = r["R410A"] + released * w410
        r410 = min(r410, prev410)
        prev410 = r410
        r290 = r["R290"]
        r32 = 1.0 - r22 - r410 - r290
        if r32 < -1e-12:
            sys.exit(f"negative R32 for {key} {y}")
        new.loc[y] = [r22, r410, max(r32, 0.0), r290]
    for y in years:
        basis = ("as source" if y <= last else
                 f"rule: R22 to 0 by {R22_ZERO_YEAR} from {last}; released share to R32/R410A by {last} ratio; R410A non-increasing; R290 as source")
        rows.append({"region": key, "year": y, **new.loc[y].to_dict(), "basis": basis})

out = pd.DataFrame(rows)
tot = out[REF].sum(axis=1)
assert np.allclose(tot, 1.0, atol=1e-9), tot[~np.isclose(tot, 1.0)]
assert (out[REF] >= -1e-12).all().all()
assert (out.loc[out.year >= R22_ZERO_YEAR, "R22"] == 0).all()
out.to_csv(OUT, index=False)
print("wrote", OUT, len(out))
