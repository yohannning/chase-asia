"""Draw all manuscript and Supplementary figures (submitted version).

Each script writes PNG files to the current folder; this runner switches to the
output folder first (default <results_root>/figures).
--dpi forces the resolution of every saved figure (the submitted files used 1000).

Figure -> script (output file):
  Fig. 1, 2   schematic/preview/final.html, c.html -> hires1000.js (Playwright; not run here)
  Fig. 3      fig34.py (Fig3_status2020.png, Fig4_humidity_map.png) + compose_fig3.py (Fig3_status2020_map.png)
  Fig. 4      fig4v.py (Fig4_v1_regions.png, submitted as Fig4_noaction.png)
  Fig. 5      fig6one.py (Fig6_waterfall_one.png)
  Fig. 6      fig7.py (Fig7_measures.png)
  Fig. 7      fig_mix.py (Fig_mix.png)
  Fig. 8      fig9.py (Fig9_latent.png)
  Fig. 9      fig11_phi.py (Fig10a_country_phi.png)
  Fig. S1, S3 figsi.py;  S2 figS_delay2.py;  S4 figS_access_regions.py (map panel a is
              FigS_access_wbgt_map_orig.png, an image without source data);  S5 figS_elec.py;
  Fig. S6     figS_humshare.py;  S7-S9 figS_extra.py;  S10 figS_ef.py;  S11, S12 figS_cumwf.py

usage (repository root):
  python analysis/10_figures/run_all.py                    # all
  python analysis/10_figures/run_all.py --only fig7,fig9 --dpi 1000 --out <dir>
"""
import argparse
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["fig34", "compose_fig3", "fig4v", "fig6one", "fig7", "fig_mix", "fig9", "fig11_phi",
         "figsi", "figS_delay2", "figS_access_regions", "figS_elec", "figS_humshare", "figS_extra",
         "figS_ef", "figS_cumwf"]


def force_dpi(dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.figure as mf
    import PIL.Image as PI
    orig, psave = mf.Figure.savefig, PI.Image.save

    def sv(self, fname, *a, **k):
        k["dpi"] = dpi
        return orig(self, fname, *a, **k)

    def ps(self, fp, *a, **k):
        if "dpi" in k:
            k["dpi"] = (dpi, dpi)
        return psave(self, fp, *a, **k)

    mf.Figure.savefig, PI.Image.save = sv, ps


def main(argv=None):
    sys.path.insert(0, str(HERE))
    from _fig import RES  # noqa: F401  (also validates the paths YAML)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path(RES) / "figures")
    ap.add_argument("--only", help="Comma-separated script names without .py")
    ap.add_argument("--dpi", type=int, help="Override the resolution of every saved figure")
    args = ap.parse_args(argv)
    if args.dpi:
        force_dpi(args.dpi)
    args.out.mkdir(parents=True, exist_ok=True)
    os.chdir(args.out)
    todo = args.only.split(",") if args.only else ORDER
    failed = []
    for name in todo:
        print(f"[{name}]", flush=True)
        try:
            os.chdir(args.out)
            runpy.run_path(str(HERE / f"{name}.py"), run_name="__main__")
        except Exception as e:  # keep going; report at the end
            failed.append((name, repr(e)))
            print("  FAILED:", e, flush=True)
        import matplotlib.pyplot as plt
        plt.close("all")
        os.chdir(args.out)
    print("output:", args.out)
    if failed:
        sys.exit("failed: " + "; ".join(n for n, _ in failed))


if __name__ == "__main__":
    main()
