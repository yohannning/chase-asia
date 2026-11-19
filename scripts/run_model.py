"""Run the cooling-load grid model (loads) or the AC stock model (equipment) with the local paths YAML."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

# Support direct invocation as well as python -m scripts.run_model.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.util.paths import load_paths, repo_root

SCENARIOS = "Baseline,S1,S2,S3,S4,S1U,S2U,S3U,S4U,TC,TCU"
SSPS = "SSP1,SSP2,SSP3,SSP5"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    loads = commands.add_parser(
        "loads", allow_abbrev=False,
        description="Defaults: eleven-envelope load set of the manuscript. Grid files go to "
        "out_root/<scenario>/<ssp>/ with the --tag suffix (manuscript runs: src/util/paths.GRID_TAG). "
        "Delay S2D/S3D/S4D/TCD and window S3W/S4W/S3WN/S4WN variants run "
        "only when explicitly listed in --scenarios. Extra engine args follow --.",
    )
    equipment = commands.add_parser(
        "equipment", allow_abbrev=False,
        description="config/equipment.yaml, upc units per capita, refrigerant_shares.csv, "
        "Baseline, A0-A3, SSP1/2/3/5, including spin-up rows.",
    )
    for command in (loads, equipment):
        command.add_argument("--paths", type=Path, help="Paths YAML; else ADVCCR_PATHS/local YAML.")
        command.add_argument("--countries")
        command.add_argument("--overwrite", action="store_true")
    loads.add_argument("--gcms", required=True)
    loads.add_argument("--scenarios", default=SCENARIOS)
    loads.add_argument("--ssps", default=SSPS)
    loads.add_argument("--setpoints", default="24,26,28")
    # Required: a new tag for new runs (the manuscript loads use src/util/paths.GRID_TAG).
    loads.add_argument("--tag", required=True)
    loads.add_argument("--decompose-load", action="store_true")
    loads.add_argument("--assumptions-yaml", type=Path)
    loads.add_argument("--dry-run", action="store_true")
    equipment.add_argument("--out", type=Path, help="Default: <results_root>/equipment/equipment.csv")
    equipment.add_argument("--config", type=Path,
                           help="Equipment YAML (default config/equipment.yaml; the +10-year "
                                "AC delay uses analysis/06_delay/equipment_delay10.yaml).")
    equipment.add_argument("--ssps", default=SSPS)
    return parser


def build_loads_argv(args, paths, extra=()):
    """Pure argument construction, without model execution or file access."""
    argv = []
    for key in ("out_root", "climate_root", "gpkg", "rho_nc"):
        argv += ["--" + key.replace("_", "-"), str(paths[key])]
    argv += ["--repo-data", str(repo_root() / "data")]
    for key in ("gcms", "scenarios", "ssps", "setpoints", "tag"):
        argv += ["--" + key, getattr(args, key)]
    argv += ["--housing-type-axis"]
    if args.countries is not None:
        argv += ["--countries", args.countries]
    if args.assumptions_yaml is not None:
        argv += ["--assumptions-yaml", str(args.assumptions_yaml)]
    for key in ("decompose_load", "dry_run", "overwrite"):
        if getattr(args, key):
            argv += ["--" + key.replace("_", "-")]
    return argv + list(extra)


def equipment_output(args, paths):
    return args.out if args.out is not None else (
        paths["results_root"] / "equipment/equipment.csv"
    )


def build_equipment_argv(args, paths):
    """The original output has SSP1/2/3/5, A0-A3 and spin-up rows."""
    repo = repo_root()
    argv = [
        "--out", str(equipment_output(args, paths)),
        "--ssps", getattr(args, "ssps", SSPS), "--levels", "A0,A1,A2,A3", "--scenarios", "Baseline",
        # ac_penetration in upc means units per capita.
        "--ac-penetration-csv", str(repo / "data/processed/upc.csv"),
        "--shares-csv", str(repo / "data/raw/equipment/refrigerant_shares.csv"),
        "--config", str(Path(args.config).expanduser().resolve() if getattr(args, "config", None) else repo / "config/equipment.yaml"),
    ]
    if args.countries is not None:
        argv += ["--countries", args.countries]
    return argv


def main(argv=None):
    parser = build_parser()
    tokens = list(sys.argv[1:] if argv is None else argv)
    if "--" in tokens:
        split = tokens.index("--")
        tokens, extra = tokens[:split], tokens[split + 1:]
    else:
        extra = []
    args = parser.parse_args(tokens)
    if args.command == "equipment" and extra:
        parser.error("Extra arguments after -- are supported only by loads.")
    paths = load_paths(args.paths)
    if args.command == "equipment":
        args.out = equipment_output(args, paths).expanduser().resolve()
        if args.out.exists() and not args.overwrite:
            parser.error(f"Output exists: {args.out}; use --overwrite to replace it.")
        return subprocess.call(
            [sys.executable, "-m", "src.run.equipment"] + build_equipment_argv(args, paths),
            cwd=repo_root(),
        )
    if args.assumptions_yaml is not None:
        args.assumptions_yaml = args.assumptions_yaml.expanduser().resolve()
    from scripts.run_scenarios_grid import main as run_loads
    cwd = Path.cwd()
    try:
        os.chdir(repo_root())
        return run_loads(build_loads_argv(args, paths, extra))
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    raise SystemExit(main())
