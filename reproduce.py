"""Run the analyses of the paper from the files in this folder.

    python reproduce.py verify            quick check against the archived results
    python reproduce.py stats             corrected comparisons over the 30 splits
    python reproduce.py figures           Figs. 2-7 and S1-S4 from the archived results
    python reproduce.py full --build DIR  all experiments; GP fronts read from the archives
    python reproduce.py fresh --build DIR all experiments with new GP searches (slow)
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = {"verify": "verify", "stats": "stats", "fast": "run_phase1_fast", "grouped": "run_phase1_gp",
           "extra": "run_phase1b_extra", "supplement": "run_phase1c_supplements", "tables": "run_phase1d_tables"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["verify", "figures", "stats", "full", "fresh",
                                          "fast", "grouped", "extra", "supplement", "tables"])
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--figure-input", choices=["archive", "generated"], default="archive")
    args = parser.parse_args()
    build = args.build.resolve()
    for protected in ("src", "reference", "archives", "data"):
        if build == ROOT or build.is_relative_to(ROOT / protected):
            parser.error("choose an output folder outside src, reference, archives and data")
    env = dict(os.environ, CBM_BUILD=str(build), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               MPLCONFIGDIR=str(build / "matplotlib"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PC_FMT="pdf")
    env.pop("CBM_RANDOM_FRONTS", None)
    env.pop("V39_SEEDS", None)

    def run(script, *arguments):
        subprocess.run([sys.executable, str(ROOT / "src" / (script + ".py")), *arguments], env=env, check=True)

    if args.stage == "fresh":
        if build.exists() and any(build.iterdir()):
            parser.error("the fresh GP search needs an empty --build folder")
        run("physics_v39_gp")
        env["CBM_RANDOM_FRONTS"] = str(build / "fresh_random" / "runs")
    stages = ["fast", "grouped", "extra", "supplement", "tables", "figures"] if args.stage in ("full", "fresh") else [args.stage]
    for stage in stages:
        if stage == "grouped" and args.stage != "fresh":
            folder = "RUN02-v41-20261126/gp_grouped_runs"
            shutil.copytree(ROOT / "reference" / folder, build / "runs" / folder, dirs_exist_ok=True)
        if stage == "figures":
            derived = args.stage in ("full", "fresh") or args.figure_input == "generated"
            run("figures", str(build / "runs" if derived else ROOT / "reference"))
        else:
            run(SCRIPTS[stage])


if __name__ == "__main__":
    main()
