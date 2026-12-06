"""Figs. 2-7 and S1-S4. Fig. 1 is a schematic and is not generated here.

Usage: python figures.py <folder with the RUN* result folders>
"""
import json
import sys
from pathlib import Path

import pandas as pd

import make_v41_figures as v41
import physics_v40_all as pv
import physics_v41_core as pc
import study_paths as paths
from figure5 import plot_figure


def fitted_seed42(D, R):
    # The seven models of Figs. 6, S2 and S3 on random seed 42, PGL with the output floor
    X, y = D["X"], D["y"]
    tr, va, te = pv.split(len(y), 42)
    F = {"PGL": pc.PGLClip0().fit(X[tr], y[tr]).predict}
    for m in ("GB", "RF", "SVR", "MLP"):
        F[m] = pv.fit_predict(m, X[tr], y[tr], 42)[1]
    for m in ("DCSR", "SR-uncon"):
        F[m] = pv.run_pred(R["runs"][("main", m, 42)])
    return F, tr, va, te


def main(runs):
    out = paths.BUILD / "figures"
    out.mkdir(parents=True, exist_ok=True)
    raw = pv.load_data(paths.UCI)
    X, y = pv.build_pi(raw)
    D = {"raw": raw, "X": X.values, "y": y}
    rnd = pd.read_csv(next(runs.glob("RUN09-*/pcc1_bounded_random5.csv")))
    grp = pd.read_csv(next(runs.glob("RUN02-*/grouped_all_models.csv")))
    R = {"main": rnd, "runs": {}}
    for name in ("DCSR", "SR-uncon"):
        R["runs"][("main", name, 42)] = json.loads((paths.FRONT / f"main_{name}_42.json").read_text(encoding="utf-8"))
    fitted = fitted_seed42(D, R)
    pv.fig2(D)
    v41.fig3(raw, D["X"], y)
    pv.fig4(D, R)
    plot_figure(runs, out)
    pv.fig6(D, fitted)
    v41.fig7(grp, rnd)
    pv.figS1(D)
    pv.figS2_S3(D, fitted)
    pv.figS4(D)
    print("figures in", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
