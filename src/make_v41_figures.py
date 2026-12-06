# -*- coding: utf-8 -*-
"""Fig. 3 (PGL response curves with the output floor) and Fig. 7 (spread over the
five seeds under both protocols)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np

import physics_v40_all as pv
import physics_v41_core as pc
import study_paths

rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 14, "axes.titlesize": 14, "axes.labelsize": 14,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
    "figure.titlesize": 14, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.0,
    "axes.unicode_minus": True, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": True,
})

FIG_OUT = str(study_paths.BUILD / "figures")
os.makedirs(FIG_OUT, exist_ok=True)
CLR = pv.CLR
MAIN7 = pv.MAIN7
FC = r"$f_\mathrm{c}$"


def save(fig, name):
    for ext in ("png", "pdf"):
        p = os.path.join(FIG_OUT, f"{name}.{ext}")
        if ext == "png":
            fig.savefig(p, dpi=600)
        else:
            fig.savefig(p)
    plt.close(fig)
    print("saved", name, flush=True)


def fig3(df_u, Xv_u, y_u):
    # seven test records of random seed 42; dashed segments in (b) show f below zero
    tr, va, te = pv.split(len(y_u), 42)
    pg_clip = pc.PGLClip0(clip0=True).fit(Xv_u[tr], y_u[tr])
    sel = te[np.random.default_rng(0).choice(len(te), 7, replace=False)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.2))
    cm1 = plt.cm.viridis(np.linspace(0.05, 0.9, 7))
    cm2 = plt.cm.plasma(np.linspace(0.05, 0.85, 7))
    ages = np.logspace(0, np.log10(365), 200)
    wcs = np.linspace(Xv_u[:, 0].min(), Xv_u[:, 0].max(), 200)

    for i, idx in enumerate(sel):
        Z = np.tile(Xv_u[idx], (200, 1))
        Z[:, 6] = ages / 28.0
        a1.plot(ages, pg_clip.predict(Z), color=cm1[i], lw=2.2, label=f"$w/c$ = {Xv_u[idx, 0]:.2f}")

        Z = np.tile(Xv_u[idx], (200, 1))
        Z[:, 0] = wcs
        raw_vals = pg_clip.predict_raw(Z)
        clip_vals = pg_clip.predict(Z)
        a2.plot(wcs, clip_vals, color=cm2[i], lw=2.3, label=f"Age = {28 * Xv_u[idx, 6]:.0f} d")
        if np.any(raw_vals < 0):
            neg_y = np.where(raw_vals < 0, raw_vals, np.nan)
            a2.plot(wcs, neg_y, color=cm2[i], lw=1.2, ls="--", alpha=0.65)

    a1.set_xscale("log")
    a1.set_xlabel("Curing age (d)")
    a1.set_ylabel(f"Predicted {FC} (MPa)")
    a1.set_title(r"Monotone non-decreasing in $\tau$")
    a1.legend(ncol=2, fontsize=12, loc="upper left")
    a1.grid(alpha=0.25, which="both")

    a2.axhline(0, ls="--", color="#A93226", lw=1.5, label=r"Non-negativity floor $\max(0, f)$")
    a2.axhspan(-3.0, 0.0, color="#A93226", alpha=0.06)
    a2.set_ylim(-2.5, max(85.0, float(a2.get_ylim()[1])))
    a2.set_xlabel("Water-to-cement ratio $w/c$")
    a2.set_ylabel(f"Predicted {FC} (MPa)")
    a2.set_title(r"Monotone non-increasing in $w/c$ with $\max(0, f)$")
    a2.legend(ncol=2, fontsize=11.5, loc="upper right")
    a2.grid(alpha=0.25)
    a1.text(-0.12, 1.03, "(a)", transform=a1.transAxes, fontweight="bold")
    a2.text(-0.12, 1.03, "(b)", transform=a2.transAxes, fontweight="bold")
    fig.tight_layout()
    save(fig, "Fig. 3 Predicted response curves of PGL in the two constrained directions")


def fig7(df_grp, df_rnd):
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), sharex="col")
    specs = [
        (0, df_grp, "Mix-grouped (principal)"),
        (1, df_rnd, "Record-random (comparison)"),
    ]
    labs_p = [("a", "b"), ("c", "d")]
    for row_i, dfp, pname in specs:
        for col_j, (col_name, ylab, scale) in enumerate([("R2_test", r"Test-set $R^2$", 1.0),
                                                          ("MVR_union", r"$\mathrm{MVR}_\cup$ (%)", 100.0)]):
            ax = axes[row_i, col_j]
            dd = [dfp[dfp.Model == m].sort_values("Seed")[col_name].values * scale for m in MAIN7]
            bp = ax.boxplot(dd, patch_artist=True, widths=0.58, medianprops=dict(color="k", lw=1.6))
            for p_, m in zip(bp["boxes"], MAIN7):
                p_.set_facecolor(CLR[m]); p_.set_alpha(0.72)
            ax.set_ylabel(f"{ylab}\n[{pname}]")
            ax.grid(alpha=0.25, axis="y")
            ax.text(-0.13, 1.03, f"({labs_p[row_i][col_j]})", transform=ax.transAxes, fontweight="bold")
            if row_i == 1:
                ax.set_xticks(range(1, len(MAIN7) + 1))
                ax.set_xticklabels(MAIN7, rotation=30, ha="right")
    fig.tight_layout()
    save(fig, "Fig. 7 Across-split distributions of test R2 and MVR")


