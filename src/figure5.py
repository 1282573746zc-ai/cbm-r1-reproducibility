"""Fig. 5: test R2 against MVR_union for the ten models under the mix-grouped and
record-random protocols (five-seed means and SDs)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import MultipleLocator
import pandas as pd
from scipy.spatial import ConvexHull


MODELS = {
    "PGL": ("o", "#1B4F72"), "DCSR": ("D", "#2E86AB"),
    "SR-uncon": ("s", "#5D8AA8"), "RF": ("^", "#A93226"),
    "GB": ("v", "#D68910"), "SVR": ("P", "#6C3483"),
    "MLP": ("X", "#148F77"), "RF-mono": ("<", "#E6B0AA"),
    "HGB": (">", "#F5CBA7"), "HGB-mono": ("h", "#B9770E"),
}
HULL_MODELS = ["RF", "GB", "HGB", "SVR", "MLP"]
STEM = "Fig. 5 Accuracy-physical-consistency plane"
PURPLE = "#7D3C98"


def results(folder, pattern):
    matches = list(folder.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"{len(matches)} files match {pattern}")
    data = pd.read_csv(matches[0])
    data = data.loc[data.Model.isin(MODELS)].copy()
    if len(data) != 50 or data.duplicated(["Seed", "Model"]).any():
        raise ValueError("expected ten models on five seeds")
    if set(data.Seed) != {42, 0, 1, 7, 2024}:
        raise ValueError("unexpected seeds")
    data["MVR_union"] *= 100
    return data


def plot_figure(runs, out):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 14, "axes.labelsize": 15,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.05, "pdf.fonttype": 42,
    })
    grouped = results(runs, "RUN02-*/grouped_all_models.csv")
    random = results(runs, "RUN09-*/pcc1_bounded_random5.csv")
    summaries = [(data.groupby("Model")[["R2_test", "MVR_union"]].mean(),
                  data.groupby("Model")[["R2_test", "MVR_union"]].std(ddof=1))
                 for data in [grouped, random]]
    ymax = 1.18 * max((mu.MVR_union + sd.MVR_union).max() for mu, sd in summaries)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.06), sharey=True)
    fig.subplots_adjust(left=.066, right=.992, top=.923, bottom=.254, wspace=.040)
    titles = ["(a) Mix-grouped protocol (principal)", "(b) Record-random protocol (comparison)"]
    for ax, title, (mu, sd) in zip(axes, titles, summaries):
        ax.set_title(title, fontsize=15, fontweight="bold", pad=8)
        ax.axhspan(-1.8, .8, color="#2E86AB", alpha=.08, zorder=0)
        ax.axhline(0, ls="--", lw=.95, color=".32", zorder=1)
        points = mu.loc[HULL_MODELS, ["R2_test", "MVR_union"]].to_numpy()
        ax.add_patch(Polygon(points[ConvexHull(points).vertices], closed=True,
                             fc=MODELS["RF"][1], ec=MODELS["RF"][1], lw=1.2, ls="--", alpha=.12, zorder=1))
        for model, (marker, color) in MODELS.items():
            mv, err = mu.loc[model], sd.loc[model]
            ax.errorbar(mv.R2_test, mv.MVR_union, xerr=err.R2_test,
                        yerr=[[min(mv.MVR_union, err.MVR_union)], [err.MVR_union]],
                        fmt=marker, ms=9.5, color=color, mec="black", mew=.8, ecolor=".57",
                        capsize=2.5, elinewidth=.95, label=model, zorder=4)
        ax.set_xlim((mu.R2_test - sd.R2_test).min() - .015, .968)
        ax.set_ylim(-ymax * .11, ymax)
        ax.xaxis.set_major_locator(MultipleLocator(.05))
        ax.set_xlabel(r"Predictive accuracy $R^2$ (test set)")
        ax.grid(alpha=.24, lw=.65)
        ax.text(.983, .012, r"Zero-violation band ($\mathrm{MVR}_{\cup}=0$)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=11.5, style="italic",
                color=MODELS["PGL"][1], bbox=dict(fc="white", ec="#2E86AB", alpha=.95,
                                                    lw=.7, boxstyle="round,pad=.18"))
    axes[0].set_ylabel(r"Union monotonicity violation rate $\mathrm{MVR}_{\cup}$ (%)")
    # panel (a): labels for GB and HGB-mono
    grouped_means = summaries[0][0]
    for model, y_fraction, curvature in [("GB", .865, -.24), ("HGB-mono", .305, -.18)]:
        values = grouped_means.loc[model]
        rate = round(values.MVR_union, 1)
        label = (f"{model}: $R^2={values.R2_test:.3f}$\n"
                 f"{rate:g}% observed violations")
        axes[0].annotate(label, xy=(values.R2_test, values.MVR_union),
                         xytext=(.053, y_fraction), textcoords="axes fraction",
                         ha="left", va="center", fontsize=14, fontweight="bold",
                         color=PURPLE, linespacing=1.08,
                         bbox=dict(fc="white", ec=PURPLE, lw=.95, boxstyle="round,pad=.28"),
                         arrowprops=dict(arrowstyle="->", connectionstyle=f"arc3,rad={curvature}",
                                         color=PURPLE, lw=1.55, shrinkA=1.0, shrinkB=5.8,
                                         mutation_scale=15), zorder=6)
    # panel (b): HGB-mono is the only model with R2 > 0.90 and no violation
    mu, sd = summaries[1]
    high_accuracy_zero = mu.index[(mu.R2_test > .90) & (mu.MVR_union == 0)].tolist()
    assert high_accuracy_zero == ["HGB-mono"] and sd.loc["HGB-mono", "MVR_union"] == 0
    ax = axes[1]
    ax.add_patch(Rectangle((.90, -.65), .065, 1.3, fill=False, edgecolor=PURPLE,
                           linewidth=1.3, linestyle=(0, (6, 4)), zorder=3))
    ax.annotate("Only HGB-mono reaches $R^2>0.90$\nwith zero observed violations",
                xy=(mu.loc["HGB-mono", "R2_test"], .68), xytext=(.053, .858),
                textcoords="axes fraction", ha="left", va="center", fontsize=14,
                color=PURPLE, fontweight="bold", linespacing=1.08,
                bbox=dict(fc="white", ec=PURPLE, lw=.95, boxstyle="round,pad=.28"),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.27",
                                color=PURPLE, lw=1.55, shrinkA=1.0, shrinkB=1.5,
                                mutation_scale=15), zorder=6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="lower center", bbox_to_anchor=(.5,.01),
               frameon=True, fontsize=12.7, columnspacing=1.05, handletextpad=.35,
               borderpad=.28, labelspacing=.25)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / (STEM + ".png"), dpi=600)
    fig.savefig(out / (STEM + ".pdf"))
    plt.close(fig)
    print("saved", STEM)


