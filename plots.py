"""Heatmaps of error and evaluation count per method, over log-moneyness x expiry.

One figure per (scheme, true sigma, metric). Cell colour = magnitude (one blue ramp,
light = small). Cells where the method failed on a contract that has volatility
information are drawn hatched (red when the contract is well-posed, orange when
it is ill-posed, see grid.py); contracts with no information in float64 are
light gray. Both are named in the legend so colour never carries meaning alone.

Usage: python plots.py [--results results]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

BLUES = LinearSegmentedColormap.from_list("seq_blue", [
    "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
CRITICAL = "#dc3c3d"
SERIOUS = "#f18a59"
NO_INFO = "#e6e6e6"
INK, INK_MUTED = "#1f1f1f", "#6b6b6b"
METHOD_ORDER = ["bisection", "newton", "newton_bisect", "brent", "ridders", "lets_be_rational"]
METRICS = {
    "error": dict(col="log10_err", label="log10 |σ̂ − σ|", vmin=-16, vmax=-2),
    "evals": dict(col="price_evals", label="price evaluations", vmin=0, vmax=60),
}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})


def heatmaps(df, scheme, sigma, metric, out):
    spec = METRICS[metric]
    d = df[(df.scheme == scheme) & (df.sigma_true == sigma)].copy()
    d["log10_err"] = np.log10(d.abs_err.clip(lower=1e-17))
    methods = [m for m in METHOD_ORDER if m in set(d.method)]
    if metric == "evals":
        methods = [m for m in methods if d.loc[d.method == m, "price_evals"].notna().any()]
    ks = np.sort(d.log_moneyness.unique())
    days = np.sort(d.days.unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(3.1 * len(methods) + 1.2, 3.6),
                             sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    im = None
    for ax, m in zip(axes, methods):
        dm = d[d.method == m]
        val = dm.pivot(index="days", columns="log_moneyness", values=spec["col"]).reindex(index=days, columns=ks)
        out_ = dm.pivot(index="days", columns="log_moneyness", values="outcome").reindex(index=days, columns=ks)
        pos = dm.pivot(index="days", columns="log_moneyness", values="posedness").reindex(index=days, columns=ks)
        fail = (out_ != "ok") & (pos == "well_posed")
        fail_ill = (out_ != "ok") & (pos == "ill_posed")
        noinfo = pos == "no_info"
        shown = val.where(~fail & ~fail_ill & ~noinfo)
        extent = (ks[0] - 0.025, ks[-1] + 0.025, -0.5, len(days) - 0.5)
        im = ax.imshow(shown.values, origin="lower", aspect="auto", cmap=BLUES,
                       vmin=spec["vmin"], vmax=spec["vmax"], extent=extent, interpolation="nearest")
        dk = (ks[1] - ks[0]) / 2
        for (i, j) in zip(*np.nonzero(noinfo.values)):
            ax.add_patch(plt.Rectangle((ks[j] - dk, i - 0.5), 2 * dk, 1, color=NO_INFO, lw=0))
        for (i, j) in zip(*np.nonzero(fail.values)):
            ax.add_patch(plt.Rectangle((ks[j] - dk, i - 0.5), 2 * dk, 1, facecolor=CRITICAL,
                                       edgecolor="white", hatch="////", lw=0))
        for (i, j) in zip(*np.nonzero(fail_ill.values)):
            ax.add_patch(plt.Rectangle((ks[j] - dk, i - 0.5), 2 * dk, 1, facecolor=SERIOUS,
                                       edgecolor="white", hatch="....", lw=0))
        ax.set_title(f"{m}\n{int(fail.values.sum())} failed well-posed, {int(fail_ill.values.sum())} ill-posed",
                     fontsize=9, color=INK)
        ax.set_xlabel("log-moneyness ln(K/F)")
        ax.set_yticks(range(len(days)), [str(x) for x in days])
        ax.tick_params(length=0)
    axes[0].set_ylabel("days to expiry")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label(spec["label"])
    cb.outline.set_visible(False)
    fig.legend(handles=[Patch(facecolor=CRITICAL, hatch="////", edgecolor="white", label="failed, well-posed contract"),
                        Patch(facecolor=SERIOUS, hatch="....", edgecolor="white", label="failed, ill-posed contract"),
                        Patch(facecolor=NO_INFO, label="no vol information in float64")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(f"{metric.capitalize()} by contract, {scheme} scheme, true σ = {sigma:g}", color=INK)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{metric}_{scheme}_sigma{sigma:g}.png"
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    root = Path(a.results)
    frames = [pd.read_csv(p) for p in sorted(root.glob("*/results.csv"))]
    df = pd.concat(frames)
    for scheme in df.scheme.unique():
        for sigma in sorted(df.sigma_true.unique()):
            for metric in METRICS:
                print(heatmaps(df, scheme, sigma, metric, root / "figures"))


if __name__ == "__main__":
    main()
