"""The one-figure summary of the project: results/figures/headline.png.

Left:  how reliable each method is against how much work it does (OTM scheme, all
       three true volatilities, every contract that carries volatility information).
Right: why textbook Newton fails. Contracts are grouped by vega at the true sigma
       (how much the price moves when sigma moves); Newton's success rate collapses
       exactly where vega is tiny, while our hybrid stays at 100%.

Usage: python headline.py [--results results]   (run run_benchmark.py --scheme otm first)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HYBRID, NEWTON, OTHER = "#2370cd", "#dc3c3d", "#8a8a8a"
INK, INK_MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
LABELS = {"bisection": "bisection", "brent": "Brent", "ridders": "Ridders",
          "newton": "Newton", "newton_bisect": "our hybrid"}
VEGA_BINS = [0, 1e-6, 1e-4, 1e-2, 1, np.inf]
VEGA_NAMES = ["< 1e-6", "1e-6 to 1e-4", "1e-4 to 0.01", "0.01 to 1", "> 1"]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def load(results="results", scheme="otm"):
    df = pd.read_csv(Path(results) / scheme / "results.csv")
    return df[df.posedness != "no_info"]


def reliability_and_cost(df):
    """Per method: % of contracts solved and median price evaluations when solved."""
    g = df.groupby("method")
    return pd.DataFrame({
        "solved_%": 100 * g.outcome.apply(lambda o: (o == "ok").mean()),
        "median_evals": g.apply(lambda d: d.loc[d.outcome == "ok", "price_evals"].median(),
                                include_groups=False),
        "contracts": g.size(),
    })


def success_by_vega(df, methods=("newton", "newton_bisect")):
    """% solved per vega band, for the given methods."""
    d = df[df.method.isin(methods)].copy()
    d["vega band"] = pd.cut(d.vega, VEGA_BINS, labels=VEGA_NAMES, right=False)
    t = d.pivot_table(index="vega band", columns="method", values="outcome", observed=False,
                      aggfunc=lambda o: 100 * (o == "ok").mean())
    t["contracts"] = d[d.method == methods[0]].groupby("vega band", observed=False).size()
    return t


def plot(df, out):
    rc = reliability_and_cost(df).dropna(subset=["median_evals"])
    sv = success_by_vega(df)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)

    # Left: reliability vs cost
    for m, r in rc.iterrows():
        col = HYBRID if m == "newton_bisect" else NEWTON if m == "newton" else OTHER
        a.scatter(r.median_evals, r["solved_%"], s=90, color=col, zorder=3,
                  edgecolor="white", linewidth=2)
        dx, dy, ha = {"newton_bisect": (1, 2.2, "right"), "brent": (-1, 2.2, "left"),
                      "ridders": (0, -4.5, "center"), "newton": (0, -4.5, "center")}.get(m, (0, 2.2, "center"))
        a.annotate(f"{LABELS.get(m, m)}  ({r['solved_%']:.0f}%, {r.median_evals:.0f})",
                   (r.median_evals + dx, r["solved_%"] + dy), ha=ha, fontsize=9,
                   color=INK, fontweight="bold" if m == "newton_bisect" else "normal")
    a.set_xlim(0, 52)
    a.set_ylim(60, 106)
    a.set_xlabel("work: median price evaluations per solve  (lower is better)")
    a.set_ylabel("contracts solved, %  (higher is better)")
    a.set_title("Our hybrid is as reliable as the safe methods\nand about as cheap as Newton",
                loc="left", fontsize=11)
    a.grid(color=GRID, lw=0.8)
    a.set_axisbelow(True)

    # Right: Newton's success by vega band
    x = np.arange(len(sv))
    w = 0.38
    b.bar(x - w / 2 - 0.01, sv["newton"], w, color=NEWTON, label="Newton")
    b.bar(x + w / 2 + 0.01, sv["newton_bisect"], w, color=HYBRID, label="our hybrid")
    for i, (_, r) in enumerate(sv.iterrows()):
        b.text(i - w / 2, r.newton + 1.5, f"{r.newton:.0f}%", ha="center", fontsize=9)
        b.text(i, -14, f"{int(r.contracts)} contracts", ha="center", fontsize=8, color=INK_MUTED)
    b.set_xticks(x, sv.index.astype(str))
    b.set_ylim(0, 128)
    b.set_yticks(range(0, 101, 20))
    b.set_xlabel("vega at the true σ: how much the price moves when σ moves", labelpad=18)
    b.set_ylabel("contracts solved, %")
    b.set_title("Newton fails only where vega is tiny\n(flat price curve, so Newton's step blows up)",
                loc="left", fontsize=11)
    b.legend(frameon=False, loc="upper right", ncol=2)
    b.grid(axis="y", color=GRID, lw=0.8)
    b.set_axisbelow(True)
    b.tick_params(length=0)

    fig.suptitle(f"Recovering a known volatility from {df.contract_id.nunique()} option prices "
                 "(out-of-the-money options, true σ = 0.1, 0.3, 0.6)", color=INK_MUTED, fontsize=10)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out, rc, sv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    df = load(a.results)
    path, rc, sv = plot(df, Path(a.results) / "figures" / "headline.png")
    print(rc.round(1).to_string())
    print(sv.round(1).to_string())
    print(path)


if __name__ == "__main__":
    main()
