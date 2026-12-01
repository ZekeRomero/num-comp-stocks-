"""QuantLib's three implied-volatility functions on the same options and the same 1e-6 pass mark.

Each is called twice: with defaults (how most people call it) and with accuracy = 1e-12
(the tolerance our own methods use).
  VanillaOption.impliedVolatility   Brent on sigma, priced by AnalyticEuropeanEngine (default accuracy 1e-4)
  blackFormulaImpliedStdDev         safeguarded Newton on sigma*sqrt(T) (default accuracy 1e-6)
  blackFormulaImpliedStdDevLiRS     Li's rational guess + SOR iteration (default accuracy 1e-6)

A failure is "slightly_off" (no error, within 0.01 of the truth), "silent_wrong" (no error,
off by 0.01 or more) or "exception". others_solve marks options that our hybrid and Let's Be
Rational both solve, so the information is in the price and the failure is QuantLib's.

Writes results/quantlib/results.csv, summary.csv and results/figures/quantlib.png.
Usage: python quantlib_study.py   (after run_benchmark.py)
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import QuantLib as ql
from matplotlib.patches import Patch

from grid import build_grid
from run_benchmark import ACC_TOL, SCHEMES

TODAY = ql.Date(1, 12, 2026)
DC = ql.Actual365Fixed()


def option_iv(c, accuracy=None):
    ql.Settings.instance().evaluationDate = TODAY
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(c.S)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, 0.0, DC)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, c.r, DC)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), 0.2, DC)))
    option = ql.EuropeanOption(
        ql.PlainVanillaPayoff(ql.Option.Call if c.flag == "c" else ql.Option.Put, c.K),
        ql.EuropeanExercise(TODAY + c.days))
    if accuracy is None:
        return option.impliedVolatility(c.price, process)
    return option.impliedVolatility(c.price, process, accuracy, 100)


def black_iv(c, accuracy=None, lirs=False):
    args = (ql.Option.Call if c.flag == "c" else ql.Option.Put, c.K,
            c.S * math.exp(c.r * c.T), c.price, math.exp(-c.r * c.T))
    if lirs:
        sd = (ql.blackFormulaImpliedStdDevLiRS(*args) if accuracy is None else
              ql.blackFormulaImpliedStdDevLiRS(*args, 0.0, ql.nullDouble(), 1.0, accuracy, 100))
    else:
        sd = (ql.blackFormulaImpliedStdDev(*args) if accuracy is None else
              ql.blackFormulaImpliedStdDev(*args, 0.0, ql.nullDouble(), accuracy, 100))
    return sd / math.sqrt(c.T)


SOLVERS = {
    "VanillaOption.impliedVolatility, default": lambda c: option_iv(c),
    "VanillaOption.impliedVolatility, 1e-12": lambda c: option_iv(c, 1e-12),
    "blackFormulaImpliedStdDev, default": lambda c: black_iv(c),
    "blackFormulaImpliedStdDev, 1e-12": lambda c: black_iv(c, 1e-12),
    "blackFormulaImpliedStdDevLiRS, default": lambda c: black_iv(c, lirs=True),
    "blackFormulaImpliedStdDevLiRS, 1e-12": lambda c: black_iv(c, 1e-12, lirs=True),
}


def classify(err, exception):
    if exception:
        return "exception"
    if err <= ACC_TOL:
        return "ok"
    return "slightly_off" if err < 1e-2 else "silent_wrong"


def run():
    ours = pd.concat(pd.read_csv(Path("results") / s / "results.csv") for s in SCHEMES)
    ref = ours[ours.method.isin(["newton_bisect", "lets_be_rational"])]
    others_solve = (ref.outcome == "ok").groupby([ref.scheme, ref.contract_id]).all()
    rows = []
    for scheme in SCHEMES:
        for c in build_grid(scheme):
            for name, solve in SOLVERS.items():
                try:
                    sigma, exception = solve(c), ""
                except RuntimeError as e:
                    sigma, exception = math.nan, str(e).strip().splitlines()[-1]
                err = abs(sigma - c.sigma_true) if math.isfinite(sigma) else math.nan
                rows.append(dict(scheme=scheme, solver=name, contract_id=c.id, sigma_true=c.sigma_true,
                                 days=c.days, log_moneyness=c.log_moneyness, price=c.price,
                                 posedness=c.posedness, sigma_hat=sigma, abs_err=err, exception=exception,
                                 outcome=classify(err, exception), others_solve=others_solve[(scheme, c.id)]))
    return pd.DataFrame(rows)


def summarize(df):
    def one(t):
        bad = t[(t.outcome != "ok") & t.others_solve]
        return pd.Series({
            "scored": len(t),
            "ok_%": 100 * (t.outcome == "ok").mean(),
            "slightly_off": (t.outcome == "slightly_off").sum(),
            "silent_wrong": (t.outcome == "silent_wrong").sum(),
            "exception": (t.outcome == "exception").sum(),
            "fails_where_hybrid_and_LBR_succeed": len(bad),
            "of_those_price_ge_1e-8": (bad.price >= 1e-8).sum(),
        })
    d = df[df.posedness != "no_info"]
    return d.groupby(["scheme", "solver"], sort=False).apply(one, include_groups=False).reset_index()


COLORS = {"ok": "#cce3fd", "slightly_off": "#f18a59", "silent_wrong": "#dc3c3d",
          "exception": "#3d3d3d", "no_info": "#e6e6e6"}
HATCH = {"ok": "", "slightly_off": "....", "silent_wrong": "////", "exception": "xxxx", "no_info": ""}
LABEL = {"ok": "solved (error <= 1e-6)", "slightly_off": "off by less than 0.01",
         "silent_wrong": "wrong answer, no error raised", "exception": "raised an error or gave up",
         "no_info": "no vol information in float64 (not scored)"}


def figure(qdf, scheme="otm", sigma=0.3):
    """Outcome map over strike x expiry: Newton, our hybrid, then each QuantLib call."""
    ours = pd.read_csv(Path("results") / scheme / "results.csv")
    ours = ours[ours.sigma_true == sigma]

    def as_ql(t):  # same categories for our methods; not_converged counts as giving up
        return t.assign(outcome=[classify(e, "gave up" if o in ("not_converged", "exception") else "")
                                 for e, o in zip(t.abs_err, t.outcome)])

    q = qdf[(qdf.scheme == scheme) & (qdf.sigma_true == sigma)]
    panels = [("Newton", as_ql(ours[ours.method == "newton"])),
              ("our hybrid", as_ql(ours[ours.method == "newton_bisect"]))]
    panels += [("QuantLib " + s.replace(", 1e", ", accuracy 1e").replace(", ", "\n(") + ")", q[q.solver == s])
               for s in SOLVERS]
    ks, days = np.sort(ours.log_moneyness.unique()), np.sort(ours.days.unique())
    dk = (ks[1] - ks[0]) / 2
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6), sharex=True, sharey=True, constrained_layout=True)
    for ax, (title, d) in zip(axes.flat, panels):
        def grid(col):
            return d.pivot(index="days", columns="log_moneyness", values=col).reindex(index=days, columns=ks)
        cat = grid("outcome").where(grid("posedness") != "no_info", "no_info").values
        for i, j in np.ndindex(cat.shape):
            ax.add_patch(plt.Rectangle((ks[j] - dk, i - 0.5), 2 * dk, 1, facecolor=COLORS[cat[i, j]],
                                       edgecolor="white", hatch=HATCH[cat[i, j]], lw=0))
        ax.contour(ks, np.arange(len(days)), np.log10(grid("price").clip(lower=1e-300).values.astype(float)),
                   levels=[-8], colors="#1f1f1f", linewidths=1.2, linestyles="--")
        scored = cat[cat != "no_info"]
        ax.set_title(f"{title}\n{(scored == 'ok').sum()} of {scored.size} solved", fontsize=9)
        ax.set_xlim(ks[0] - dk, ks[-1] + dk)
        ax.set_ylim(-0.5, len(days) - 0.5)
        ax.set_yticks(range(len(days)), [str(x) for x in days])
        ax.tick_params(length=0)
    for ax in axes[1]:
        ax.set_xlabel("log-moneyness ln(K/F)")
    for ax in axes[:, 0]:
        ax.set_ylabel("days to expiry")
    fig.legend(handles=[Patch(facecolor=COLORS[k], hatch=HATCH[k], edgecolor="white", label=LABEL[k]) for k in COLORS]
               + [plt.Line2D([], [], color="#1f1f1f", ls="--", label="price = 1e-8 (outside: cheaper)")],
               loc="outside lower center", ncol=6, frameon=False, fontsize=9)
    fig.suptitle(f"Who solves what: {scheme} options, true σ = {sigma:g}")
    out = Path("results") / "figures" / "quantlib.png"
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def main():
    out = Path("results") / "quantlib"
    out.mkdir(parents=True, exist_ok=True)
    df = run()
    df.to_csv(out / "results.csv", index=False)
    s = summarize(df)
    s.to_csv(out / "summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(figure(df))


if __name__ == "__main__":
    main()
