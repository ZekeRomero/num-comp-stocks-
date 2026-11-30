"""Run every method on every contract and write results.csv and summary.csv.

Outcome per (method, contract):
  ok            converged and |sigma_hat - sigma_true| <= ACC_TOL
  inaccurate    the method says it converged but the error is above ACC_TOL
  not_converged the method returned but says it did not converge
  exception     the method raised (e.g. no sign change in the bracket, price below intrinsic)

Contracts are also tagged by posedness (see grid.py). The headline ok_% is over every
contract that carries volatility information (well-posed and ill-posed); no_info
contracts are excluded because no method can solve them. The split by posedness is
kept to explain failures with conditioning.

GUESS: ACC_TOL = 1e-6 absolute vol error (0.0001 vol points) as the pass mark.

Usage: python run_benchmark.py [--scheme call|otm] [--out results/]
"""
import argparse
import math
from pathlib import Path

import pandas as pd

import bs
from grid import build_grid
from methods import METHODS, solve

ACC_TOL = 1e-6


def classify(row):
    if row["exception"]:
        return "exception"
    if not row["converged"]:
        return "not_converged"
    if not (row["abs_err"] <= ACC_TOL):
        return "inaccurate"
    return "ok"


def run(scheme="call"):
    rows = []
    for c in build_grid(scheme):
        for name in METHODS:
            res = solve(name, c)
            abs_err = abs(res.sigma - c.sigma_true) if math.isfinite(res.sigma) else math.nan
            resid = (abs(bs.price(c.flag, c.S, c.K, c.T, c.r, res.sigma, c.q) - c.price)
                     if math.isfinite(res.sigma) else math.nan)
            row = dict(scheme=scheme, method=name, contract_id=c.id, flag=c.flag,
                       sigma_true=c.sigma_true, days=c.days, log_moneyness=c.log_moneyness,
                       K=c.K, price=c.price, time_value=c.time_value, vega=c.vega, cond=c.cond,
                       attainable_err=c.attainable_err, posedness=c.posedness,
                       sigma_hat=res.sigma, abs_err=abs_err, price_resid=resid,
                       converged=res.converged, price_evals=res.price_evals,
                       vega_evals=res.vega_evals, exception=res.error, seconds=res.seconds)
            row["outcome"] = classify(row)
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df):
    g = df.groupby(["scheme", "method", "sigma_true"])
    def one(d):
        w = d[d.posedness != "no_info"]
        well = d[d.posedness == "well_posed"]
        ill = d[d.posedness == "ill_posed"]
        return pd.Series({
            "scored": len(w),
            "ok_%": 100 * (w.outcome == "ok").mean(),
            "inaccurate": int((w.outcome == "inaccurate").sum()),
            "not_converged": int((w.outcome == "not_converged").sum()),
            "exception": int((w.outcome == "exception").sum()),
            "median_evals_ok": w.loc[w.outcome == "ok", "price_evals"].median(),
            "max_err_ok": w.loc[w.outcome == "ok", "abs_err"].max(),
            "median_us": 1e6 * w.seconds.median(),
            "well_ok_%": 100 * (well.outcome == "ok").mean(),
            "ill_posed": len(ill),
            "ill_ok_%": 100 * (ill.outcome == "ok").mean() if len(ill) else float("nan"),
            "no_info": int((d.posedness == "no_info").sum()),
        })
    out = g.apply(one, include_groups=False)
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="call", choices=["call", "otm"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out) / a.scheme
    out.mkdir(parents=True, exist_ok=True)
    df = run(a.scheme)
    df.to_csv(out / "results.csv", index=False)
    s = summarize(df)
    s.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(s.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
