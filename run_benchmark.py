"""Run every method on every option; write results/<scheme>/results.csv and summary.csv.

Outcome per (method, option): ok (|sigma_hat - sigma_true| <= 1e-6), inaccurate (claims
convergence, error too big), not_converged, or exception. Scores leave out no_info options,
which no method can solve.

Usage: python run_benchmark.py
"""
import math
from pathlib import Path

import pandas as pd

from grid import build_grid
from methods import METHODS

ACC_TOL = 1e-6
SCHEMES = ("otm", "call")


def run(scheme):
    rows = []
    for c in build_grid(scheme):
        for name, method in METHODS.items():
            try:
                sigma, converged, evals = method(c)
                exception = ""
            except Exception as e:  # e.g. no sign change in the bracket
                sigma, converged, evals, exception = math.nan, False, math.nan, f"{type(e).__name__}: {e}"
            err = abs(sigma - c.sigma_true) if math.isfinite(sigma) else math.nan
            outcome = ("exception" if exception else "not_converged" if not converged
                       else "ok" if err <= ACC_TOL else "inaccurate")
            rows.append(dict(scheme=scheme, method=name, contract_id=c.id, flag=c.flag,
                             sigma_true=c.sigma_true, days=c.days, log_moneyness=c.log_moneyness,
                             price=c.price, vega=c.vega, posedness=c.posedness, sigma_hat=sigma,
                             abs_err=err, price_evals=evals, exception=exception, outcome=outcome))
    return pd.DataFrame(rows)


def summarize(df):
    def one(d):
        w = d[d.posedness != "no_info"]
        ok = w[w.outcome == "ok"]
        return pd.Series({
            "scored": len(w),
            "ok_%": 100 * len(ok) / len(w),
            "well_ok_%": 100 * (w[w.posedness == "well_posed"].outcome == "ok").mean(),
            "ill_ok_%": 100 * (w[w.posedness == "ill_posed"].outcome == "ok").mean(),
            "inaccurate": (w.outcome == "inaccurate").sum(),
            "not_converged": (w.outcome == "not_converged").sum(),
            "exception": (w.outcome == "exception").sum(),
            "median_evals_ok": ok.price_evals.median(),
            "max_err_ok": ok.abs_err.max(),
            "no_info": (d.posedness == "no_info").sum(),
        })
    return df.groupby(["scheme", "method", "sigma_true"]).apply(one, include_groups=False).reset_index()


def main():
    for scheme in SCHEMES:
        out = Path("results") / scheme
        out.mkdir(parents=True, exist_ok=True)
        df = run(scheme)
        df.to_csv(out / "results.csv", index=False)
        summarize(df).to_csv(out / "summary.csv", index=False)
        print(f"{scheme}: wrote {out}/results.csv and summary.csv")


if __name__ == "__main__":
    main()
