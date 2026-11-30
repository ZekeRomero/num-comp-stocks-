"""Check our Black-Scholes prices and vegas against QuantLib on the full test grid.

QuantLib setup: evaluation date fixed, maturity = eval date + days, Actual/365 Fixed,
flat continuously compounded r and q, AnalyticEuropeanEngine. Because grid T is
days/365, both sides use exactly the same T.
"""
import sys

import QuantLib as ql
import pandas as pd

import bs
from grid import build_grid


def ql_price_vega(c, today=ql.Date(1, 12, 2026)):
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    spot = ql.QuoteHandle(ql.SimpleQuote(c.S))
    rts = ql.YieldTermStructureHandle(ql.FlatForward(today, c.r, dc))
    qts = ql.YieldTermStructureHandle(ql.FlatForward(today, c.q, dc))
    vts = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), c.sigma_true, dc))
    proc = ql.BlackScholesMertonProcess(spot, qts, rts, vts)
    opt = ql.EuropeanOption(
        ql.PlainVanillaPayoff(ql.Option.Call if c.flag == "c" else ql.Option.Put, c.K),
        ql.EuropeanExercise(today + c.days))
    opt.setPricingEngine(ql.AnalyticEuropeanEngine(proc))
    return opt.NPV(), opt.vega()


def main(tol_abs=1e-10):
    rows = []
    for scheme in ("call", "otm"):
        for c in build_grid(scheme):
            p_ql, v_ql = ql_price_vega(c)
            v_ours = bs.vega(c.S, c.K, c.T, c.r, c.sigma_true, c.q)
            rows.append(dict(scheme=scheme, id=c.id, price=c.price, price_ql=p_ql,
                             d_price=abs(c.price - p_ql), vega=v_ours, vega_ql=v_ql,
                             d_vega=abs(v_ours - v_ql)))
    df = pd.DataFrame(rows)
    df.to_csv("results/quantlib_check.csv", index=False)
    print(f"contracts checked: {len(df)}")
    print(f"max |price - QL price| = {df.d_price.max():.3e}")
    print(f"max |vega  - QL vega | = {df.d_vega.max():.3e}")
    big = df[df.price > 1e-8]
    print(f"max relative price diff (price > 1e-8): {(big.d_price / big.price).max():.3e}")
    ok = df.d_price.max() < tol_abs
    print("PASS" if ok else f"FAIL: price differences above {tol_abs}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
