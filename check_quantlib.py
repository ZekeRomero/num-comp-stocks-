"""Check our Black-Scholes prices and vegas against QuantLib's AnalyticEuropeanEngine on every option.

Usage: python check_quantlib.py
"""
import QuantLib as ql

import bs
from grid import build_grid

TODAY = ql.Date(1, 12, 2026)


def ql_price_vega(c):
    ql.Settings.instance().evaluationDate = TODAY
    dc = ql.Actual365Fixed()
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(c.S)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, 0.0, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, c.r, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), c.sigma_true, dc)))
    option = ql.EuropeanOption(
        ql.PlainVanillaPayoff(ql.Option.Call if c.flag == "c" else ql.Option.Put, c.K),
        ql.EuropeanExercise(TODAY + c.days))
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    return option.NPV(), option.vega()


def main():
    d_price = d_vega = 0.0
    n = 0
    for scheme in ("otm", "call"):
        for c in build_grid(scheme):
            p, v = ql_price_vega(c)
            d_price = max(d_price, abs(p - c.price))
            d_vega = max(d_vega, abs(v - c.vega))
            n += 1
    print(f"{n} options: max |price - QuantLib| = {d_price:.1e}, max |vega - QuantLib| = {d_vega:.1e}")
    return d_price < 1e-10


if __name__ == "__main__":
    print("PASS" if main() else "FAIL")
