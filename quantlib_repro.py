"""Three reproducible QuantLib implied-volatility failures, using QuantLib only.

Each case prices a European option with a known volatility using QuantLib's blackFormula,
then asks a QuantLib solver to recover it. The prices are tiny but positive, and plain
bisection on the same blackFormula recovers the volatility every time.

Why tiny prices are hard: the price is almost flat in sigma (vega is tiny), so a small
absolute error in the price becomes a large error in sigma.

  1. blackFormulaImpliedStdDev returns sigma = 0, with no error, for prices below about 7e-29.
  2. VanillaOption.impliedVolatility(accuracy=1e-12) returns 0.284 instead of 0.30: the
     AnalyticEuropeanEngine price has about 1e-15 of absolute noise here and even goes negative.
  3. blackFormulaImpliedStdDevLiRS(accuracy=1e-12) raises "max iterations exceeded" at a
     price of 4.4e-6, where blackFormulaImpliedStdDev solves the same input.

Usage: python quantlib_repro.py
"""
import math

import QuantLib as ql

S, R = 100.0, 0.03            # spot and flat continuously compounded rate, no dividends
TODAY = ql.Date(1, 12, 2026)


def setup(days, log_moneyness, sigma, call):
    """Forward, discount, strike and the exact Black price of the test option."""
    T = days / 365.0
    fwd, disc = S * math.exp(R * T), math.exp(-R * T)
    K = fwd * math.exp(log_moneyness)
    kind = ql.Option.Call if call else ql.Option.Put
    price = ql.blackFormula(kind, K, fwd, sigma * math.sqrt(T), disc)
    return T, fwd, disc, K, kind, price


def bisect(kind, K, fwd, disc, T, price, lo=1e-4, hi=5.0):
    """Plain bisection on QuantLib's own blackFormula."""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ql.blackFormula(kind, K, fwd, mid * math.sqrt(T), disc) < price:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def case1():
    print("1. blackFormulaImpliedStdDev, 14-day call, ln(K/F) = 0.65, true sigma = 0.30")
    T, fwd, disc, K, kind, price = setup(14, 0.65, 0.30, call=True)
    got = ql.blackFormulaImpliedStdDev(kind, K, fwd, price, disc) / math.sqrt(T)
    print(f"   price          = {price:.3e}")
    print(f"   QuantLib sigma = {got:.6f}   (no error raised)")
    print(f"   bisection      = {bisect(kind, K, fwd, disc, T, price):.6f}")
    print(f"   price at QuantLib's answer = {ql.blackFormula(kind, K, fwd, got * math.sqrt(T), disc):.3e}")


def case2():
    print("2. VanillaOption.impliedVolatility(accuracy=1e-12), 14-day put, ln(K/F) = -0.45, true sigma = 0.30")
    T, fwd, disc, K, kind, price = setup(14, -0.45, 0.30, call=False)
    ql.Settings.instance().evaluationDate = TODAY
    dc = ql.Actual365Fixed()
    vol = ql.SimpleQuote(0.30)
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, 0.0, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, R, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), ql.QuoteHandle(vol), dc)))
    option = ql.EuropeanOption(ql.PlainVanillaPayoff(kind, K), ql.EuropeanExercise(TODAY + 14))
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    got = option.impliedVolatility(price, process, 1e-12, 100)
    print(f"   price          = {price:.3e}")
    print(f"   QuantLib sigma = {got:.6f}   (no error raised)")
    print(f"   bisection      = {bisect(kind, K, fwd, disc, T, price):.6f}")
    for s in (0.2838, 0.29, 0.30):
        vol.setValue(s)
        exact = ql.blackFormula(kind, K, fwd, s * math.sqrt(T), disc)
        print(f"   sigma {s:.4f}: AnalyticEuropeanEngine NPV = {option.NPV():+.3e},  blackFormula = {exact:.3e}")


def case3():
    print("3. blackFormulaImpliedStdDevLiRS(accuracy=1e-12), 2-year put, ln(K/F) = -0.65, true sigma = 0.10")
    T, fwd, disc, K, kind, price = setup(730, -0.65, 0.10, call=False)
    print(f"   price          = {price:.3e}")
    try:
        got = ql.blackFormulaImpliedStdDevLiRS(kind, K, fwd, price, disc, 0.0, ql.nullDouble(), 1.0, 1e-12, 100)
        print(f"   QuantLib sigma = {got / math.sqrt(T):.6f}")
    except RuntimeError as e:
        print(f"   QuantLib LiRS raised: {str(e).strip().splitlines()[-1]}")
    sd = ql.blackFormulaImpliedStdDev(kind, K, fwd, price, disc, 0.0, ql.nullDouble(), 1e-12, 100)
    print(f"   blackFormulaImpliedStdDev, same input: sigma = {sd / math.sqrt(T):.6f}")


if __name__ == "__main__":
    print(f"QuantLib {ql.__version__}\n")
    case1()
    print()
    case2()
    print()
    case3()
