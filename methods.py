"""The six root finders. Each takes a Contract and returns (sigma, converged, price_evals).

Every method gets the same target and the same evaluation counter; Let's Be Rational
(py_vollib) does not expose its count, so it reports nan.
Settings: bracket [1e-4, 5], Newton and the hybrid start at 0.5, tolerance 1e-12, 100 iterations.
"""
import math
import warnings

import scipy.optimize as so
from py_vollib.black_scholes.implied_volatility import implied_volatility

import bs

LO, HI, X0, XTOL, MAXITER = 1e-4, 5.0, 0.5, 1e-12, 100


class Counted:
    """price(sigma) - target and vega(sigma), counting price evaluations."""
    def __init__(self, c):
        self.c, self.n = c, 0

    def f(self, sigma):
        self.n += 1
        c = self.c
        return bs.price(c.flag, c.S, c.K, c.T, c.r, sigma) - c.price

    def fprime(self, sigma):
        c = self.c
        return bs.vega(c.S, c.K, c.T, c.r, sigma)


def bracketed(solver):
    def run(c):
        w = Counted(c)
        root, res = solver(w.f, LO, HI, xtol=XTOL, maxiter=MAXITER, full_output=True, disp=False)
        return root, res.converged, w.n
    return run


def newton(c):
    w = Counted(c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # zero vega: recorded as not converged
        root, res = so.newton(w.f, X0, fprime=w.fprime, tol=XTOL, maxiter=MAXITER,
                              full_output=True, disp=False)
    return float(root), res.converged, w.n


def newton_bisect(c):
    """Our hybrid. Price rises with sigma, so the sign of f(x) says which side of the root x
    is on and the bracket [lo, hi] shrinks every step. Take the Newton step unless it leaves
    the bracket or is not at least half the previous step (Numerical Recipes' rtsafe rule,
    which catches Newton crawling down a flat tail); then bisect instead."""
    w = Counted(c)
    lo, hi, x, dx_old = LO, HI, X0, HI - LO
    for _ in range(MAXITER):
        fx = w.f(x)
        if fx == 0.0:
            return x, True, w.n
        if fx > 0:
            hi = x
        else:
            lo = x
        v = w.fprime(x)
        x_new = x - fx / v if v > 0 else math.nan
        if not (lo < x_new < hi) or abs(x_new - x) > 0.5 * abs(dx_old):
            x_new = 0.5 * (lo + hi)
        dx_old = x_new - x
        if abs(dx_old) <= XTOL or hi - lo <= XTOL:
            return x_new, True, w.n
        x = x_new
    return x, False, w.n


def lets_be_rational(c):
    sigma = implied_volatility(c.price, c.S, c.K, c.T, c.r, c.flag)
    return float(sigma), math.isfinite(sigma) and sigma > 0, math.nan


METHODS = {
    "bisection": bracketed(so.bisect),
    "newton": newton,
    "brent": bracketed(so.brentq),
    "ridders": bracketed(so.ridder),
    "newton_bisect": newton_bisect,
    "lets_be_rational": lets_be_rational,
}
