"""Implied-volatility solvers under test, each wrapped to count formula evaluations.

Every method gets the same target price and returns a MethodResult. Evaluations are
counted by wrapping the price and vega functions, so "evals" means calls to our own
Black-Scholes formula (Newton also reports vega calls separately).

GUESSES (first-version settings, easy to change at the top of this file):
  - bracket [SIGMA_LO, SIGMA_HI] = [1e-4, 5.0] for bisection, Brent and Ridders
  - Newton starts at NEWTON_X0 = 0.5 with no safeguards (textbook Newton)
  - xtol = 1e-12 on sigma, maxiter = 100 (bisection needs ~43 steps for this bracket)
  - Let's Be Rational: py_vollib's black_scholes.implied_volatility. It does not expose
    an evaluation count, so evals is left blank for it.
"""
import math
import time
import warnings
from dataclasses import dataclass

import scipy.optimize as so

import bs

SIGMA_LO, SIGMA_HI = 1e-4, 5.0
NEWTON_X0 = 0.5
XTOL = 1e-12
MAXITER = 100


@dataclass
class MethodResult:
    sigma: float          # nan if the method returned nothing
    converged: bool       # the method's own claim
    price_evals: float    # nan if unknown
    vega_evals: float
    error: str            # exception text, '' if none
    seconds: float


class Counted:
    def __init__(self, c):
        self.c = c
        self.n_price = 0
        self.n_vega = 0

    def f(self, sigma):
        self.n_price += 1
        return bs.price(self.c.flag, self.c.S, self.c.K, self.c.T, self.c.r, sigma, self.c.q) - self.c.price

    def fprime(self, sigma):
        self.n_vega += 1
        return bs.vega(self.c.S, self.c.K, self.c.T, self.c.r, sigma, self.c.q)


def _bracketed(solver):
    def run(c):
        w = Counted(c)
        root, res = solver(w.f, SIGMA_LO, SIGMA_HI, xtol=XTOL, maxiter=MAXITER,
                           full_output=True, disp=False)
        return root, bool(res.converged), w.n_price, 0
    return run


def _newton(c):
    w = Counted(c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # zero-derivative warnings are recorded as non-convergence
        root, res = so.newton(w.f, NEWTON_X0, fprime=w.fprime, tol=XTOL, maxiter=MAXITER,
                              full_output=True, disp=False)
    return float(root), bool(res.converged), w.n_price, w.n_vega


def _newton_bisect(c):
    """Our hybrid: a Newton step, falling back to bisection when the step leaves the
    current bracket, vega is zero, or the step is not shrinking fast enough. Price is increasing in sigma, so the sign of
    f(x) tells us which side of the root x is on and the bracket shrinks every step.
    No endpoint evaluations are needed for that reason.
    DRAFT: x0 and stopping rule match textbook Newton above so the comparison is fair."""
    w = Counted(c)
    lo, hi = SIGMA_LO, SIGMA_HI
    x = min(max(NEWTON_X0, lo), hi)
    dx_old = hi - lo
    for _ in range(MAXITER):
        fx = w.f(x)
        if fx == 0.0:
            return x, True, w.n_price, w.n_vega
        if fx > 0:
            hi = x
        else:
            lo = x
        v = w.fprime(x)
        x_new = x - fx / v if v > 0 else math.nan
        # Bisect if the Newton step leaves the bracket, or (as in Numerical Recipes'
        # rtsafe) if it is not at least half the previous step: that catches Newton
        # crawling down the flat tail where vega is tiny.
        if not (lo < x_new < hi) or abs(x_new - x) > 0.5 * abs(dx_old):
            x_new = 0.5 * (lo + hi)
        dx_old = x_new - x
        if abs(x_new - x) <= XTOL or hi - lo <= XTOL:
            return x_new, True, w.n_price, w.n_vega
        x = x_new
    return x, False, w.n_price, w.n_vega


def _lets_be_rational(c):
    from py_vollib.black_scholes.implied_volatility import implied_volatility
    if c.q != 0.0:
        raise ValueError("py_vollib Black-Scholes IV assumes q = 0")
    sigma = implied_volatility(c.price, c.S, c.K, c.T, c.r, c.flag)
    ok = math.isfinite(sigma) and sigma > 0
    return float(sigma), ok, math.nan, math.nan


METHODS = {
    "bisection": _bracketed(so.bisect),
    "newton": _newton,
    "brent": _bracketed(so.brentq),
    "ridders": _bracketed(so.ridder),
    "newton_bisect": _newton_bisect,
    "lets_be_rational": _lets_be_rational,
}


def solve(name, contract):
    fn = METHODS[name]
    t0 = time.perf_counter()
    try:
        sigma, conv, npx, nv = fn(contract)
        err = ""
    except Exception as e:  # noqa: BLE001 - any failure is a data point
        sigma, conv, npx, nv, err = math.nan, False, math.nan, math.nan, f"{type(e).__name__}: {e}"
    return MethodResult(sigma, conv, npx, nv, err, time.perf_counter() - t0)
