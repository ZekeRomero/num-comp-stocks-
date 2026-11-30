"""Grid of test contracts with a known ("true") volatility.

GUESS: the axes and ranges below are a first pick, not something the proposal fixes.
  - spot S = 100, r = 3%, q = 0 (py_vollib's Black-Scholes IV assumes q = 0)
  - log-moneyness k = ln(K / F), F = S*exp((r-q)T), 41 points in [-1, 1]
  - time to expiry in whole days (so QuantLib's Actual/365 dates match T exactly)
  - true vols 10%, 30%, 60%
  - option type: calls everywhere by default ("call" scheme), or the out-of-the-money
    option at each strike ("otm" scheme: puts below the forward, calls above).
"""
import math
from dataclasses import dataclass, asdict

import numpy as np

import bs

S0, RATE, DIV = 100.0, 0.03, 0.0
LOG_MONEYNESS = np.round(np.linspace(-1.0, 1.0, 41), 10)
DAYS = [1, 2, 5, 7, 14, 30, 60, 91, 182, 365, 730]
SIGMAS = [0.10, 0.30, 0.60]


@dataclass
class Contract:
    id: int
    flag: str        # 'c' or 'p'
    S: float
    K: float
    days: int
    T: float
    r: float
    q: float
    sigma_true: float
    log_moneyness: float
    price: float     # price at sigma_true: this is the solvers' target
    time_value: float  # price minus the sigma->0 limit; 0 means no vol information left
    vega: float
    cond: float      # relative condition number of sigma w.r.t. price: price / (sigma * vega)
    attainable_err: float  # vol error caused by rounding the price to float64: eps * price / vega
    posedness: str   # 'well_posed', 'ill_posed' or 'no_info' (see classify_contract)

    def as_dict(self):
        return asdict(self)


EPS = np.finfo(float).eps
# GUESS: a contract is "ill_posed" when price rounding alone moves sigma by more than
# 1e-8, i.e. 100x below the 1e-6 pass mark used in run_benchmark.py.
WELL_POSED_MAX_ATTAINABLE = 1e-8


def classify_contract(time_value, attainable_err):
    """no_info: the price carries no volatility information in float64 (time value is 0,
    e.g. a deep out-of-the-money price that underflowed or a deep in-the-money price that
    equals intrinsic). ill_posed: information is there but tiny price errors swamp it."""
    if not time_value > 0:
        return "no_info"
    if not attainable_err <= WELL_POSED_MAX_ATTAINABLE:
        return "ill_posed"
    return "well_posed"


def build_grid(scheme="call", sigmas=SIGMAS, log_moneyness=LOG_MONEYNESS, days=DAYS):
    contracts = []
    for sigma in sigmas:
        for d in days:
            T = d / 365.0
            F = S0 * math.exp((RATE - DIV) * T)
            for k in log_moneyness:
                K = F * math.exp(k)
                if scheme == "call":
                    flag = "c"
                elif scheme == "otm":
                    flag = "c" if k >= 0 else "p"
                else:
                    raise ValueError(f"unknown scheme {scheme!r}")
                p = bs.price(flag, S0, K, T, RATE, sigma, DIV)
                v = bs.vega(S0, K, T, RATE, sigma, DIV)
                tv = p - bs.intrinsic(flag, S0, K, T, RATE, DIV)
                cond = p / (sigma * v) if v > 0 else math.inf
                att = EPS * max(p, EPS) / v if v > 0 else math.inf
                contracts.append(Contract(len(contracts), flag, S0, K, d, T, RATE, DIV,
                                          sigma, float(k), p, tv, v, cond, att,
                                          classify_contract(tv, att)))
    return contracts
