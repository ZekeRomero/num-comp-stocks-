"""The test options: every combination of true sigma, expiry and strike, with a known answer.

scheme "call": a call at every strike. scheme "otm": the out-of-the-money option at every
strike (a put below the forward, a call above).

Each option is tagged by how much volatility information its float64 price carries:
  no_info     the price has no time value left, so no method can recover sigma (not scored)
  ill_posed   rounding the price to float64 alone moves sigma by more than 1e-8
  well_posed  everything else
"""
import math
from dataclasses import dataclass

import numpy as np

import bs

S, R = 100.0, 0.03
SIGMAS = [0.10, 0.30, 0.60]
DAYS = [1, 2, 5, 7, 14, 30, 60, 91, 182, 365, 730]
LOG_MONEYNESS = np.round(np.linspace(-1.0, 1.0, 41), 10)  # ln(K / F)
EPS = np.finfo(float).eps


@dataclass
class Contract:
    id: int
    flag: str
    K: float
    days: int
    T: float
    sigma_true: float
    log_moneyness: float
    price: float
    vega: float
    posedness: str
    S: float = S
    r: float = R


def posedness(price, time_value, vega):
    if not time_value > 0:
        return "no_info"
    attainable_err = EPS * max(price, EPS) / vega if vega > 0 else math.inf
    return "well_posed" if attainable_err <= 1e-8 else "ill_posed"


def build_grid(scheme):
    contracts = []
    for sigma in SIGMAS:
        for days in DAYS:
            T = days / 365.0
            F = S * math.exp(R * T)
            for k in LOG_MONEYNESS:
                K = F * math.exp(k)
                flag = "c" if scheme == "call" or k >= 0 else "p"
                p = bs.price(flag, S, K, T, R, sigma)
                v = bs.vega(S, K, T, R, sigma)
                tv = p - bs.intrinsic(flag, S, K, T, R)
                contracts.append(Contract(len(contracts), flag, K, days, T, sigma, float(k),
                                          p, v, posedness(p, tv, v)))
    return contracts
