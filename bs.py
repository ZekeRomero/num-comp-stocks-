"""Black-Scholes price and vega for a European option, no dividends."""
import math

from scipy.special import ndtr  # normal CDF, accurate in the tails

SQRT_2PI = math.sqrt(2.0 * math.pi)


def intrinsic(flag, S, K, T, r):
    """The sigma -> 0 limit of the price."""
    d = S - K * math.exp(-r * T)
    return max(d, 0.0) if flag == "c" else max(-d, 0.0)


def price(flag, S, K, T, r, sigma):
    """flag is 'c' or 'p'. sigma <= 0 gives the intrinsic value, so a solver that steps
    below zero gets a finite number instead of a crash."""
    if sigma <= 0.0:
        return intrinsic(flag, S, K, T, r)
    sd = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / sd
    d2 = d1 - sd
    if flag == "c":
        return S * ndtr(d1) - K * math.exp(-r * T) * ndtr(d2)
    return K * math.exp(-r * T) * ndtr(-d2) - S * ndtr(-d1)


def vega(S, K, T, r, sigma):
    """d price / d sigma, the same for calls and puts."""
    if sigma <= 0.0:
        return 0.0
    sd = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / sd
    return S * (math.exp(-0.5 * d1 * d1) / SQRT_2PI) * math.sqrt(T)
