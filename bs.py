#Black-Scholes pricer 

import math
from scipy.special import ndtr

SQRT_2PI = math.sqrt(2.0 * math.pi)


def _npdf(x):
    return math.exp(-0.5 * x * x) / SQRT_2PI


def intrinsic(flag, S, K, T, r, q=0.0):
    #Discounted forward intrinsic value: the sigma -> 0 limit of the price
    fwd_diff = S * math.exp(-q * T) - K * math.exp(-r * T)
    return max(fwd_diff, 0.0) if flag == "c" else max(-fwd_diff, 0.0)


def price(flag, S, K, T, r, sigma, q=0.0):
    
    if sigma <= 0.0:
        return intrinsic(flag, S, K, T, r, q)
    sd = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sd
    d2 = d1 - sd
    df_q, df_r = math.exp(-q * T), math.exp(-r * T)
    if flag == "c":
        return S * df_q * ndtr(d1) - K * df_r * ndtr(d2)
    return K * df_r * ndtr(-d2) - S * df_q * ndtr(-d1)


def vega(S, K, T, r, sigma, q=0.0):
    
    if sigma <= 0.0:
        return 0.0
    sd = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sd
    return S * math.exp(-q * T) * _npdf(d1) * math.sqrt(T)
