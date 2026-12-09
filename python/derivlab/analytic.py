"""Modules 4-5 -- Closed-form and lattice prices.

Black-Scholes gives exact prices for European options under GBM.
The binomial (Cox-Ross-Rubinstein) tree gets the same answer by brute force
and, as the number of steps grows, converges to Black-Scholes.

Conventions used everywhere in this library:
    S     spot price           K     strike
    T     years to expiry      r     risk-free rate (continuous)
    sigma annual volatility    q     dividend yield (continuous, default 0)
    kind  "call" or "put"
"""
from __future__ import annotations

from math import erf, exp, log, pi, sqrt

import numpy as np


def norm_cdf(x):
    """Standard normal CDF, N(x). Same as Excel's NORM.S.DIST(x, TRUE)."""
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def norm_pdf(x):
    """Standard normal density. Same as Excel's NORM.S.DIST(x, FALSE)."""
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


def _check_kind(kind):
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")


def d1_d2(S, K, T, r, sigma, q=0.0):
    """The two famous Black-Scholes quantities.

    d2 is (roughly) how many standard deviations the stock must move to finish
    in the money; N(d2) is the risk-neutral probability a call pays off.
    """
    d1 = (log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    return d1, d1 - sigma * sqrt(T)


def bs_price(S, K, T, r, sigma, q=0.0, kind="call"):
    """Black-Scholes-Merton price of a European option."""
    _check_kind(kind)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    if kind == "call":
        return S * exp(-q * T) * norm_cdf(d1) - K * exp(-r * T) * norm_cdf(d2)
    return K * exp(-r * T) * norm_cdf(-d2) - S * exp(-q * T) * norm_cdf(-d1)


def bs_greeks(S, K, T, r, sigma, q=0.0, kind="call"):
    """All five Greeks in one dictionary.

    delta  change in price per $1 move in S
    gamma  change in delta per $1 move in S
    vega   change in price per 1.00 (=100 vol points) change in sigma
    theta  change in price per YEAR of time passing (divide by 365 for per-day)
    rho    change in price per 1.00 (=100%) change in r
    """
    _check_kind(kind)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    disc_q, disc_r = exp(-q * T), exp(-r * T)
    gamma = disc_q * norm_pdf(d1) / (S * sigma * sqrt(T))
    vega = S * disc_q * norm_pdf(d1) * sqrt(T)
    common_theta = -S * disc_q * norm_pdf(d1) * sigma / (2.0 * sqrt(T))
    if kind == "call":
        delta = disc_q * norm_cdf(d1)
        theta = common_theta - r * K * disc_r * norm_cdf(d2) + q * S * disc_q * norm_cdf(d1)
        rho = K * T * disc_r * norm_cdf(d2)
    else:
        delta = -disc_q * norm_cdf(-d1)
        theta = common_theta + r * K * disc_r * norm_cdf(-d2) - q * S * disc_q * norm_cdf(-d1)
        rho = -K * T * disc_r * norm_cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def binomial_price(S, K, T, r, sigma, n_steps, q=0.0, kind="call", american=False):
    """Cox-Ross-Rubinstein binomial tree.

    Each step the stock goes up by u = exp(sigma sqrt(dt)) or down by d = 1/u.
    The risk-neutral up-probability p is chosen so the stock earns r on average.
    Work backward from expiry, discounting the expected value at each node.
    With american=True we also check early exercise at every node.
    """
    _check_kind(kind)
    dt = T / n_steps
    u = exp(sigma * sqrt(dt))
    d = 1.0 / u
    p = (exp((r - q) * dt) - d) / (u - d)
    disc = exp(-r * dt)

    j = np.arange(n_steps + 1)
    ST = S * u**j * d ** (n_steps - j)
    payoff = np.maximum(ST - K, 0.0) if kind == "call" else np.maximum(K - ST, 0.0)
    V = payoff
    for step in range(n_steps - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        if american:
            j = np.arange(step + 1)
            S_node = S * u**j * d ** (step - j)
            exercise = S_node - K if kind == "call" else K - S_node
            V = np.maximum(V, exercise)
    return float(V[0])


def geometric_asian_call(S, K, T, r, sigma, n_fix, q=0.0):
    """Closed-form price of a discretely monitored GEOMETRIC-average Asian call.

    The geometric average of lognormals is lognormal, so Black-Scholes applies
    with adjusted drift and volatility. Used in Module 8 as a control variate
    for the (no closed form) arithmetic Asian option.
    Fixings at T/n, 2T/n, ..., T.
    """
    n = n_fix
    sig_g = sigma * sqrt((n + 1) * (2 * n + 1) / (6.0 * n * n))
    mu_g = (r - q - 0.5 * sigma**2) * (n + 1) / (2.0 * n) + 0.5 * sig_g**2
    d1 = (log(S / K) + (mu_g + 0.5 * sig_g**2) * T) / (sig_g * sqrt(T))
    d2 = d1 - sig_g * sqrt(T)
    return exp(-r * T) * (S * exp(mu_g * T) * norm_cdf(d1) - K * norm_cdf(d2))
