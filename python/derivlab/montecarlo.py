"""Modules 6-8 -- Monte Carlo pricing.

The whole idea in one line:
    price = exp(-rT) * average(payoff over many simulated risk-neutral paths)

Every estimate comes with a standard error, because a Monte Carlo price is a
statistic, not a fact. Halving the error costs FOUR times as many paths --
which is why variance reduction (Module 7) matters.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, sqrt

import numpy as np

from .analytic import bs_price, geometric_asian_call
from .paths import gbm_paths


@dataclass
class MCResult:
    price: float
    std_error: float
    n_paths: int

    @property
    def ci95(self):
        """95% confidence interval: price +/- 1.96 standard errors."""
        return (self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error)

    def __repr__(self):
        lo, hi = self.ci95
        return (f"MCResult(price={self.price:.4f}, std_error={self.std_error:.4f}, "
                f"95% CI=[{lo:.4f}, {hi:.4f}], n_paths={self.n_paths})")


# ---------- payoffs: functions of a path matrix (n_paths, n_steps+1) ----------

def call_payoff(K):
    return lambda S: np.maximum(S[:, -1] - K, 0.0)


def put_payoff(K):
    return lambda S: np.maximum(K - S[:, -1], 0.0)


def asian_call_payoff(K):
    """Arithmetic average of the fixings (excluding today's price)."""
    return lambda S: np.maximum(S[:, 1:].mean(axis=1) - K, 0.0)


def up_and_out_call_payoff(K, barrier):
    """Call that dies if the price ever touches the barrier (checked at each step)."""
    return lambda S: np.where(S.max(axis=1) < barrier, np.maximum(S[:, -1] - K, 0.0), 0.0)


# ---------- the engine ----------

def _summarize(discounted):
    n = discounted.size
    if n < 2:
        raise ValueError("need at least 2 samples to estimate a standard error")
    return MCResult(float(discounted.mean()), float(discounted.std(ddof=1) / sqrt(n)), n)


def mc_price(payoff, S0, T, r, sigma, n_paths, n_steps=1, q=0.0, seed=None,
             antithetic=False):
    """Price ANY path-dependent payoff under risk-neutral GBM.

    With antithetic=True each path Z is paired with -Z; the pair's average
    payoff is one sample, so the standard error is honest.
    """
    _, S = gbm_paths(S0, r - q, sigma, T, n_steps, n_paths, seed, antithetic)
    disc_payoff = exp(-r * T) * payoff(S)
    if antithetic:
        half = n_paths // 2
        disc_payoff = 0.5 * (disc_payoff[:half] + disc_payoff[half:2 * half])
    return _summarize(disc_payoff)


def mc_european(S0, K, T, r, sigma, n_paths, q=0.0, kind="call", seed=None,
                antithetic=False, control_variate=False):
    """Monte Carlo price of a European option (one time step is exact under GBM).

    control_variate=True uses the discounted stock price, whose expected value
    we know exactly (S0 e^{-qT}), to cancel out much of the noise.
    """
    payoff = call_payoff(K) if kind == "call" else put_payoff(K)
    if not control_variate:
        return mc_price(payoff, S0, T, r, sigma, n_paths, 1, q, seed, antithetic)

    _, S = gbm_paths(S0, r - q, sigma, T, 1, n_paths, seed, antithetic)
    Y = exp(-r * T) * payoff(S)          # what we want
    X = exp(-r * T) * S[:, -1]           # what we already know the mean of
    if antithetic:                       # each (Z, -Z) pair is one sample
        h = n_paths // 2
        Y, X = 0.5 * (Y[:h] + Y[h:2 * h]), 0.5 * (X[:h] + X[h:2 * h])
    EX = S0 * exp(-q * T)
    return _control_variate(Y, X, EX)


def _control_variate(Y, X, EX):
    """Y_cv = Y - b (X - E[X]) with the best b = Cov(X,Y)/Var(X)."""
    b = np.cov(X, Y, ddof=1)[0, 1] / np.var(X, ddof=1)
    return _summarize(Y - b * (X - EX))


def mc_asian_call(S0, K, T, r, sigma, n_paths, n_fix=12, q=0.0, seed=None,
                  control_variate=False):
    """Arithmetic-average Asian call; optional geometric-Asian control variate."""
    _, S = gbm_paths(S0, r - q, sigma, T, n_fix, n_paths, seed)
    Y = exp(-r * T) * np.maximum(S[:, 1:].mean(axis=1) - K, 0.0)
    if not control_variate:
        return _summarize(Y)
    geo_avg = np.exp(np.log(S[:, 1:]).mean(axis=1))
    X = exp(-r * T) * np.maximum(geo_avg - K, 0.0)
    return _control_variate(Y, X, geometric_asian_call(S0, K, T, r, sigma, n_fix, q))


def bump_greek(pricer, param, h, **kwargs):
    """Central-difference Greek: (V(x+h) - V(x-h)) / 2h.

    Pass a seed in kwargs so both bumps use the SAME random numbers
    ("common random numbers") -- otherwise the noise swamps the answer.
    """
    up, dn = dict(kwargs), dict(kwargs)
    up[param] += h
    dn[param] -= h
    v_up, v_dn = pricer(**up), pricer(**dn)
    v_up = v_up.price if isinstance(v_up, MCResult) else v_up
    v_dn = v_dn.price if isinstance(v_dn, MCResult) else v_dn
    return (v_up - v_dn) / (2.0 * h)


__all__ = [
    "MCResult", "mc_price", "mc_european", "mc_asian_call", "bump_greek",
    "call_payoff", "put_payoff", "asian_call_payoff", "up_and_out_call_payoff",
]
