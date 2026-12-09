"""Module 1 -- Randomness and returns.

Prices are what we see; returns are what we model. These helpers turn a
price series into returns and back again, and build the simplest random
process there is: a coin-flip random walk.
"""
from __future__ import annotations

import numpy as np


def simple_returns(prices):
    """Percentage change from one price to the next: (P_t - P_{t-1}) / P_{t-1}."""
    p = np.asarray(prices, dtype=float)
    return p[1:] / p[:-1] - 1.0


def log_returns(prices):
    """Continuously compounded returns: ln(P_t / P_{t-1}).

    Why bother? Log returns ADD over time:  ln(P_T/P_0) = sum of daily log returns.
    That one property is what makes the rest of the course work.
    """
    p = np.asarray(prices, dtype=float)
    return np.log(p[1:] / p[:-1])


def prices_from_log_returns(p0, log_rets):
    """Rebuild a price path from a starting price and a series of log returns."""
    return p0 * np.exp(np.concatenate([[0.0], np.cumsum(log_rets)]))


def annualize_vol(daily_returns, periods_per_year=252):
    """Scale a daily standard deviation to an annual one: sigma_daily * sqrt(252).

    Risk grows with the SQUARE ROOT of time, not with time itself.
    """
    return float(np.std(daily_returns, ddof=1) * np.sqrt(periods_per_year))


def random_walk(n_steps, n_paths=1, step=1.0, p_up=0.5, seed=None):
    """Coin-flip random walk.

    Each step moves +step with probability p_up, otherwise -step.
    Returns an array of shape (n_paths, n_steps + 1) starting at 0.
    """
    rng = np.random.default_rng(seed)
    flips = np.where(rng.random((n_paths, n_steps)) < p_up, step, -step)
    walk = np.zeros((n_paths, n_steps + 1))
    walk[:, 1:] = np.cumsum(flips, axis=1)
    return walk
