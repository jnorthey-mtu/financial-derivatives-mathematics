"""Modules 2-3 -- Brownian motion and geometric Brownian motion (GBM).

Brownian motion W(t) is the limit of a random walk with tiny, fast steps.
Its two facts worth memorising:
    * W(t) - W(s) ~ Normal(0, t - s)        (variance grows with time)
    * increments over separate intervals are independent

GBM is the stock-price model behind Black-Scholes:
    dS = mu * S dt + sigma * S dW
Ito's lemma turns it into something we can simulate exactly:
    S(t) = S0 * exp((mu - sigma^2 / 2) t + sigma W(t))
The "- sigma^2/2" term is the Ito correction -- Module 3 explains where it
comes from.
"""
from __future__ import annotations

import numpy as np

from .returns import random_walk


def time_grid(T, n_steps):
    """Evenly spaced times 0, dt, 2dt, ..., T."""
    return np.linspace(0.0, T, n_steps + 1)


def brownian_paths(T, n_steps, n_paths=1, seed=None):
    """Simulate standard Brownian motion.

    Each step adds a Normal(0, dt) shock, i.e. sqrt(dt) * Z with Z ~ N(0,1).
    Returns (times, W) where W has shape (n_paths, n_steps + 1).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    dW = np.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    W = np.zeros((n_paths, n_steps + 1))
    W[:, 1:] = np.cumsum(dW, axis=1)
    return time_grid(T, n_steps), W


def scaled_random_walk(n, T, n_paths=1, seed=None):
    """Shreve's scaled random walk: W_n(t) = M(nt) / sqrt(n).

    Take n fair coin-flip steps (+1/-1) per unit of time, and shrink each step
    to 1/sqrt(n). As n grows the walk looks more and more like Brownian motion
    (the central limit theorem at work). Returns (times, W_n).
    """
    n_steps = int(round(n * T))
    walk = random_walk(n_steps, n_paths, seed=seed) / np.sqrt(n)
    return time_grid(T, n_steps), walk


def quadratic_variation(paths):
    """Sum of SQUARED increments along each path: sum (W(t_{i+1}) - W(t_i))^2.

    For Brownian motion this converges to T as the steps shrink -- the fact
    behind Ito's rule (dW)^2 = dt. For any smooth curve it converges to 0.
    """
    x = np.atleast_2d(paths)
    return np.sum(np.diff(x, axis=1) ** 2, axis=1)


def total_variation(paths):
    """Sum of ABSOLUTE increments: the 'length' of the path's ups and downs.

    For Brownian motion this grows without bound as the steps shrink: the path
    wiggles so much that it has infinite length on any interval.
    """
    x = np.atleast_2d(paths)
    return np.sum(np.abs(np.diff(x, axis=1)), axis=1)


def brownian_with_drift(mu, sigma, T, n_steps, n_paths=1, seed=None):
    """X(t) = mu t + sigma W(t): the model for a stock's LOG price change.

    Module 1's log returns are just the increments of this process.
    Returns (times, X).
    """
    t, W = brownian_paths(T, n_steps, n_paths, seed)
    return t, mu * t + sigma * W


def running_max(paths):
    """Highest value reached so far along each path (used for barriers and drawdowns)."""
    return np.maximum.accumulate(np.atleast_2d(paths), axis=1)


def _normals(rng, n_paths, n_steps, antithetic):
    """Standard normal shocks; with antithetic=True the second half mirrors the first."""
    if not antithetic:
        return rng.standard_normal((n_paths, n_steps))
    half = (n_paths + 1) // 2
    Z = rng.standard_normal((half, n_steps))
    return np.vstack([Z, -Z])[:n_paths]


def gbm_paths(S0, mu, sigma, T, n_steps, n_paths=1, seed=None, antithetic=False):
    """Exact simulation of geometric Brownian motion.

    Uses the solution from Ito's lemma, step by step:
        S(t+dt) = S(t) * exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z)
    No discretization error -- every point is exactly distributed.
    For pricing, pass mu = r (the risk-free rate): that's risk-neutral pricing.
    Returns (times, S) with S of shape (n_paths, n_steps + 1).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = _normals(rng, n_paths, n_steps, antithetic)
    log_steps = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_S = np.zeros((n_paths, n_steps + 1))
    log_S[:, 1:] = np.cumsum(log_steps, axis=1)
    return time_grid(T, n_steps), S0 * np.exp(log_S)


def gbm_euler_paths(S0, mu, sigma, T, n_steps, n_paths=1, seed=None):
    """Naive Euler scheme for GBM -- deliberately here for comparison.

        S(t+dt) = S(t) + mu S(t) dt + sigma S(t) sqrt(dt) Z

    This is what you'd write if you didn't know Ito's lemma. With big steps it
    drifts away from the exact answer; Module 3 asks students to measure how far.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    S = np.empty((n_paths, n_steps + 1))
    S[:, 0] = S0
    for i in range(n_steps):
        S[:, i + 1] = S[:, i] * (1.0 + mu * dt + sigma * np.sqrt(dt) * Z[:, i])
    return time_grid(T, n_steps), S
