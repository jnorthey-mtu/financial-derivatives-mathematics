"""Module 8 -- Beyond plain GBM: barriers, jumps, stochastic volatility, American Monte Carlo."""
from __future__ import annotations

from math import exp, lgamma, log, sqrt

import numpy as np

from .analytic import bs_price
from .montecarlo import _summarize
from .paths import gbm_paths, time_grid


# ---------------------------------------------------------------- barriers
def bgk_barrier_shift(barrier, sigma, dt, up=True):
    """Broadie-Glasserman-Kou correction for a barrier checked every dt instead of continuously.

    A discretely monitored barrier B behaves like a continuous barrier moved
    AWAY from the spot by a factor exp(0.5826 sigma sqrt(dt)).
    """
    beta = 0.5826
    return barrier * exp(beta * sigma * sqrt(dt)) if up else barrier * exp(-beta * sigma * sqrt(dt))


# ---------------------------------------------------------------- Merton jump-diffusion
def merton_jump_paths(S0, r, sigma, lam, mu_j, sigma_j, T, n_steps, n_paths=1, q=0.0, seed=None):
    """Merton (1976) jump-diffusion under the risk-neutral measure.

    Between jumps the stock follows GBM. Jumps arrive at rate `lam` per year;
    each multiplies the price by exp(Y) with Y ~ N(mu_j, sigma_j^2).
    The drift is lowered by lam * k (k = average jump size) so the stock still
    earns r on average. Simulated exactly on the grid. Returns (times, S).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    k = exp(mu_j + 0.5 * sigma_j**2) - 1.0
    drift = (r - q - lam * k - 0.5 * sigma**2) * dt
    Z = rng.standard_normal((n_paths, n_steps))
    N = rng.poisson(lam * dt, (n_paths, n_steps))
    jumps = mu_j * N + sigma_j * np.sqrt(N) * rng.standard_normal((n_paths, n_steps))
    log_S = np.zeros((n_paths, n_steps + 1))
    log_S[:, 1:] = np.cumsum(drift + sigma * sqrt(dt) * Z + jumps, axis=1)
    return time_grid(T, n_steps), S0 * np.exp(log_S)


def merton_price(S, K, T, r, sigma, lam, mu_j, sigma_j, q=0.0, kind="call", n_terms=80):
    """Merton's formula: a probability-weighted average of Black-Scholes prices,
    one for each possible number of jumps n = 0, 1, 2, ..."""
    k = exp(mu_j + 0.5 * sigma_j**2) - 1.0
    lam_p = lam * (1.0 + k)
    total = 0.0
    for n in range(n_terms):
        weight = exp(-lam_p * T + n * log(lam_p * T) - lgamma(n + 1)) if lam_p > 0 else float(n == 0)
        sig_n = sqrt(sigma**2 + n * sigma_j**2 / T)
        r_n = r - lam * k + n * log(1.0 + k) / T
        total += weight * bs_price(S, K, T, r_n, sig_n, q, kind)
    return total


# ---------------------------------------------------------------- Heston
def heston_paths(S0, v0, r, kappa, theta, xi, rho, T, n_steps, n_paths=1, q=0.0, seed=None):
    """Heston stochastic volatility, full-truncation Euler scheme.

        dS = (r - q) S dt + sqrt(v) S dW1
        dv = kappa (theta - v) dt + xi sqrt(v) dW2,     corr(dW1, dW2) = rho

    Variance mean-reverts toward theta; rho < 0 makes prices fall when vol rises
    (the 'leverage effect' that creates the volatility skew). Returns (times, S, v).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    S = np.empty((n_paths, n_steps + 1)); v = np.empty((n_paths, n_steps + 1))
    S[:, 0], v[:, 0] = S0, v0
    log_s = np.full(n_paths, log(S0))
    vt = np.full(n_paths, float(v0))
    for i in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + sqrt(1 - rho**2) * rng.standard_normal(n_paths)
        vp = np.maximum(vt, 0.0)
        log_s += (r - q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        vt = vt + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
        S[:, i + 1], v[:, i + 1] = np.exp(log_s), np.maximum(vt, 0.0)
    return time_grid(T, n_steps), S, v


# ---------------------------------------------------------------- Longstaff-Schwartz
def lsm_american_put(S0, K, T, r, sigma, n_steps, n_paths, q=0.0, degree=3, seed=None):
    """Longstaff-Schwartz (2001): price an American put by Monte Carlo.

    Walk backward through time. At each date, among paths where exercising pays,
    REGRESS the discounted future cash flow on powers of the stock price. The
    fitted value estimates 'what I get by waiting'; exercise if today's payoff
    beats it. (Regression inside a simulation -- the FIN 4990 bridge.)
    The estimate is slightly LOW because the exercise rule is not perfect.
    """
    dt = T / n_steps
    disc = exp(-r * dt)
    _, S = gbm_paths(S0, r - q, sigma, T, n_steps, n_paths, seed)
    cash = np.maximum(K - S[:, -1], 0.0)
    for i in range(n_steps - 1, 0, -1):
        cash *= disc
        x = S[:, i]
        exercise = np.maximum(K - x, 0.0)
        itm = exercise > 0
        if itm.sum() > degree + 1:
            X = np.vander(x[itm] / K, degree + 1)
            beta, *_ = np.linalg.lstsq(X, cash[itm], rcond=None)
            continuation = X @ beta
            ex_now = exercise[itm] > continuation
            idx = np.where(itm)[0][ex_now]
            cash[idx] = exercise[idx]
    cash *= disc
    return _summarize(cash)
