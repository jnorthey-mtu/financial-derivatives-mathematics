"""Modules 3-6 -- Ito sums, replication, trees, implied volatility, hedging, risk measures."""
from __future__ import annotations

from math import exp, sqrt

import numpy as np

from .analytic import bs_greeks, bs_price
from .paths import gbm_paths


# ---------------------------------------------------------------- Module 3
def ito_sum(W):
    """Left-point sum  sum W(t_i) [W(t_{i+1}) - W(t_i)]  -- the Ito integral of W dW.

    Converges to  W(T)^2 / 2 - T / 2.  The '-T/2' is quadratic variation at work.
    """
    W = np.atleast_2d(W)
    return np.sum(W[:, :-1] * np.diff(W, axis=1), axis=1)


def stratonovich_sum(W):
    """Midpoint sum  sum (W(t_i)+W(t_{i+1}))/2 * dW  -- obeys ORDINARY calculus: -> W(T)^2 / 2."""
    W = np.atleast_2d(W)
    return np.sum(0.5 * (W[:, :-1] + W[:, 1:]) * np.diff(W, axis=1), axis=1)


# ---------------------------------------------------------------- Module 4
def one_step_replication(S0, u, d, r, dt, K, kind="call"):
    """Price a one-period option by building it from stock and a bond.

    Hold `delta` shares and `bond` dollars of bond so the portfolio pays exactly
    what the option pays in BOTH the up and down states. No probabilities needed.
    Returns a dict with the replicating portfolio and the risk-neutral check.
    """
    Su, Sd = S0 * u, S0 * d
    pay = (lambda s: max(s - K, 0.0)) if kind == "call" else (lambda s: max(K - s, 0.0))
    Vu, Vd = pay(Su), pay(Sd)
    delta = (Vu - Vd) / (Su - Sd)
    bond = exp(-r * dt) * (Vu - delta * Su)
    p = (exp(r * dt) - d) / (u - d)
    return {"Su": Su, "Sd": Sd, "Vu": Vu, "Vd": Vd, "delta": delta, "bond": bond,
            "price": delta * S0 + bond, "p": p,
            "risk_neutral_price": exp(-r * dt) * (p * Vu + (1 - p) * Vd)}


def binomial_tree(S, K, T, r, sigma, n_steps, q=0.0, kind="call", american=False):
    """The whole CRR tree, for display. Node (i, j) = time step i, j up-moves.

    Returns dict with stock[i] and option[i] (arrays of length i+1),
    exercise[i] (True where early exercise is optimal), and u, d, p.
    """
    dt = T / n_steps
    u = exp(sigma * sqrt(dt))
    d = 1.0 / u
    p = (exp((r - q) * dt) - d) / (u - d)
    disc = exp(-r * dt)
    pay = (lambda s: np.maximum(s - K, 0.0)) if kind == "call" else (lambda s: np.maximum(K - s, 0.0))
    stock = [S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1)) for i in range(n_steps + 1)]
    option = [None] * (n_steps + 1)
    exercise = [None] * (n_steps + 1)
    option[n_steps] = pay(stock[n_steps])
    exercise[n_steps] = option[n_steps] > 0
    for i in range(n_steps - 1, -1, -1):
        cont = disc * (p * option[i + 1][1:] + (1 - p) * option[i + 1][:-1])
        if american:
            ex = pay(stock[i])
            exercise[i] = ex > cont
            option[i] = np.maximum(cont, ex)
        else:
            exercise[i] = np.zeros(i + 1, dtype=bool)
            option[i] = cont
    return {"stock": stock, "option": option, "exercise": exercise, "u": u, "d": d, "p": p}


# ---------------------------------------------------------------- Module 5
def implied_vol(price, S, K, T, r, q=0.0, kind="call", lo=1e-6, hi=5.0, tol=1e-10):
    """The sigma that makes Black-Scholes match a market price (bisection: slow but sure)."""
    f = lambda s: bs_price(S, K, T, r, s, q, kind) - price
    if f(lo) > 0 or f(hi) < 0:
        raise ValueError("price is outside the Black-Scholes range")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def delta_hedge_pnl(S0, K, T, r, sigma, mu, n_rebalance, n_paths, q=0.0, kind="call",
                    sigma_hedge=None, seed=None):
    """Sell one option, delta-hedge it, and report the profit at expiry.

    The stock follows real-world GBM with drift `mu` and true volatility `sigma`.
    The trader prices and hedges with `sigma_hedge` (defaults to the true sigma).
    If the model is right, the P&L is near zero and shrinks as hedging gets more
    frequent -- that is what 'the option price is the cost of replication' means.
    Returns an array of P&L values (one per path), in dollars at time T.
    """
    sh = sigma if sigma_hedge is None else sigma_hedge
    dt = T / n_rebalance
    _, S = gbm_paths(S0, mu, sigma, T, n_rebalance, n_paths, seed)
    premium = bs_price(S0, K, T, r, sh, q, kind)
    delta = np.full(n_paths, bs_greeks(S0, K, T, r, sh, q, kind)["delta"])
    cash = premium - delta * S0
    for i in range(1, n_rebalance + 1):
        cash = cash * exp(r * dt) + delta * S[:, i - 1] * (exp(q * dt) - 1.0)
        if i < n_rebalance:
            tau = T - i * dt
            new_delta = _vec_delta(S[:, i], K, tau, r, sh, q, kind)
            cash -= (new_delta - delta) * S[:, i]
            delta = new_delta
    payoff = np.maximum(S[:, -1] - K, 0.0) if kind == "call" else np.maximum(K - S[:, -1], 0.0)
    return cash + delta * S[:, -1] - payoff


def norm_cdf_vec(x):
    """N(x) for a whole array at once (uses SciPy if installed, else math.erf)."""
    try:
        from scipy.special import ndtr
        return ndtr(x)
    except ImportError:  # pragma: no cover
        from math import erf
        return 0.5 * (1.0 + np.vectorize(erf)(np.asarray(x) / sqrt(2.0)))


def _vec_delta(S, K, tau, r, sigma, q, kind):
    """Black-Scholes delta for an array of stock prices."""
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * tau) / (sigma * sqrt(tau))
    N = norm_cdf_vec(d1)
    return exp(-q * tau) * (N if kind == "call" else N - 1.0)


# ---------------------------------------------------------------- Module 6
def var_es(pnl, alpha=0.99):
    """Value-at-Risk and Expected Shortfall from simulated profits and losses.

    VaR = the loss exceeded only (1 - alpha) of the time.
    ES  = the average loss in that worst (1 - alpha) tail.
    Both are reported as positive numbers (losses).
    """
    losses = -np.asarray(pnl, dtype=float)
    var = float(np.quantile(losses, alpha))
    es = float(losses[losses >= var].mean())
    return {"VaR": var, "ES": es}
