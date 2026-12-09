"""Validate derivlab against QuantLib, the industry-standard open-source library.

Run:  uv run --project python pytest python/tests
"""
import math

import numpy as np
import pytest

import derivlab as dl

ql = pytest.importorskip("QuantLib")

CASES = [
    # S, K, T, r, sigma, q
    (100, 100, 1.0, 0.05, 0.20, 0.00),
    (100, 110, 0.5, 0.03, 0.30, 0.01),
    (50, 40, 2.0, 0.04, 0.25, 0.02),
    (120, 100, 0.25, 0.01, 0.15, 0.00),
]


def ql_european(S, K, T, r, sigma, q, kind):
    opt_type = ql.Option.Call if kind == "call" else ql.Option.Put
    today = ql.Date(1, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    expiry = today + ql.Period(int(round(T * 365)), ql.Days)
    T_ql = dc.yearFraction(today, expiry)
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, q, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), sigma, dc)),
    )
    option = ql.VanillaOption(ql.PlainVanillaPayoff(opt_type, K), ql.EuropeanExercise(expiry))
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    return option, T_ql


@pytest.mark.parametrize("S,K,T,r,sigma,q", CASES)
@pytest.mark.parametrize("kind", ["call", "put"])
def test_black_scholes_price_and_greeks(S, K, T, r, sigma, q, kind):
    option, T_ql = ql_european(S, K, T, r, sigma, q, kind)
    assert dl.bs_price(S, K, T_ql, r, sigma, q, kind) == pytest.approx(option.NPV(), abs=1e-10)
    g = dl.bs_greeks(S, K, T_ql, r, sigma, q, kind)
    assert g["delta"] == pytest.approx(option.delta(), abs=1e-10)
    assert g["gamma"] == pytest.approx(option.gamma(), abs=1e-10)
    assert g["vega"] == pytest.approx(option.vega(), abs=1e-8)
    assert g["rho"] == pytest.approx(option.rho(), abs=1e-8)
    assert g["theta"] == pytest.approx(option.theta(), abs=1e-8)


def test_put_call_parity():
    S, K, T, r, sigma, q = 100, 95, 0.75, 0.04, 0.22, 0.01
    c = dl.bs_price(S, K, T, r, sigma, q, "call")
    p = dl.bs_price(S, K, T, r, sigma, q, "put")
    assert c - p == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-12)


@pytest.mark.parametrize("american", [False, True])
def test_binomial_vs_quantlib(american):
    S, K, T, r, sigma, q, n = 100, 105, 1.0, 0.05, 0.25, 0.0, 500
    today = ql.Date(1, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    expiry = today + 365
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, q, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), sigma, dc)),
    )
    exercise = ql.AmericanExercise(today, expiry) if american else ql.EuropeanExercise(expiry)
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Put, K), exercise)
    option.setPricingEngine(ql.BinomialVanillaEngine(process, "crr", n))
    ours = dl.binomial_price(S, K, T, r, sigma, n, q, "put", american)
    # QuantLib's "crr" tree uses a linearised up-probability
    #   p = 1/2 + (r - q - sigma^2/2) dt / (2 sigma sqrt(dt))
    # while derivlab uses the textbook exact one, p = (e^{(r-q)dt} - d)/(u - d).
    # Both converge to the same limit; at 500 steps they agree to ~1e-4.
    assert ours == pytest.approx(option.NPV(), abs=5e-4)


def test_binomial_european_matches_explicit_sum():
    """Independent check: a European CRR price is a binomial-distribution expectation."""
    from math import comb
    S, K, T, r, sigma, n = 100, 105, 1.0, 0.05, 0.25, 200
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt)); d = 1 / u
    p = (math.exp(r * dt) - d) / (u - d)
    expected = math.exp(-r * T) * sum(
        comb(n, j) * p**j * (1 - p)**(n - j) * max(K - S * u**j * d**(n - j), 0.0)
        for j in range(n + 1))
    assert dl.binomial_price(S, K, T, r, sigma, n, kind="put") == pytest.approx(expected, abs=1e-10)


def test_binomial_converges_to_black_scholes():
    bs = dl.bs_price(100, 100, 1, 0.05, 0.2)
    assert dl.binomial_price(100, 100, 1, 0.05, 0.2, 2000) == pytest.approx(bs, abs=2e-3)


def test_geometric_asian_vs_quantlib():
    S, K, T, r, sigma, q, n = 100, 100, 1.0, 0.05, 0.25, 0.0, 12
    today = ql.Date(1, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, q, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), sigma, dc)),
    )
    fixings = [today + 30 * (i + 1) for i in range(n)]  # exactly equal spacing
    expiry = fixings[-1]
    T_ql = dc.yearFraction(today, expiry)
    option = ql.DiscreteAveragingAsianOption(
        ql.Average.Geometric, 1.0, 0, fixings,
        ql.PlainVanillaPayoff(ql.Option.Call, K), ql.EuropeanExercise(expiry))
    option.setPricingEngine(ql.AnalyticDiscreteGeometricAveragePriceAsianEngine(process))
    assert dl.geometric_asian_call(S, K, T_ql, r, sigma, n, q) == pytest.approx(option.NPV(), abs=1e-10)


def test_monte_carlo_within_confidence_interval():
    bs = dl.bs_price(100, 100, 1, 0.05, 0.2)
    res = dl.mc_european(100, 100, 1, 0.05, 0.2, 200_000, seed=42)
    assert abs(res.price - bs) < 4 * res.std_error


def test_variance_reduction_shrinks_error():
    plain = dl.mc_european(100, 100, 1, 0.05, 0.2, 100_000, seed=1)
    anti = dl.mc_european(100, 100, 1, 0.05, 0.2, 100_000, seed=1, antithetic=True)
    cv = dl.mc_european(100, 100, 1, 0.05, 0.2, 100_000, seed=1, control_variate=True)
    assert anti.std_error < plain.std_error
    assert cv.std_error < 0.5 * plain.std_error


def test_asian_control_variate():
    plain = dl.mc_asian_call(100, 100, 1, 0.05, 0.25, 50_000, seed=7)
    cv = dl.mc_asian_call(100, 100, 1, 0.05, 0.25, 50_000, seed=7, control_variate=True)
    assert cv.std_error < 0.2 * plain.std_error
    assert abs(cv.price - plain.price) < 4 * plain.std_error


def test_brownian_variance_scales_with_time():
    t, W = dl.brownian_paths(2.0, 50, 100_000, seed=3)
    assert np.var(W[:, -1]) == pytest.approx(2.0, rel=0.02)
    assert np.var(W[:, 25]) == pytest.approx(1.0, rel=0.02)


def test_gbm_mean():
    _, S = dl.gbm_paths(100, 0.08, 0.3, 1.0, 1, 400_000, seed=5)
    assert S[:, -1].mean() == pytest.approx(100 * math.exp(0.08), rel=0.005)


def test_log_returns_roundtrip():
    p = np.array([100, 101, 99.5, 102, 103.3])
    assert np.allclose(dl.prices_from_log_returns(100, dl.log_returns(p)), p)


def test_bump_delta_matches_analytic():
    delta = dl.bump_greek(dl.mc_european, "S0", 0.5, S0=100, K=100, T=1, r=0.05,
                          sigma=0.2, n_paths=200_000, seed=11)
    assert delta == pytest.approx(dl.bs_greeks(100, 100, 1, 0.05, 0.2)["delta"], abs=0.01)


def test_arithmetic_asian_vs_quantlib_mc():
    """No closed form exists: compare two Monte Carlo engines within their error bars."""
    S, K, r, sigma = 100, 100, 0.05, 0.25
    today = ql.Date(1, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), sigma, dc)),
    )
    fixings = [today + 30 * (i + 1) for i in range(12)]
    option = ql.DiscreteAveragingAsianOption(
        ql.Average.Arithmetic, 0.0, 0, fixings,
        ql.PlainVanillaPayoff(ql.Option.Call, K), ql.EuropeanExercise(fixings[-1]))
    option.setPricingEngine(ql.MCDiscreteArithmeticAPEngine(
        process, "pseudorandom", requiredSamples=200_000, seed=42, controlVariate=True))
    ours = dl.mc_asian_call(S, K, 360 / 365, r, sigma, 200_000, 12, seed=42, control_variate=True)
    combined_se = (ours.std_error**2 + option.errorEstimate()**2) ** 0.5
    assert abs(ours.price - option.NPV()) < 4 * combined_se
