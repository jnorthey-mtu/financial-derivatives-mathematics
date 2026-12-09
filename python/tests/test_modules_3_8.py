"""Checks for Modules 3-8, against theory and against QuantLib.

QuantLib engines demonstrated here:
  AnalyticEuropeanEngine + impliedVolatility   (Module 5)
  AnalyticBarrierEngine                        (Module 8, barrier options)
  BatesEngine with vol-of-vol ~ 0 = Merton     (Module 8, jumps)
  AnalyticHestonEngine                         (Module 8, stochastic volatility)
  BinomialVanillaEngine (American)             (Module 8, Longstaff-Schwartz check)
"""
import math

import numpy as np
import pytest

import derivlab as dl

ql = pytest.importorskip("QuantLib")

S, K, T, r, q, SIG = 100.0, 100.0, 1.0, 0.05, 0.0, 0.2


@pytest.fixture(scope="module")
def mkt():
    today = ql.Date(1, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    spot = ql.QuoteHandle(ql.SimpleQuote(S))
    rts = ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    qts = ql.YieldTermStructureHandle(ql.FlatForward(today, q, dc))
    vts = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), SIG, dc))
    return {"today": today, "spot": spot, "rts": rts, "qts": qts,
            "bs": ql.BlackScholesMertonProcess(spot, qts, rts, vts),
            "ex": ql.EuropeanExercise(today + 365)}


# ------------------------------------------------------------- Module 3
def test_ito_vs_stratonovich():
    _, W = dl.brownian_paths(1.0, 20_000, 200, seed=1)
    ito, strat, wt = dl.ito_sum(W), dl.stratonovich_sum(W), W[:, -1]
    assert np.abs(ito - (0.5 * wt**2 - 0.5)).max() < 0.05      # Ito: extra -T/2
    assert np.abs(strat - 0.5 * wt**2).max() < 1e-10            # ordinary calculus


def test_euler_vs_exact_weak_error():
    exact = dl.gbm_paths(100, 0.1, 0.4, 1.0, 1, 400_000, seed=2)[1][:, -1].mean()
    euler = dl.gbm_euler_paths(100, 0.1, 0.4, 1.0, 4, 400_000, seed=2)[1][:, -1].mean()
    assert exact == pytest.approx(100 * math.exp(0.1), rel=0.003)
    assert euler == pytest.approx(100 * math.exp(0.1), rel=0.01)   # mean is fine...
    e_paths = dl.gbm_euler_paths(100, 0.1, 0.8, 1.0, 2, 200_000, seed=3)[1][:, -1]
    assert (e_paths < 0).any()                                     # ...but Euler can go negative


# ------------------------------------------------------------- Module 4
def test_one_step_replication_equals_risk_neutral():
    out = dl.one_step_replication(100, 1.2, 0.8, 0.05, 1.0, 100)
    assert out["price"] == pytest.approx(out["risk_neutral_price"], abs=1e-12)
    assert out["delta"] == pytest.approx(0.5)


def test_binomial_tree_matches_pricer():
    tree = dl.binomial_tree(100, 110, 1.0, 0.05, 0.3, 50, kind="put", american=True)
    assert tree["option"][0][0] == pytest.approx(
        dl.binomial_price(100, 110, 1.0, 0.05, 0.3, 50, kind="put", american=True), abs=1e-12)
    assert any(e.any() for e in tree["exercise"][:-1])     # some early exercise happens


# ------------------------------------------------------------- Module 5
def test_implied_vol_vs_quantlib(mkt):
    price = dl.bs_price(S, K, T, r, 0.27)
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, K), mkt["ex"])
    option.setPricingEngine(ql.AnalyticEuropeanEngine(mkt["bs"]))
    assert dl.implied_vol(price, S, K, T, r) == pytest.approx(0.27, abs=1e-8)
    assert option.impliedVolatility(price, mkt["bs"]) == pytest.approx(0.27, abs=1e-4)


def test_delta_hedge_error_halves_with_4x_rebalancing():
    weekly = dl.delta_hedge_pnl(S, K, T, r, SIG, 0.10, 52, 20_000, seed=5)
    daily4 = dl.delta_hedge_pnl(S, K, T, r, SIG, 0.10, 208, 20_000, seed=5)
    assert abs(weekly.mean()) < 0.05
    assert daily4.std() / weekly.std() == pytest.approx(0.5, abs=0.06)


def test_hedging_with_wrong_vol_loses_money():
    pnl = dl.delta_hedge_pnl(S, K, T, r, 0.30, 0.05, 100, 20_000, sigma_hedge=0.20, seed=6)
    assert pnl.mean() < -2.0     # sold the option too cheap: lose about the vega x vol gap


# ------------------------------------------------------------- Module 6
def test_var_es_normal():
    rng = np.random.default_rng(7)
    pnl = rng.standard_normal(1_000_000)
    out = dl.var_es(pnl, 0.99)
    assert out["VaR"] == pytest.approx(2.326, abs=0.01)
    assert out["ES"] == pytest.approx(2.665, abs=0.01)


# ------------------------------------------------------------- Module 8
def test_barrier_mc_vs_quantlib_with_bgk(mkt):
    B = 130.0
    def ql_price(barrier):
        opt = ql.BarrierOption(ql.Barrier.UpOut, barrier, 0.0,
                               ql.PlainVanillaPayoff(ql.Option.Call, K), mkt["ex"])
        opt.setPricingEngine(ql.AnalyticBarrierEngine(mkt["bs"]))
        return opt.NPV()
    weekly = dl.mc_price(dl.up_and_out_call_payoff(K, B), S, T, r, SIG, 400_000, n_steps=52, seed=3)
    continuous, shifted = ql_price(B), ql_price(dl.bgk_barrier_shift(B, SIG, 1 / 52))
    assert weekly.price > continuous + 0.3                # weekly checks miss crossings
    assert weekly.price == pytest.approx(shifted, abs=0.06)   # BGK shift fixes most of it


def test_merton_vs_quantlib_bates(mkt):
    lam, mj, sj = 1.0, -0.1, 0.15
    bates = ql.BatesProcess(mkt["rts"], mkt["qts"], mkt["spot"], SIG**2, 1.0, SIG**2, 1e-4, 0.0,
                            lam, mj, sj)       # vol-of-vol ~ 0  =>  Merton jump-diffusion
    opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, K), mkt["ex"])
    opt.setPricingEngine(ql.BatesEngine(ql.BatesModel(bates)))
    assert dl.merton_price(S, K, T, r, SIG, lam, mj, sj) == pytest.approx(opt.NPV(), abs=1e-6)
    _, P = dl.merton_jump_paths(S, r, SIG, lam, mj, sj, T, 1, 400_000, seed=1)
    pay = math.exp(-r * T) * np.maximum(P[:, -1] - K, 0.0)
    assert abs(pay.mean() - opt.NPV()) < 4 * pay.std() / math.sqrt(pay.size)


def test_heston_mc_vs_quantlib(mkt):
    v0, kappa, theta, xi, rho = 0.04, 2.0, 0.04, 0.5, -0.7
    model = ql.HestonModel(ql.HestonProcess(mkt["rts"], mkt["qts"], mkt["spot"], v0, kappa, theta, xi, rho))
    opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, K), mkt["ex"])
    opt.setPricingEngine(ql.AnalyticHestonEngine(model))
    _, P, _ = dl.heston_paths(S, v0, r, kappa, theta, xi, rho, T, 200, 100_000, seed=2)
    pay = math.exp(-r * T) * np.maximum(P[:, -1] - K, 0.0)
    assert abs(pay.mean() - opt.NPV()) < 4 * pay.std() / math.sqrt(pay.size)


def test_longstaff_schwartz_vs_binomial():
    lsm = dl.lsm_american_put(S, 110, T, r, 0.3, 50, 100_000, seed=4)
    tree = dl.binomial_price(S, 110, T, r, 0.3, 2000, kind="put", american=True)
    assert lsm.price == pytest.approx(tree, abs=0.12)
    assert lsm.price > dl.bs_price(S, 110, T, r, 0.3, kind="put") + 0.5
