"""Validate derivlab against FinancePy -- and show how FinancePy is used.

FinancePy (Dominic O'Kane) is pure Python, so students can open its source too.
Its style: build a PRODUCT (the contract), a MARKET (curves), and a MODEL,
then ask the product for its value under that market and model.

Run:  uv run --project python pytest python/tests -v
"""
import warnings

import pytest

import derivlab as dl

fp = pytest.importorskip("financepy")
from financepy.market.curves import FlatDiscountCurve  # noqa: E402
from financepy.models.black_scholes import BlackScholes, BlackScholesTypes  # noqa: E402
from financepy.products.equity import (EquityAmericanOption,  # noqa: E402
                                       EquityAsianOption, EquityVanillaOption)
from financepy.utils import Date  # noqa: E402
from financepy.utils.global_types import OptionTypes  # noqa: E402

warnings.filterwarnings("ignore")

VALUE_DATE = Date(1, 1, 2026)


def market(r, q):
    """The 'market': a flat risk-free curve and a flat dividend curve."""
    return FlatDiscountCurve(VALUE_DATE, r), FlatDiscountCurve(VALUE_DATE, q)


CASES = [
    # S, K, days, r, sigma, q
    (100, 100, 365, 0.05, 0.20, 0.00),
    (100, 110, 182, 0.03, 0.30, 0.01),
    (50, 40, 730, 0.04, 0.25, 0.02),
]


@pytest.mark.parametrize("S,K,days,r,sigma,q", CASES)
@pytest.mark.parametrize("kind", ["call", "put"])
def test_black_scholes_vs_financepy(S, K, days, r, sigma, q, kind):
    T = days / 365.0
    opt_type = OptionTypes.EUROPEAN_CALL if kind == "call" else OptionTypes.EUROPEAN_PUT
    option = EquityVanillaOption(VALUE_DATE.add_days(days), K, opt_type)   # product
    disc, div = market(r, q)                                                # market
    model = BlackScholes(sigma)                                             # model
    args = (VALUE_DATE, S, disc, div, model)

    ours = dl.bs_greeks(S, K, T, r, sigma, q, kind)
    # FinancePy's curves add tiny numerical differences (~1e-5), hence the tolerance.
    assert dl.bs_price(S, K, T, r, sigma, q, kind) == pytest.approx(option.value(*args), abs=1e-4)
    assert ours["delta"] == pytest.approx(option.delta(*args), abs=1e-4)
    assert ours["gamma"] == pytest.approx(option.gamma(*args), abs=1e-4)
    assert ours["vega"] == pytest.approx(option.vega(*args), abs=1e-3)
    assert ours["theta"] == pytest.approx(option.theta(*args), abs=1e-3)
    assert ours["rho"] == pytest.approx(option.rho(*args), abs=1e-3)


@pytest.mark.xfail(reason="FinancePy 1.1.2 value_mc returns NaN with numpy 2.3 in our "
                          "environment -- a reminder to validate your validators", strict=False)
def test_monte_carlo_vs_financepy_mc():
    """Two independent Monte Carlo engines should agree within their error bars."""
    S, K, r, sigma, q = 100, 100, 0.05, 0.2, 0.0
    option = EquityVanillaOption(VALUE_DATE.add_days(365), K, OptionTypes.EUROPEAN_CALL)
    disc, div = market(r, q)
    theirs = option.value_mc(VALUE_DATE, S, disc, div, BlackScholes(sigma), 200_000, 1234)
    ours = dl.mc_european(S, K, 1.0, r, sigma, 200_000, seed=1234)
    assert abs(ours.price - theirs) < 4 * ours.std_error


def test_american_put_vs_financepy():
    """Early exercise: our CRR tree vs FinancePy's American engine."""
    S, K, r, sigma, q = 100, 110, 0.05, 0.3, 0.0
    option = EquityAmericanOption(VALUE_DATE.add_days(365), K, OptionTypes.AMERICAN_PUT)
    disc, div = market(r, q)
    # FinancePy picks the American engine through the model type. Its CRR_TREE
    # default uses a coarser tree (~15.64); the finite-difference engine is the
    # sharper reference, and our 2000-step tree agrees with it to ~0.001.
    model = BlackScholes(sigma, BlackScholesTypes.FINITE_DIFFERENCE)
    theirs = option.value(VALUE_DATE, float(S), disc, div, model)
    ours = dl.binomial_price(S, K, 1.0, r, sigma, 2000, q, "put", american=True)
    assert ours == pytest.approx(theirs, abs=0.005)
    # and an American put is worth MORE than the European one
    assert ours > dl.bs_price(S, K, 1.0, r, sigma, q, "put")


def _asian(K, n=12):
    """12 monthly fixings: day 30, 60, ..., 360."""
    return EquityAsianOption(VALUE_DATE.add_days(30), VALUE_DATE.add_days(360), K,
                             OptionTypes.EUROPEAN_CALL, n)


def test_geometric_asian_vs_financepy():
    S, K, r, sigma = 100, 100, 0.05, 0.25
    disc, div = market(r, 0.0)
    theirs = _asian(K).value_geometric(VALUE_DATE, S, disc, div, BlackScholes(sigma), 0.0)
    assert dl.geometric_asian_call(S, K, 360 / 365, r, sigma, 12) == pytest.approx(theirs, abs=1e-4)


def test_arithmetic_asian_vs_curran_approximation():
    """Curran (1994) is a fast APPROXIMATION, not an exact price.

    Our control-variate Monte Carlo agrees with QuantLib's MC to ~0.002
    (see test_vs_quantlib.py); Curran lands a few cents away. Useful lesson:
    'reference value' does not always mean 'exact value'.
    """
    S, K, r, sigma = 100, 100, 0.05, 0.25
    disc, div = market(r, 0.0)
    curran = _asian(K).value_curran(VALUE_DATE, S, disc, div, BlackScholes(sigma), 0.0)
    ours = dl.mc_asian_call(S, K, 360 / 365, r, sigma, 200_000, 12, seed=99, control_variate=True)
    assert ours.price == pytest.approx(curran, abs=0.05)
