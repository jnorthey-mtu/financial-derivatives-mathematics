"""Module 2 checks: Brownian motion properties, plus QuantLib and FinancePy path generators.

The tests double as examples of how each library simulates paths:
  QuantLib : process + random-sequence generator + GaussianPathGenerator
  FinancePy: a single function, get_paths_times(...)
"""
import math
import warnings

import numpy as np
import pytest

import derivlab as dl


def test_scaled_random_walk_variance_is_t():
    t, W = dl.scaled_random_walk(n=400, T=1.0, n_paths=50_000, seed=1)
    assert np.var(W[:, -1]) == pytest.approx(1.0, rel=0.03)
    assert np.var(W[:, 200]) == pytest.approx(0.5, rel=0.03)


def test_brownian_increments_independent():
    _, W = dl.brownian_paths(1.0, 2, 200_000, seed=2)
    a, b = W[:, 1] - W[:, 0], W[:, 2] - W[:, 1]
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.01


def test_quadratic_variation_converges_to_T():
    _, W = dl.brownian_paths(2.0, 20_000, 20, seed=3)
    qv = dl.quadratic_variation(W)
    assert qv.mean() == pytest.approx(2.0, rel=0.01)
    assert qv.std() < 0.05


def test_quadratic_variation_of_smooth_path_vanishes():
    t = dl.time_grid(1.0, 10_000)
    assert dl.quadratic_variation(np.sin(t))[0] < 1e-3


def test_total_variation_grows_like_sqrt_n():
    tv = [dl.total_variation(dl.brownian_paths(1.0, n, 200, seed=4)[1]).mean()
          for n in (100, 400, 1600)]
    assert tv[1] / tv[0] == pytest.approx(2.0, rel=0.05)   # sqrt(4) = 2
    assert tv[2] / tv[1] == pytest.approx(2.0, rel=0.05)


def test_reflection_principle():
    """P(max W on [0,T] >= m) = 2 P(W_T >= m). Fine time steps needed."""
    m, T = 1.0, 1.0
    _, W = dl.brownian_paths(T, 4000, 20_000, seed=5)
    hit = (dl.running_max(W)[:, -1] >= m).mean()
    exact = 2 * (1 - dl.norm_cdf(m / math.sqrt(T)))
    assert hit == pytest.approx(exact, abs=0.015)
    assert hit < exact      # discrete monitoring always misses some crossings


def test_brownian_with_drift_moments():
    _, X = dl.brownian_with_drift(0.1, 0.3, 2.0, 10, 200_000, seed=6)
    assert X[:, -1].mean() == pytest.approx(0.2, abs=0.005)
    assert X[:, -1].var() == pytest.approx(0.18, rel=0.02)


# ------------------------------------------------------------ QuantLib paths
def test_quantlib_gbm_paths_log_is_brownian_with_drift():
    ql = pytest.importorskip("QuantLib")
    S0, mu, sigma, T, n = 100.0, 0.05, 0.2, 1.0, 50
    process = ql.GeometricBrownianMotionProcess(S0, mu, sigma)
    uniform = ql.UniformRandomSequenceGenerator(n, ql.UniformRandomGenerator(42))
    generator = ql.GaussianPathGenerator(process, T, n, ql.GaussianRandomSequenceGenerator(uniform), False)
    paths = np.array([list(generator.next().value()) for _ in range(20_000)])
    X = np.log(paths / S0)
    # log S is Brownian motion with drift (mu - sigma^2/2) and volatility sigma
    assert X[:, -1].mean() == pytest.approx(mu - 0.5 * sigma**2, abs=0.006)
    assert X[:, -1].var() == pytest.approx(sigma**2 * T, rel=0.04)
    assert X[:, 25].var() == pytest.approx(sigma**2 * 0.5, rel=0.04)
    ours = np.log(dl.gbm_paths(S0, mu, sigma, T, n, 20_000, seed=42)[1] / S0)
    assert abs(ours[:, -1].mean() - X[:, -1].mean()) < 0.01


# ------------------------------------------------------------ FinancePy paths
def test_financepy_paths_match_derivlab_statistics():
    pytest.importorskip("financepy")
    warnings.filterwarnings("ignore")
    from financepy.models.gbm_process_simulator import get_paths_times
    S0, mu, sigma, T, n = 100.0, 0.05, 0.2, 1.0, 50
    times, paths = get_paths_times(20_000, n, T, mu, S0, sigma, 42)
    X = np.log(paths / S0)
    assert np.allclose(times, dl.time_grid(T, n))
    assert X[:, -1].mean() == pytest.approx(mu - 0.5 * sigma**2, abs=0.005)
    assert X[:, -1].var() == pytest.approx(sigma**2 * T, rel=0.04)
    # quadratic variation of log price ~ sigma^2 T for both libraries
    _, ours = dl.gbm_paths(S0, mu, sigma, T, n, 20_000, seed=42)
    assert dl.quadratic_variation(X).mean() == pytest.approx(sigma**2 * T, rel=0.03)
    assert dl.quadratic_variation(np.log(ours / S0)).mean() == pytest.approx(sigma**2 * T, rel=0.03)
