"""Python and Julia must give the same answers for every deterministic calculation.

(Monte Carlo results differ path-by-path because the two languages use
different random number generators; those are checked statistically in each
language's own tests.)

Run from the repo root:  pytest tests   (needs `julia` on PATH)
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import derivlab as dl

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    (100, 100, 1.0, 0.05, 0.20, 0.00),
    (100, 110, 0.5, 0.03, 0.30, 0.01),
    (50, 40, 2.0, 0.04, 0.25, 0.02),
]

JULIA = r"""
using DerivLab, JSON3
cases = JSON3.read(ARGS[1])
out = []
for c in cases
    S, K, T, r, s, q = c
    for kind in (:call, :put)
        g = bs_greeks(S, K, T, r, s, q; kind)
        push!(out, Dict("price" => bs_price(S, K, T, r, s, q; kind),
                        "delta" => g.delta, "gamma" => g.gamma, "vega" => g.vega,
                        "theta" => g.theta, "rho" => g.rho,
                        "binom" => binomial_price(S, K, T, r, s, 200, q; kind, american=true),
                        "geo" => geometric_asian_call(S, K, T, r, s, 12, q)))
    end
end
x = [0.0, 0.3, -0.1, 0.4, 0.2, 0.5]
push!(out, Dict("qv" => quadratic_variation(x)[1], "tv" => total_variation(x)[1],
                "rmax" => vec(running_max(x))))
o = one_step_replication(100, 1.2, 0.8, 0.05, 1.0, 100; kind=:put)
tr = binomial_tree(100, 110, 1.0, 0.05, 0.3, 25; kind=:put, american=true)
push!(out, Dict("rep_delta" => o.delta, "rep_price" => o.price,
                "tree_root" => tr.option[1][1], "tree_ex" => [sum(e) for e in tr.exercise],
                "iv" => implied_vol(12.0, 100, 100, 1.0, 0.05),
                "merton" => merton_price(100, 95, 0.5, 0.03, 0.25, 0.8, -0.05, 0.2; kind=:put),
                "bgk" => bgk_barrier_shift(130, 0.2, 1 / 52; up=false)))
print(JSON3.write(out))
"""


@pytest.fixture(scope="module")
def julia_results():
    if shutil.which("julia") is None:
        pytest.skip("julia not on PATH")
    proj = ROOT / "julia" / "DerivLab"
    env = ROOT / "julia" / "crosscheck_env"
    setup = (f'using Pkg; Pkg.activate("{env}"); Pkg.develop(path="{proj}"); '
             'Pkg.add("JSON3"); Pkg.instantiate()')
    subprocess.run(["julia", "-e", setup], check=True, capture_output=True)
    res = subprocess.run(["julia", f"--project={env}", "-e", JULIA, json.dumps(CASES)],
                         check=True, capture_output=True, text=True)
    return json.loads(res.stdout)


def test_python_and_julia_agree(julia_results):
    i = 0
    for S, K, T, r, s, q in CASES:
        for kind in ("call", "put"):
            jl = julia_results[i]; i += 1
            g = dl.bs_greeks(S, K, T, r, s, q, kind)
            assert dl.bs_price(S, K, T, r, s, q, kind) == pytest.approx(jl["price"], abs=1e-12)
            for name in ("delta", "gamma", "vega", "theta", "rho"):
                assert g[name] == pytest.approx(jl[name], abs=1e-10), name
            assert dl.binomial_price(S, K, T, r, s, 200, q, kind, True) == pytest.approx(jl["binom"], abs=1e-10)
            assert dl.geometric_asian_call(S, K, T, r, s, 12, q) == pytest.approx(jl["geo"], abs=1e-12)


def test_module2_path_functions_agree(julia_results):
    import numpy as np
    x = np.array([0.0, 0.3, -0.1, 0.4, 0.2, 0.5])
    jl = julia_results[-2]
    assert dl.quadratic_variation(x)[0] == pytest.approx(jl["qv"], abs=1e-14)
    assert dl.total_variation(x)[0] == pytest.approx(jl["tv"], abs=1e-14)
    assert np.allclose(dl.running_max(x)[0], jl["rmax"])


def test_modules_3_8_deterministic_functions_agree(julia_results):
    jl = julia_results[-1]
    o = dl.one_step_replication(100, 1.2, 0.8, 0.05, 1.0, 100, kind="put")
    tr = dl.binomial_tree(100, 110, 1.0, 0.05, 0.3, 25, kind="put", american=True)
    assert o["delta"] == pytest.approx(jl["rep_delta"], abs=1e-14)
    assert o["price"] == pytest.approx(jl["rep_price"], abs=1e-12)
    assert tr["option"][0][0] == pytest.approx(jl["tree_root"], abs=1e-12)
    assert [int(e.sum()) for e in tr["exercise"]] == jl["tree_ex"]
    assert dl.implied_vol(12.0, 100, 100, 1.0, 0.05) == pytest.approx(jl["iv"], abs=1e-9)
    assert dl.merton_price(100, 95, 0.5, 0.03, 0.25, 0.8, -0.05, 0.2, kind="put") == pytest.approx(jl["merton"], abs=1e-10)
    assert dl.bgk_barrier_shift(130, 0.2, 1 / 52, up=False) == pytest.approx(jl["bgk"], abs=1e-12)
