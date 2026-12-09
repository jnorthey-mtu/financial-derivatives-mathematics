"""Python and Julia must give the same answers for every deterministic calculation.

(Monte Carlo results differ path-by-path because the two languages use
different random number generators; those are checked statistically in each
language's own tests.)

Run from the repo root:  uv run --project python pytest tests   (needs `julia` on PATH)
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
