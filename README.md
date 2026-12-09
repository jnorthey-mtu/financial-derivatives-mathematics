# Mathematics of Derivatives — a mini-course for finance majors

Stochastic calculus and Monte Carlo simulation for students who are not mathematics majors. The course is taught three ways (Excel, Python, Julia) on top of a small, readable library. Every number is checked against **QuantLib** and **FinancePy**.

Supports FIN 4200 (Derivatives & Financial Engineering) and FIN 4500 (Risk Management), and forms block A of FIN 4990 (Special Topics: Analytical Methods in Finance). See [COURSE_OUTLINE.md](COURSE_OUTLINE.md).

## Textbooks

- **Main texts:** Shreve, *Stochastic Calculus for Finance I & II* (Springer Finance Textbooks)
- **Monte Carlo modules:** Glasserman, *Monte Carlo Methods in Financial Engineering* (Springer SMAP 53)
- **Gentler alternative:** Hassler, *Stochastic Processes and Calculus* (Springer Texts in Business and Economics)

Chapter readings for each module are listed in [COURSE_OUTLINE.md](COURSE_OUTLINE.md#readings-by-module).

## Layout

```
python/derivlab/        teaching library (returns, paths, analytic, montecarlo)
python/tests/           validation suite: test_vs_quantlib.py, test_vs_financepy.py
julia/DerivLab/         Julia mirror of derivlab -- same names, same answers
julia/notebook_env/     Julia environment for the notebooks (IJulia + Plots)
notebooks/python/       one notebook per module
notebooks/julia/        Julia twin of each notebook
excel/                  one Excel lab per module (intuition first)
tests/                  cross-language check: Python and Julia agree to 1e-10
```

## Design principles

1. **The code is the lesson.** Each function fits on a screen and its docstring states the formula in plain English. Students should be able to open the source code and follow it.
2. **One API, two languages.** `bs_price(S, K, T, r, sigma, q, kind)` works the same way in Python and in Julia.
3. **Trust, but verify.** Professional libraries are used as *oracles*. The tests double as worked examples of the QuantLib style (*instrument + engine*) and the FinancePy style (*product + market + model*).
4. **Every Monte Carlo number carries a standard error.**

## Setup

```bash
# Python (needs uv: https://docs.astral.sh/uv/ -- it installs Python 3.11+ for you if needed)
uv sync --project python                       # derivlab + QuantLib + FinancePy + Jupyter, from uv.lock
uv run --project python pytest python/tests    # validation suite
uv run --project python jupyter lab            # open the notebooks

# Julia (1.9+)
julia --project=julia/DerivLab -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=julia/notebook_env -e 'using Pkg; Pkg.develop(path="julia/DerivLab"); Pkg.instantiate(); using IJulia; installkernel("Julia", "--project=@.")'

# Cross-language parity (needs julia on PATH)
uv run --project python pytest tests
```

## Validation status (v0.1.0)

| Check | Reference | Tolerance |
|---|---|---|
| Black–Scholes price + 5 Greeks, calls and puts | QuantLib analytic engine | 1e-8 |
| Black–Scholes price + 5 Greeks | FinancePy | 1e-4 (curve rounding) |
| CRR binomial, European & American | QuantLib binomial engine | 5e-4 (different up-probability convention, documented in test) |
| CRR binomial | explicit binomial-sum formula | 1e-10 |
| American put | FinancePy finite-difference engine | 5e-3 |
| Geometric Asian (closed form) | QuantLib, FinancePy | 1e-10 / 1e-4 |
| Arithmetic Asian (MC + control variate) | QuantLib MC engine | 4 combined std errors |
| Python ↔ Julia, all deterministic functions | each other | 1e-10 |

**Known issue:** in our environment (numpy 2.3), FinancePy 1.1.2's `value_mc` returns NaN. That test is marked `xfail` and kept as a classroom example of why you should check the tools you use to check your work.

## License

Written on the author's own time and shared freely, including for continued use at Michigan Technological University and anywhere else.

- **Code** (`python/`, `julia/`, `tests/`, and code cells in the notebooks): [MIT License](LICENSE)
- **Course content** (notebook text and exercises, Excel labs, course outline): [CC BY 4.0](LICENSE-content)

Optional dependencies keep their own licenses. QuantLib uses a BSD-style license. FinancePy is GPL-3.0, so it is used only in the optional validation tests and is never imported by `derivlab`. Keep it that way so the core library stays MIT-licensed.
