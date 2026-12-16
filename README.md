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
python/derivlab/        teaching library: returns, paths, analytic, montecarlo, hedging, models
python/tests/           validation suite: test_vs_quantlib.py, test_vs_financepy.py,
                        test_brownian.py, test_modules_3_8.py
julia/DerivLab/         Julia mirror of derivlab -- same names, same answers
julia/notebook_env/     Julia environment for the notebooks (IJulia + Plots)
notebooks/python/       one notebook per module (01-08), each ending with a QuantLib/FinancePy check
notebooks/julia/        Julia twin of each notebook
notebooks/fin4200/      class companions for FIN 4200, by Hull chapter (Python only)
excel/                  one Excel lab per module (intuition first; formulas only, no macros)
tests/                  cross-language check: Python and Julia agree to 1e-10
```

## Design principles

1. **The code is the lesson.** Each function fits on a screen and its docstring states the formula in plain English. Students should be able to open the source code and follow it.
2. **One API, two languages.** `bs_price(S, K, T, r, sigma, q, kind)` works the same way in Python and in Julia.
3. **Trust, but verify.** Professional libraries are used as *oracles*. The tests double as worked examples of the QuantLib style (*instrument + engine*) and the FinancePy style (*product + market + model*).
4. **Every Monte Carlo number carries a standard error.**

## Modules

| # | Notebook / Excel lab | Topic |
|---|---|---|
| 1 | `01_randomness_and_returns` | log returns, √t scaling, a first Monte Carlo price |
| 2 | `02_brownian_motion` | random walk → Brownian motion, quadratic variation, reflection principle |
| 3 | `03_ito_and_gbm` | Itô's lemma, GBM, volatility drag, Euler vs. exact, leveraged ETFs |
| 4 | `04_risk_neutral_pricing` | replication, arbitrage, risk-neutral probability, CRR trees, American exercise |
| 5 | `05_black_scholes_greeks` | Black–Scholes, Greeks, delta hedging, implied volatility |
| 6 | `06_monte_carlo` | Monte Carlo engine, standard errors, MC Greeks, VaR/ES of an option book |
| 7 | `07_variance_reduction` | antithetic, control variates, importance sampling, stratification, Sobol |
| 8 | `08_path_dependent_and_beyond` | Asian, barrier, Longstaff–Schwartz, Merton jumps, Heston |

Suggested order for each module: Excel lab → reading → Python (or Julia) notebook → exercises.

## FIN 4200 class companions

Shorter notebooks that follow the FIN 4200 lectures. Read the Hull chapter first, then use the notebook in class or for homework. They open in Google Colab with nothing to install.

| Week | Chapter in Hull, *Fundamentals of Futures and Options Markets*, 9th ed. | Notebook | Go further |
|---|---|---|---|
| 8 | 12, Binomial trees | [`ch12_binomial_trees`](notebooks/fin4200/ch12_binomial_trees.ipynb) | Module 4 |
| 9 | 13, The Black–Scholes–Merton model | [`ch13_black_scholes_merton`](notebooks/fin4200/ch13_black_scholes_merton.ipynb) | Modules 1 and 5 |
| 10 | 17, The Greek letters | [`ch17_greek_letters`](notebooks/fin4200/ch17_greek_letters.ipynb) | Module 5 |

The examples and exercises are original. Textbook problems and quiz questions are not included here.

## Setup

**Nothing to install:** every Python notebook has an "Open in Colab" button. The first code cell installs what it needs in Colab. On your own computer it installs nothing and tells you if a library is missing.

```bash
# Python
pip install -e "python[validate,notebooks]"   # derivlab + QuantLib + FinancePy + Jupyter
pytest python/tests                            # validation suite

# Python, with uv (uses the exact versions in python/uv.lock).
# --all-extras matters: without it, QuantLib and FinancePy are left out and the checks cannot run.
cd python && uv sync --all-extras && uv run jupyter lab ..

# Julia (1.9+)
julia --project=julia/DerivLab -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=julia/notebook_env -e 'using Pkg; Pkg.develop(path="julia/DerivLab"); Pkg.instantiate(); using IJulia; installkernel("Julia", "--project=@.")'

# Cross-language parity (needs julia on PATH)
pytest tests
```

## Validation status (v0.2.0)

| Check | Reference | Tolerance |
|---|---|---|
| Black–Scholes price + 5 Greeks, calls and puts | QuantLib analytic engine | 1e-8 |
| Black–Scholes price + 5 Greeks | FinancePy | 1e-4 (curve rounding) |
| CRR binomial, European & American | QuantLib binomial engine | 5e-4 (different up-probability convention, documented in test) |
| CRR binomial | explicit binomial-sum formula | 1e-10 |
| American put | FinancePy finite-difference engine | 5e-3 |
| Geometric Asian (closed form) | QuantLib, FinancePy | 1e-10 / 1e-4 |
| Arithmetic Asian (MC + control variate) | QuantLib MC engine | 4 combined std errors |
| Brownian paths: mean, variance, quadratic variation of log price | QuantLib `GaussianPathGenerator`, FinancePy `get_paths_times` | sampling error |
| Implied volatility | QuantLib `impliedVolatility` | 1e-4 |
| Up-and-out barrier, weekly monitoring (MC) | QuantLib `AnalyticBarrierEngine` + BGK shift | 0.06 (BGK is an approximation) |
| Merton jump-diffusion (formula and MC) | QuantLib `BatesEngine` with vol-of-vol ≈ 0 | 1e-6 / 4 std errors |
| Heston (MC, 200 steps) | QuantLib `AnalyticHestonEngine` | 4 std errors |
| Longstaff–Schwartz American put | 2,000-step binomial tree | 0.12 |
| Delta-hedge error ∝ 1/√(rebalances); wrong-vol P&L | theory | statistical |
| Python ↔ Julia, all deterministic functions | each other | 1e-10 |

**Known issues and conventions worth teaching:**
- In our environment (numpy 2.3), FinancePy 1.1.2's `value_mc` returns NaN. That test is marked `xfail` and kept as a classroom example of why you should check the tools you use to check your work.
- FinancePy's arithmetic Asian uses Curran's *approximation* (about 3 cents off). QuantLib's Monte Carlo agrees with ours.
- QuantLib's `"crr"` tree uses a linearized up-probability, so it differs from the textbook CRR by about 1e-4.
- QuantLib counts an antithetic (Z, −Z) pair as one sample. `derivlab` counts paths, so use twice as many to compare.

## License

Written on the author's own time and shared freely, including for continued use at Michigan Technological University and anywhere else.

- **Code** (`python/`, `julia/`, `tests/`, and code cells in the notebooks): [MIT License](LICENSE)
- **Course content** (notebook text and exercises, Excel labs, course outline): [CC BY 4.0](LICENSE-content)

Optional dependencies keep their own licenses. QuantLib uses a BSD-style license. FinancePy is GPL-3.0, so it is used only in the optional validation tests and is never imported by `derivlab`. Keep it that way so the core library stays MIT-licensed.
