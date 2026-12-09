# Mathematics of Derivatives — Mini-Course Outline

**Audience:** finance majors who are not mathematics majors. Assumes business calculus and an introductory statistics course.
**Delivery:** Jupyter notebooks (Python primary, Julia twin) built on the `derivlab` / `DerivLab.jl` teaching library, plus an Excel lab for each module that builds intuition first.
**Validation:** every calculation is checked against **QuantLib** and **FinancePy** in an automated test suite. Each test is also a short, worked example of how to use that library.

## Where the modules fit

| Module | FIN 4200 Derivatives & Fin. Eng. | FIN 4500 Risk Management | FIN 4990 Analytical Methods |
|---|:-:|:-:|:-:|
| 1 Randomness & returns | ● | ● | ● (block A) |
| 2 Brownian motion | ● | ○ | ● (block A) |
| 3 Itô's lemma & GBM | ● | ○ | ● (block A) |
| 4 Risk-neutral pricing & binomial trees | ● | | ● (block A) |
| 5 Black–Scholes & the Greeks | ● | ● hedging | ● (block A) |
| 6 Monte Carlo pricing | ● | ● VaR by simulation | ● (block A) |
| 7 Variance reduction | ● | ○ | ○ |
| 8 Path-dependent & beyond GBM | ● | ● fat tails, stress | ○ |

● core ○ optional

**FIN 4990 Special Topics: Analytical Methods in Finance.** Planned blocks: A = this mini-course (stochastic calculus and simulation), B = linear regression and correlation (existing course), C = machine learning for finance (to be designed). Natural bridges between blocks:
- A→B: estimating σ and correlation from return data; regression-based hedge ratios.
- A→C: Monte Carlo as a source of synthetic training data; ML surrogates for option pricers; Longstaff–Schwartz (regression inside a Monte Carlo) is a direct bridge between all three blocks.

## Modules

| # | Topic | Key ideas | `derivlab` functions | Excel lab | Status |
|---|---|---|---|---|---|
| 1 | Randomness & returns | log returns add up; normal model and fat tails; √t scaling; first Monte Carlo price | `log_returns`, `annualize_vol`, `random_walk`, `mc_european` | Returns, RandomWalk, MonteCarlo tabs | **Drafted** |
| 2 | Brownian motion | scaled random walk → W(t); W(t) ~ N(0,t); independent increments; infinite length but quadratic variation = T; drift + volatility as log-price model; reflection principle (touch vs. finish) | `scaled_random_walk`, `brownian_paths`, `quadratic_variation`, `total_variation`, `brownian_with_drift`, `running_max` | ScaledWalk, BrownianPath, Distribution, TouchProbability tabs | **Drafted** |
| 3 | Itô's lemma & GBM | why ordinary calculus fails; (dW)² = dt; the −σ²/2 correction; exact vs Euler simulation | `gbm_paths`, `gbm_euler_paths` | Euler vs exact side by side | Library ready |
| 4 | Risk-neutral pricing | replication; no-arbitrage; one-step tree → CRR tree → limit; American early exercise | `binomial_price` | 5-step CRR tree | Library ready |
| 5 | Black–Scholes & Greeks | d1, d2, N(d2) as probability; put–call parity; delta hedging P&L | `bs_price`, `bs_greeks`, `d1_d2` | BS pricer + Greeks | Library ready |
| 6 | Monte Carlo pricing | law of large numbers; standard error; 1/√N; Greeks by bumping; MC VaR | `mc_price`, `mc_european`, `bump_greek` | 1,000-path engine | Library ready |
| 7 | Variance reduction | antithetic variates; control variates; common random numbers | `antithetic=`, `control_variate=` | Antithetic column | Library ready |
| 8 | Path-dependent & beyond | Asian, barrier; geometric-Asian control variate; preview of Heston and jumps | `mc_asian_call`, `up_and_out_call_payoff`, `geometric_asian_call` | Asian option sheet | Library ready (Heston/jumps not yet) |

## Textbooks

| Role | Book | Series |
|---|---|---|
| **Main text: discrete time** | Steven E. Shreve, *Stochastic Calculus for Finance I: The Binomial Asset Pricing Model* (2004) | Springer Finance Textbooks |
| **Main text: continuous time** | Steven E. Shreve, *Stochastic Calculus for Finance II: Continuous-Time Models* (2004) | Springer Finance Textbooks |
| **Monte Carlo modules** | Paul Glasserman, *Monte Carlo Methods in Financial Engineering* (2003) | Stochastic Modelling and Applied Probability, vol. 53 |
| **Gentler alternative** | Uwe Hassler, *Stochastic Processes and Calculus: An Elementary Introduction with Applications* (2016) | Springer Texts in Business and Economics |

Shreve is the main text. Hassler covers the same core ideas (Wiener process, Itô integral, Itô's lemma, SDEs) with less measure theory, so it is the fallback for students who find Shreve II heavy going. Glasserman is the reference for anything simulated; students read selected sections, not whole chapters.

### Readings by module

Shreve I is cited as **S1**, Shreve II as **S2**, Glasserman as **G** and Hassler as **H**.

| # | Module | Main reading | Monte Carlo (G) | Gentler alternative (H) |
|---|---|---|---|---|
| 1 | Randomness & returns | S1 Ch 2 (probability on coin-toss space), S1 Ch 5 (random walk) | Ch 1 (Foundations: principles of Monte Carlo) | Ch 2 (basic probability) |
| 2 | Brownian motion | S2 Ch 3 (Brownian motion) | Ch 3 (generating sample paths: Brownian motion) | Ch 7 (Wiener processes) |
| 3 | Itô's lemma & GBM | S2 Ch 4 (stochastic calculus: Itô integral, Itô–Doeblin formula) | Ch 3 (GBM paths); Ch 6 (discretization methods) | Chs 10–12 (Itô integrals, Itô's lemma, SDEs) |
| 4 | Risk-neutral pricing & trees | S1 Ch 1 (binomial no-arbitrage pricing), S1 Ch 4 (American derivatives); S2 Ch 5 (risk-neutral pricing) | n/a | n/a |
| 5 | Black–Scholes & Greeks | S2 Ch 4 (Black–Scholes–Merton equation, Greeks, put–call parity); S2 Ch 5 | Ch 1 (derivative-pricing foundations) | Ch 12 (SDE applications) |
| 6 | Monte Carlo pricing | S2 Ch 5 (price = discounted risk-neutral expectation) | Ch 1; Ch 2 (random number generation); Ch 7 (estimating sensitivities); Ch 9 (risk management, for FIN 4500) | n/a |
| 7 | Variance reduction | n/a | Ch 4 (variance reduction: control variates, antithetic variates, and others); Ch 5 (quasi-Monte Carlo, optional) | n/a |
| 8 | Path-dependent & beyond | S2 Ch 7 (exotic options), S2 Ch 8 (American), S2 Ch 11 (jump processes) | Ch 3 (jump and stochastic-volatility paths); Ch 4 (Asian control variate); Ch 8 (American options, incl. regression methods) | Ch 6 (ARCH/GARCH and fat tails, for FIN 4500) |

*Check the chapter numbers against the editions on the shelf. The mapping is by chapter title and assumes the first editions listed above.*

**Links to FIN 4990:** Hassler covers both time-series econometrics and stochastic calculus. Its later chapters (integrated processes, spurious regression, cointegration) fit the regression and correlation block (B). Glasserman Ch 8 (regression-based American option pricing) ties all three blocks together.

## Notebook template (every module)
1. Learning objectives, course mapping, and **readings** (S1/S2, G, H)
2. Intuition first (Excel lab reference)
3. Concept → formula → `derivlab` code, all three side by side
4. A plot that makes the idea visible
5. "Check our work": the same number from QuantLib and FinancePy
6. Exercises (with a stretch problem)
7. License footer (text CC BY 4.0, code MIT)

---
*© 2026 Jim Northey. This outline is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Michigan Tech and anyone else may use and adapt it.*
