"""derivlab -- a small, readable library for learning the mathematics of derivatives.

Every function is short enough to read in class. The Julia package DerivLab.jl
mirrors these names and conventions one-for-one.
"""
from .returns import (simple_returns, log_returns, prices_from_log_returns,
                      annualize_vol, random_walk)
from .paths import (time_grid, brownian_paths, gbm_paths, gbm_euler_paths,
                    scaled_random_walk, quadratic_variation, total_variation,
                    brownian_with_drift, running_max)
from .analytic import (norm_cdf, norm_pdf, d1_d2, bs_price, bs_greeks,
                       binomial_price, geometric_asian_call)
from .montecarlo import (MCResult, mc_price, mc_european, mc_asian_call, bump_greek,
                         call_payoff, put_payoff, asian_call_payoff,
                         up_and_out_call_payoff)

from .hedging import (ito_sum, stratonovich_sum, one_step_replication, binomial_tree,
                      implied_vol, delta_hedge_pnl, var_es)
from .models import (bgk_barrier_shift, merton_jump_paths, merton_price, heston_paths,
                     lsm_american_put)

__version__ = "0.2.0"
