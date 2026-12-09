"""
    DerivLab

Julia mirror of the Python `derivlab` teaching library. Same function names,
same argument order, same conventions:

    S spot, K strike, T years, r risk-free rate, sigma volatility,
    q dividend yield, kind = :call or :put

Only dependencies are the standard libraries Random, Statistics and
SpecialFunctions (for erf).
"""
module DerivLab

using Random, Statistics
using SpecialFunctions: erf

export simple_returns, log_returns, prices_from_log_returns, annualize_vol, random_walk,
       time_grid, brownian_paths, gbm_paths, gbm_euler_paths,
       scaled_random_walk, quadratic_variation, total_variation, brownian_with_drift,
       running_max,
       norm_cdf, norm_pdf, d1_d2, bs_price, bs_greeks, binomial_price, geometric_asian_call,
       MCResult, ci95, mc_price, mc_european, mc_asian_call, bump_greek,
       call_payoff, put_payoff, asian_call_payoff, up_and_out_call_payoff

# ---------------------------------------------------------------- Module 1
simple_returns(p) = p[2:end] ./ p[1:end-1] .- 1
"Log returns ADD over time: ln(P_T/P_0) = sum of the period log returns."
log_returns(p) = log.(p[2:end] ./ p[1:end-1])
prices_from_log_returns(p0, lr) = p0 .* exp.(vcat(0.0, cumsum(lr)))
"Risk grows with the square root of time: sigma_annual = sigma_daily * sqrt(252)."
annualize_vol(r; periods_per_year=252) = std(r) * sqrt(periods_per_year)

_rng(seed) = seed === nothing ? Random.default_rng() : Xoshiro(seed)

"Coin-flip random walk; returns an (n_paths, n_steps+1) matrix starting at 0."
function random_walk(n_steps, n_paths=1; step=1.0, p_up=0.5, seed=nothing)
    flips = ifelse.(rand(_rng(seed), n_paths, n_steps) .< p_up, step, -step)
    hcat(zeros(n_paths), cumsum(flips, dims=2))
end

# ---------------------------------------------------------------- Modules 2-3
time_grid(T, n_steps) = collect(range(0.0, T, length=n_steps + 1))

"Standard Brownian motion: each step adds sqrt(dt) * Z.  Returns (times, W)."
function brownian_paths(T, n_steps, n_paths=1; seed=nothing)
    dt = T / n_steps
    dW = sqrt(dt) .* randn(_rng(seed), n_paths, n_steps)
    time_grid(T, n_steps), hcat(zeros(n_paths), cumsum(dW, dims=2))
end

"Shreve's scaled random walk W_n(t) = M(nt)/sqrt(n).  Returns (times, W_n)."
function scaled_random_walk(n, T, n_paths=1; seed=nothing)
    n_steps = round(Int, n * T)
    steps = ifelse.(rand(_rng(seed), n_paths, n_steps) .< 0.5, 1.0, -1.0)
    time_grid(T, n_steps), hcat(zeros(n_paths), cumsum(steps, dims=2)) ./ sqrt(n)
end

_as_matrix(x) = x isa AbstractVector ? reshape(x, 1, :) : x

"Sum of squared increments along each path; tends to T for Brownian motion."
quadratic_variation(paths) = vec(sum(diff(_as_matrix(paths), dims=2) .^ 2, dims=2))

"Sum of absolute increments; grows without bound for Brownian motion."
total_variation(paths) = vec(sum(abs.(diff(_as_matrix(paths), dims=2)), dims=2))

"X(t) = mu t + sigma W(t), the model for log-price changes.  Returns (times, X)."
function brownian_with_drift(mu, sigma, T, n_steps, n_paths=1; seed=nothing)
    t, W = brownian_paths(T, n_steps, n_paths; seed)
    t, mu .* t' .+ sigma .* W
end

"Highest value reached so far along each path."
running_max(paths) = accumulate(max, _as_matrix(paths), dims=2)

function _normals(rng, n_paths, n_steps, antithetic)
    antithetic || return randn(rng, n_paths, n_steps)
    half = (n_paths + 1) ÷ 2
    Z = randn(rng, half, n_steps)
    vcat(Z, -Z)[1:n_paths, :]
end

"""
Exact GBM simulation using the Ito solution
    S(t+dt) = S(t) exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z).
For pricing, set mu = r.  Returns (times, S).
"""
function gbm_paths(S0, mu, sigma, T, n_steps, n_paths=1; seed=nothing, antithetic=false)
    dt = T / n_steps
    Z = _normals(_rng(seed), n_paths, n_steps, antithetic)
    steps = (mu - 0.5sigma^2) * dt .+ sigma * sqrt(dt) .* Z
    time_grid(T, n_steps), S0 .* exp.(hcat(zeros(n_paths), cumsum(steps, dims=2)))
end

"Naive Euler scheme -- here to compare against the exact solution."
function gbm_euler_paths(S0, mu, sigma, T, n_steps, n_paths=1; seed=nothing)
    dt = T / n_steps
    Z = randn(_rng(seed), n_paths, n_steps)
    S = Matrix{Float64}(undef, n_paths, n_steps + 1)
    S[:, 1] .= S0
    for i in 1:n_steps
        S[:, i+1] = S[:, i] .* (1 .+ mu * dt .+ sigma * sqrt(dt) .* Z[:, i])
    end
    time_grid(T, n_steps), S
end

# ---------------------------------------------------------------- Modules 4-5
norm_cdf(x) = 0.5 * (1 + erf(x / sqrt(2)))
norm_pdf(x) = exp(-0.5x^2) / sqrt(2π)

_check(kind) = kind in (:call, :put) || throw(ArgumentError("kind must be :call or :put"))

function d1_d2(S, K, T, r, sigma, q=0.0)
    d1 = (log(S / K) + (r - q + 0.5sigma^2) * T) / (sigma * sqrt(T))
    d1, d1 - sigma * sqrt(T)
end

"Black-Scholes-Merton price of a European option."
function bs_price(S, K, T, r, sigma, q=0.0; kind=:call)
    _check(kind)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    kind == :call ?
        S * exp(-q * T) * norm_cdf(d1) - K * exp(-r * T) * norm_cdf(d2) :
        K * exp(-r * T) * norm_cdf(-d2) - S * exp(-q * T) * norm_cdf(-d1)
end

"Delta, gamma, vega, theta (per year), rho -- same units as the Python version."
function bs_greeks(S, K, T, r, sigma, q=0.0; kind=:call)
    _check(kind)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    dq, dr = exp(-q * T), exp(-r * T)
    gamma = dq * norm_pdf(d1) / (S * sigma * sqrt(T))
    vega = S * dq * norm_pdf(d1) * sqrt(T)
    th0 = -S * dq * norm_pdf(d1) * sigma / (2sqrt(T))
    if kind == :call
        delta = dq * norm_cdf(d1)
        theta = th0 - r * K * dr * norm_cdf(d2) + q * S * dq * norm_cdf(d1)
        rho = K * T * dr * norm_cdf(d2)
    else
        delta = -dq * norm_cdf(-d1)
        theta = th0 + r * K * dr * norm_cdf(-d2) - q * S * dq * norm_cdf(-d1)
        rho = -K * T * dr * norm_cdf(-d2)
    end
    (delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)
end

"Cox-Ross-Rubinstein binomial tree (European or American)."
function binomial_price(S, K, T, r, sigma, n_steps, q=0.0; kind=:call, american=false)
    _check(kind)
    dt = T / n_steps
    u = exp(sigma * sqrt(dt)); d = 1 / u
    p = (exp((r - q) * dt) - d) / (u - d)
    disc = exp(-r * dt)
    payoff(s) = kind == :call ? max(s - K, 0.0) : max(K - s, 0.0)
    V = [payoff(S * u^j * d^(n_steps - j)) for j in 0:n_steps]
    for step in n_steps-1:-1:0
        V = disc .* (p .* V[2:end] .+ (1 - p) .* V[1:end-1])
        if american
            ex = [payoff(S * u^j * d^(step - j)) for j in 0:step]
            V = max.(V, ex)
        end
    end
    V[1]
end

"Closed-form discretely monitored geometric-average Asian call (fixings T/n, ..., T)."
function geometric_asian_call(S, K, T, r, sigma, n_fix, q=0.0)
    n = n_fix
    sg = sigma * sqrt((n + 1) * (2n + 1) / (6.0n^2))
    mg = (r - q - 0.5sigma^2) * (n + 1) / (2n) + 0.5sg^2
    d1 = (log(S / K) + (mg + 0.5sg^2) * T) / (sg * sqrt(T))
    d2 = d1 - sg * sqrt(T)
    exp(-r * T) * (S * exp(mg * T) * norm_cdf(d1) - K * norm_cdf(d2))
end

# ---------------------------------------------------------------- Modules 6-8
struct MCResult
    price::Float64
    std_error::Float64
    n_paths::Int
end
ci95(m::MCResult) = (m.price - 1.96m.std_error, m.price + 1.96m.std_error)
Base.show(io::IO, m::MCResult) = print(io,
    "MCResult(price=$(round(m.price, digits=4)), std_error=$(round(m.std_error, digits=4)), ",
    "95% CI=$(round.(ci95(m), digits=4)), n_paths=$(m.n_paths))")

_summarize(x) = MCResult(mean(x), std(x) / sqrt(length(x)), length(x))

call_payoff(K) = S -> max.(S[:, end] .- K, 0.0)
put_payoff(K) = S -> max.(K .- S[:, end], 0.0)
asian_call_payoff(K) = S -> max.(vec(mean(S[:, 2:end], dims=2)) .- K, 0.0)
up_and_out_call_payoff(K, B) =
    S -> ifelse.(vec(maximum(S, dims=2)) .< B, max.(S[:, end] .- K, 0.0), 0.0)

"Price any path-dependent payoff under risk-neutral GBM."
function mc_price(payoff, S0, T, r, sigma, n_paths; n_steps=1, q=0.0, seed=nothing,
                  antithetic=false)
    _, S = gbm_paths(S0, r - q, sigma, T, n_steps, n_paths; seed, antithetic)
    y = exp(-r * T) .* payoff(S)
    if antithetic
        h = n_paths ÷ 2
        y = 0.5 .* (y[1:h] .+ y[h+1:2h])
    end
    _summarize(y)
end

function _control_variate(Y, X, EX)
    b = cov(X, Y) / var(X)
    _summarize(Y .- b .* (X .- EX))
end

function mc_european(S0, K, T, r, sigma, n_paths; q=0.0, kind=:call, seed=nothing,
                     antithetic=false, control_variate=false)
    payoff = kind == :call ? call_payoff(K) : put_payoff(K)
    control_variate || return mc_price(payoff, S0, T, r, sigma, n_paths; q, seed, antithetic)
    _, S = gbm_paths(S0, r - q, sigma, T, 1, n_paths; seed, antithetic)
    _control_variate(exp(-r * T) .* payoff(S), exp(-r * T) .* S[:, end], S0 * exp(-q * T))
end

function mc_asian_call(S0, K, T, r, sigma, n_paths; n_fix=12, q=0.0, seed=nothing,
                       control_variate=false)
    _, S = gbm_paths(S0, r - q, sigma, T, n_fix, n_paths; seed)
    fix = S[:, 2:end]
    Y = exp(-r * T) .* max.(vec(mean(fix, dims=2)) .- K, 0.0)
    control_variate || return _summarize(Y)
    X = exp(-r * T) .* max.(exp.(vec(mean(log.(fix), dims=2))) .- K, 0.0)
    _control_variate(Y, X, geometric_asian_call(S0, K, T, r, sigma, n_fix, q))
end

"""
Central-difference Greek with common random numbers.
`pricer` is called as pricer(; kwargs...) so wrap positional pricers in a closure.
"""
function bump_greek(pricer, param::Symbol, h; kwargs...)
    kw = Dict{Symbol,Any}(kwargs)
    up = merge(kw, Dict(param => kw[param] + h))
    dn = merge(kw, Dict(param => kw[param] - h))
    v(x) = x isa MCResult ? x.price : x
    (v(pricer(; up...)) - v(pricer(; dn...))) / 2h
end

end # module
