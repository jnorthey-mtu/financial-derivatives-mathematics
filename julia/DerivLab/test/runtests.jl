using Test, DerivLab, Statistics

@testset "DerivLab" begin
    # Reference values produced by QuantLib 1.44 (see python/tests/test_vs_quantlib.py)
    @testset "Black-Scholes known values" begin
        @test bs_price(100, 100, 1.0, 0.05, 0.2) ≈ 10.450583572185565 atol = 1e-10
        @test bs_price(100, 100, 1.0, 0.05, 0.2; kind=:put) ≈ 5.573526022256971 atol = 1e-10
        g = bs_greeks(100, 100, 1.0, 0.05, 0.2)
        @test g.delta ≈ 0.6368306511756191 atol = 1e-10
        @test g.vega ≈ 37.52403469169379 atol = 1e-8
    end

    @testset "put-call parity" begin
        S, K, T, r, σ, q = 100, 95, 0.75, 0.04, 0.22, 0.01
        c = bs_price(S, K, T, r, σ, q); p = bs_price(S, K, T, r, σ, q; kind=:put)
        @test c - p ≈ S * exp(-q * T) - K * exp(-r * T) atol = 1e-12
    end

    @testset "binomial converges" begin
        @test binomial_price(100, 100, 1, 0.05, 0.2, 2000) ≈ bs_price(100, 100, 1, 0.05, 0.2) atol = 2e-3
        @test binomial_price(100, 110, 1, 0.05, 0.3, 2000; kind=:put, american=true) >
              bs_price(100, 110, 1, 0.05, 0.3; kind=:put)
    end

    @testset "Monte Carlo" begin
        bs = bs_price(100, 100, 1, 0.05, 0.2)
        plain = mc_european(100, 100, 1, 0.05, 0.2, 200_000; seed=42)
        @test abs(plain.price - bs) < 4plain.std_error
        cv = mc_european(100, 100, 1, 0.05, 0.2, 200_000; seed=42, control_variate=true)
        @test cv.std_error < 0.5plain.std_error
        a = mc_asian_call(100, 100, 360 / 365, 0.05, 0.25, 200_000; seed=1, control_variate=true)
        @test abs(a.price - 7.2563) < 0.01      # QuantLib MC reference
    end

    @testset "Brownian variance = t" begin
        _, W = brownian_paths(2.0, 50, 100_000; seed=3)
        @test var(W[:, end]) ≈ 2.0 rtol = 0.02
    end

    @testset "Module 2: Brownian motion" begin
        _, Wn = scaled_random_walk(400, 1.0, 50_000; seed=1)
        @test var(Wn[:, end]) ≈ 1.0 rtol = 0.03
        _, W = brownian_paths(2.0, 20_000, 20; seed=3)
        @test mean(quadratic_variation(W)) ≈ 2.0 rtol = 0.01
        tv = [mean(total_variation(brownian_paths(1.0, n, 200; seed=4)[2])) for n in (100, 400)]
        @test tv[2] / tv[1] ≈ 2.0 rtol = 0.05
        _, W = brownian_paths(1.0, 4000, 20_000; seed=5)
        hit = mean(running_max(W)[:, end] .>= 1.0)
        @test hit ≈ 2 * (1 - norm_cdf(1.0)) atol = 0.015
        _, X = brownian_with_drift(0.1, 0.3, 2.0, 10, 200_000; seed=6)
        @test mean(X[:, end]) ≈ 0.2 atol = 0.005
        @test var(X[:, end]) ≈ 0.18 rtol = 0.02
    end

    @testset "Modules 3-8" begin
        _, W = brownian_paths(1.0, 20_000, 50; seed=1)
        @test maximum(abs.(ito_sum(W) .- (0.5 .* W[:, end].^2 .- 0.5))) < 0.05
        @test maximum(abs.(stratonovich_sum(W) .- 0.5 .* W[:, end].^2)) < 1e-10
        o = one_step_replication(100, 1.2, 0.8, 0.05, 1.0, 100)
        @test o.price ≈ o.risk_neutral_price atol = 1e-12
        tr = binomial_tree(100, 110, 1.0, 0.05, 0.3, 50; kind=:put, american=true)
        @test tr.option[1][1] ≈ binomial_price(100, 110, 1.0, 0.05, 0.3, 50; kind=:put, american=true) atol = 1e-12
        @test implied_vol(bs_price(100, 100, 1, 0.05, 0.27), 100, 100, 1, 0.05) ≈ 0.27 atol = 1e-8
        w = delta_hedge_pnl(100, 100, 1.0, 0.05, 0.2, 0.1, 52, 20_000; seed=5)
        d = delta_hedge_pnl(100, 100, 1.0, 0.05, 0.2, 0.1, 208, 20_000; seed=5)
        @test std(d) / std(w) ≈ 0.5 atol = 0.06
        v = var_es(randn(DerivLab.Random.Xoshiro(7), 1_000_000), 0.99)
        @test v.VaR ≈ 2.326 atol = 0.01
        @test merton_price(100, 100, 1, 0.05, 0.2, 1.0, -0.1, 0.15) ≈ 12.761288580622967 atol = 1e-6   # QuantLib Bates
        _, P = merton_jump_paths(100, 0.05, 0.2, 1.0, -0.1, 0.15, 1.0, 1, 400_000; seed=1)
        pay = exp(-0.05) .* max.(P[:, end] .- 100, 0.0)
        @test abs(mean(pay) - 12.7613) < 4std(pay) / sqrt(length(pay))
        _, H, _ = heston_paths(100, 0.04, 0.05, 2.0, 0.04, 0.5, -0.7, 1.0, 200, 100_000; seed=2)
        pay = exp(-0.05) .* max.(H[:, end] .- 100, 0.0)
        @test abs(mean(pay) - 10.154627) < 4std(pay) / sqrt(length(pay))     # QuantLib analytic Heston
        l = lsm_american_put(100, 110, 1.0, 0.05, 0.3, 50, 100_000; seed=4)
        @test l.price ≈ binomial_price(100, 110, 1.0, 0.05, 0.3, 2000; kind=:put, american=true) atol = 0.12
    end
end
