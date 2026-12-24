using ForwardDiff
using Refit
using SpecialFunctions: loggamma
using Test

# the multi-sample likelihood in its usual form, without -log(k!), at a precision high
# enough that the cancelling terms do not matter
function mc_stat_reference(k, μ, σ2)
    return setprecision(BigFloat, 1024) do
        k, μ, σ2 = big(k), big(μ), big(σ2)
        α = μ^2 / σ2 + big(1) / 2
        β = μ / σ2
        Float64(
            α * log(β) + loggamma(k + α) - (k + α) * log1p(β) - loggamma(α) +
            log1p(1 / β) / 2,
        )
    end
end

@testset "mc_stat_likelihood" begin
    # agrees with the usual form, from few simulated events to very many
    for k in (0, 1, 3, 17, 250, 1000, 31234, 2.5e6),
        μ in (1e-6, 0.3, 0.7, 5.0, 42.5, 990.0, 3.1e4, 2.4e6),
        weight in
        (1e-30, 1e-16, 1e-12, 1e-9, 1e-7, 1e-5, 1e-3, 0.02, 0.5, 1.0, 7.0, 1e3, 1e8)

        σ2 = weight * μ
        ref = mc_stat_reference(k, μ, σ2)
        @test mc_stat_likelihood([k], [μ], [σ2]) ≈ ref atol = 1e-10 * max(1, abs(ref))
    end
    # the forms of the difference of log-gamma functions meet at α = 10 and α = 1000, and
    # at 12 counts below α = 10
    below = (0.5, 3.2, 9.4, 9.9999, 10.0, 10.0001, 10.6, 57.0)
    above = (999.4, 999.9999, 1000.0, 1000.0001, 1000.6)
    for α in (below..., above...), k in (1, 2, 11, 12, 13, 40, 5000, 7.5)
        ref = Float64(loggamma(big(α) + k) - loggamma(big(α)))
        @test Refit._loggamma_diff(k, α) ≈ ref atol = 1e-10
        # with the logarithm of 1 + β, which the series takes in
        for β in (1e-9, 0.3, 4.0, 2.5e5)
            ref_β = Float64(loggamma(big(α) + k) - loggamma(big(α)) - k * log1p(big(β)))
            @test Refit._count_term(k, α, β) ≈ ref_β atol = 1e-10 * max(1, abs(ref_β))
        end
    end

    # several bins are summed
    obs, pred, pred_var = [10, 20, 0], [12.0, 18.0, 0.5], [3.0, 0.2, 0.25]
    @test mc_stat_likelihood(obs, pred, pred_var) ≈
          sum(mc_stat_reference(k, μ, σ2) for (k, μ, σ2) in zip(obs, pred, pred_var))

    # an exact prediction is the Poisson likelihood, and a small variance tends to it
    @test mc_stat_likelihood(obs, pred, zeros(3)) == poisson_likelihood(obs, pred)
    @test mc_stat_likelihood(obs, pred, 1e-12 .* pred) ≈ poisson_likelihood(obs, pred)
    @test mc_stat_likelihood(obs, pred, 1e-200 .* pred) ≈ poisson_likelihood(obs, pred)
    @test mc_stat_likelihood(obs, pred, fill(5e-324, 3)) ≈ poisson_likelihood(obs, pred)
    @test mc_stat_likelihood([1000], [990.0], [990.0 * 1e-12]) ≈
          poisson_likelihood([1000], [990.0]) atol = 1e-9

    # with -log(k!) back in, the sum over k is sqrt(1 + σ2 / μ)
    for (μ, σ2) in ((50.0, 40.0), (0.7, 0.49), (3.0, 30.0))
        total =
            sum(exp(mc_stat_likelihood([k], [μ], [σ2]) - loggamma(k + 1.0)) for k = 0:4000)
        @test total ≈ sqrt(1 + σ2 / μ)
    end

    # no preference between two simulated samples of very different weights when the data
    # cannot tell them apart: 2000 signal and 45 background events, 1000 observed counts,
    # along μ_s + μ_b = 1000
    along_line = [
        mc_stat_likelihood(
            [1000],
            [1000.0],
            [2000 * (μs / 2000)^2 + 45 * ((1000 - μs) / 45)^2],
        ) for μs in (1.0, 100.0, 250.0, 500.0, 900.0, 980.0)
    ]
    # (the effective likelihood, L_Eff, changes by 1.3 along this line)
    @test maximum(along_line) - minimum(along_line) < 2e-3

    # one simulated sample of m events with a common weight w: proportional to the profile
    # likelihood of Barlow and Beeston as a function of w
    function log_profile(k, m, w)
        ν = (k + m) / (1 + w)
        return k * log(w * ν) - w * ν + m * log(ν) - ν - (m * log(m) - m)
    end
    for (k, m) in ((12, 7.0), (300, 45.0), (5, 0.8))
        diffs = [
            mc_stat_likelihood([k], [m * w], [m * w^2]) - log_profile(k, m, w) for
            w in (0.01, 0.3, 1.0, 20.0, 400.0)
        ]
        @test maximum(diffs) - minimum(diffs) < 1e-10
    end

    # few simulated events: observed counts in a sparsely simulated bin cost less than with
    # the Poisson likelihood
    @test mc_stat_likelihood([3], [0.7], [0.49]) > poisson_likelihood([3], [0.7])

    # invalid input
    @test_throws DimensionMismatch mc_stat_likelihood([1, 2], [1.0, 2.0], [1.0])
    @test_throws DimensionMismatch mc_stat_likelihood([1, 2], [1.0], [1.0, 2.0])
    @test_throws DomainError mc_stat_likelihood([1], [1.0], [-0.1])
    @test mc_stat_likelihood([1, 2], [1.0, -0.5], [0.1, 0.1]) == -Inf
    # a negative variance is an error also when a prediction is negative, in the same
    # bin or in an earlier one
    @test_throws DomainError mc_stat_likelihood([1], [-0.5], [-0.1])
    @test_throws DomainError mc_stat_likelihood([1, 2], [-0.5, 1.0], [0.1, -0.1])
    @test isfinite(mc_stat_likelihood([0], [0.0], [0.0]))
    @test isfinite(mc_stat_likelihood([2], [0.0], [0.0]))
    @test mc_stat_likelihood([2, 5], [3, 4], [1, 2]) isa Float64
    @inferred mc_stat_likelihood(obs, pred, pred_var)
end

@testset "mc_stat_likelihood derivatives" begin
    obs = [10, 20, 0, 1000]
    x0 = [12.0, 18.0, 0.5, 990.0, 3.0, 0.2, 0.25, 50.0]  # predictions, then variances
    f(x) = mc_stat_likelihood(obs, x[1:4], x[5:8])
    grad = ForwardDiff.gradient(f, x0)
    @test all(isfinite, grad)
    for i in eachindex(x0)
        h = 1e-4 * x0[i]
        up, down = copy(x0), copy(x0)
        up[i] += h
        down[i] -= h
        @test grad[i] ≈ (f(up) - f(down)) / 2h rtol = 1e-4
    end
end

# the effective likelihood in its usual form, without -log(k!), as `mc_stat_reference`
function mc_stat_reference_eff(k, μ, σ2)
    return setprecision(BigFloat, 1024) do
        k, μ, σ2 = big(k), big(μ), big(σ2)
        α = μ^2 / σ2 + 1
        β = μ / σ2
        Float64(α * log(β) + loggamma(k + α) - (k + α) * log1p(β) - loggamma(α))
    end
end

@testset "mc_stat_likelihood, effective likelihood" begin
    # the default is the multi-sample likelihood
    obs, pred, pred_var = [10, 20, 0], [12.0, 18.0, 0.5], [3.0, 0.2, 0.25]
    @test mc_stat_likelihood(obs, pred, pred_var; method = :ms) ==
          mc_stat_likelihood(obs, pred, pred_var)
    @test_throws ArgumentError mc_stat_likelihood(obs, pred, pred_var; method = :other)

    # agrees with the usual form, from few simulated events to very many
    for k in (0, 1, 3, 17, 250, 1000, 31234, 2.5e6),
        μ in (1e-6, 0.3, 0.7, 5.0, 42.5, 990.0, 3.1e4, 2.4e6),
        weight in
        (1e-30, 1e-16, 1e-12, 1e-9, 1e-7, 1e-5, 1e-3, 0.02, 0.5, 1.0, 7.0, 1e3, 1e8)

        σ2 = weight * μ
        ref = mc_stat_reference_eff(k, μ, σ2)
        @test mc_stat_likelihood([k], [μ], [σ2]; method = :eff) ≈ ref atol =
            1e-10 * max(1, abs(ref))
    end
    @test mc_stat_likelihood(obs, pred, pred_var; method = :eff) ≈
          sum(mc_stat_reference_eff(k, μ, σ2) for (k, μ, σ2) in zip(obs, pred, pred_var))

    # an exact prediction is the Poisson likelihood, and a small variance tends to it
    eff(v) = mc_stat_likelihood(obs, pred, v; method = :eff)
    @test eff(zeros(3)) == poisson_likelihood(obs, pred)
    @test eff(1e-12 .* pred) ≈ poisson_likelihood(obs, pred)
    @test eff(fill(5e-324, 3)) ≈ poisson_likelihood(obs, pred)

    # with -log(k!) back in it is a probability of k: the sum over k is 1
    for (μ, σ2) in ((50.0, 40.0), (0.7, 0.49), (3.0, 30.0))
        total = sum(
            exp(mc_stat_likelihood([k], [μ], [σ2]; method = :eff) - loggamma(k + 1.0))
            for k = 0:4000
        )
        @test total ≈ 1
    end

    # unlike the multi-sample likelihood, it prefers the sample with more simulated events
    # when the data cannot tell two samples apart: the same line as above
    along_line = [
        mc_stat_likelihood(
            [1000],
            [1000.0],
            [2000 * (μs / 2000)^2 + 45 * ((1000 - μs) / 45)^2];
            method = :eff,
        ) for μs in (1.0, 100.0, 250.0, 500.0, 900.0, 980.0)
    ]
    @test maximum(along_line) - minimum(along_line) > 1
    @test argmax(along_line) == 6

    # invalid input and derivatives, as for the multi-sample likelihood
    @test mc_stat_likelihood([1, 2], [1.0, -0.5], [0.1, 0.1]; method = :eff) == -Inf
    @test_throws DomainError mc_stat_likelihood([1], [1.0], [-0.1]; method = :eff)
    @test_throws DomainError mc_stat_likelihood(
        [1, 2],
        [-0.5, 1.0],
        [0.1, -0.1];
        method = :eff,
    )
    @inferred mc_stat_likelihood(obs, pred, pred_var; method = :eff)
    counts = [10, 20, 0, 1000]
    x0 = [12.0, 18.0, 0.5, 990.0, 3.0, 0.2, 0.25, 50.0]
    f(x) = mc_stat_likelihood(counts, x[1:4], x[5:8]; method = :eff)
    grad = ForwardDiff.gradient(f, x0)
    for i in eachindex(x0)
        h = 1e-4 * x0[i]
        up, down = copy(x0), copy(x0)
        up[i] += h
        down[i] -= h
        @test grad[i] ≈ (f(up) - f(down)) / 2h rtol = 1e-4
    end
end

@testset "prediction far below its uncertainty" begin
    # the prediction is so small that prediction / variance underflows: the likelihood
    # stays finite and continuous for the multi-sample likelihood, whose limit is
    # logΓ(k + 1/2) - logΓ(1/2)
    limit = Refit._loggamma_diff(188, 0.5)
    for μ in (1e-200, 3.7e-308, 5e-324)
        @test mc_stat_likelihood([188], [μ], [29.7]) ≈ limit
        @test mc_stat_likelihood([0], [μ], [29.7]) ≈ 0 atol = 1e-12
    end
    # the effective likelihood falls without bound, and is -Inf once 1 / β overflows
    eff(μ) = mc_stat_likelihood([188], [μ], [29.7]; method = :eff)
    @test eff(1e-200) < eff(1e-100) < eff(1e-6)
    @test eff(3.7e-308) == -Inf
    @test eff(5e-324) == -Inf
    @test mc_stat_likelihood([188], [1e-6], [29.7]) ≈ limit rtol = 1e-6
    # next to ordinary bins the sum stays finite
    @test isfinite(mc_stat_likelihood([188, 10], [3.7e-308, 9.0], [29.7, 2.0]))
end
