"""
    poisson_likelihood(obs, pred)

Poisson log-likelihood of observed counts `obs` given predicted counts `pred`,
dropping the constant `-log(k!)` term. A tiny `eps()` is added to the prediction inside
the logarithm, so that a bin predicted empty gives a finite value. A negative prediction
has no Poisson probability and gives `-Inf`, so that a sampler or an optimiser rejects
these parameters.
"""
function poisson_likelihood(obs::AbstractVector, pred::AbstractVector)
    length(obs) == length(pred) || throw(DimensionMismatch("obs and pred differ in length"))
    # the number type of the prediction, so that derivatives (ForwardDiff) work
    ll = zero(promote_type(eltype(obs), eltype(pred)))
    for (k, λ) in zip(obs, pred)
        λ < 0 && return oftype(ll, -Inf)
        ll += k * log(λ + eps()) - λ
    end
    return ll
end

"""
    mc_stat_likelihood(obs, pred, pred_var)

Log-likelihood of observed counts `obs` that includes the statistical uncertainty of the
simulation. `pred` is the predicted number of counts in each bin, and `pred_var` is the
variance of that prediction from the finite number of simulated events. For simulated
events with weights `w` in a bin, these are the sum of `w` and the sum of `w^2`. All
three vectors have one entry per bin.

This is the multi-sample likelihood (L_MS) of Argüelles, Schneider and Yuan,
[arXiv:2612.17778](https://arxiv.org/abs/2612.17778), eq. 4.2. The bins are treated as
independent. As for [`poisson_likelihood`](@ref), the constant `-log(k!)` term is dropped.

A bin with `pred_var = 0` gives the same value as [`poisson_likelihood`](@ref), and the
result tends to it as the variance goes to zero. A bin with `pred = 0` is treated in the
same way. A negative prediction gives `-Inf`. A negative variance is an error.
"""
function mc_stat_likelihood(
    obs::AbstractVector,
    pred::AbstractVector,
    pred_var::AbstractVector,
)
    length(obs) == length(pred) == length(pred_var) ||
        throw(DimensionMismatch("obs, pred and pred_var differ in length"))
    # the number type of the prediction, so that derivatives (ForwardDiff) work
    ll = zero(promote_type(eltype(obs), eltype(pred), eltype(pred_var), Float64))
    for (k, μ, σ2) in zip(obs, pred, pred_var)
        μ < 0 && return oftype(ll, -Inf)
        σ2 < 0 && throw(DomainError(σ2, "the variance of a prediction cannot be negative"))
        ll += _mc_stat_term(k, μ, σ2)
    end
    return ll
end

# The term of one bin. With β = μ / σ2 and the effective number of simulated events
# m = μ^2 / σ2, the multi-sample likelihood without -log(k!) is
#     logΓ(k + m + 1/2) - logΓ(m + 1/2) - k log(1 + β) - m log(1 + 1/β)
# Written like this, no two large terms cancel when the variance is small. The usual form,
# with m log β against (k + m) log(1 + β), loses accuracy there.
function _mc_stat_term(k, μ, σ2)
    poisson = k * log(μ + eps()) - μ + zero(σ2)
    # an empty prediction, or an exact one
    (μ > 0 && σ2 > 0) || return poisson
    β = μ / σ2
    m = μ * β
    # a variance too small for a floating-point number: the Poisson limit
    isfinite(m) || return poisson
    return _loggamma_diff(k, m + 0.5) - k * log1p(β) - m * log1p(inv(β))
end

# logΓ(α + k) - logΓ(α). For large α both terms are large and nearly equal, so the
# difference is taken from Stirling's series, in which the large parts cancel exactly
function _loggamma_diff(k, α)
    k > 0 || return zero(k * α)
    α < 1000 && return loggamma(α + k) - loggamma(α)
    x = α + k
    return (α - 0.5) * log1p(k / α) + k * log(x) - k + (inv(x) - inv(α)) / 12 -
           (inv(x)^3 - inv(α)^3) / 360
end

"""
    build_likelihood(counts, model; mc_stat = false)

Build the Poisson log-likelihood of the measured `counts` as a function of the
parameters of `model`.

`counts` is a flat vector with one entry per bin, in the same order as the output
of `model(params)`. Get it from a histogram with [`get_counts`](@ref), so that the
bins are the ones the model predicts. `model` comes from
[`build_forward_model`](@ref).

With `mc_stat = true` the likelihood includes the statistical uncertainty of the
simulation: it is [`mc_stat_likelihood`](@ref) of the prediction and its variance, from
`model(params, Val(:with_variance))`. The components of the model need a `variance` for
this (see [`build_forward_model`](@ref)): one without it is treated as exact, and with
none the result is the Poisson likelihood.

Returns a log-density function: evaluate it with
`DensityInterface.logdensityof(likelihood, params)`.
"""
function build_likelihood(
    counts::AbstractVector{<:Real},
    model::Function;
    mc_stat::Bool = false,
)
    likelihood(params::NamedTuple) = poisson_likelihood(counts, model(params))
    function likelihood_mc_stat(params::NamedTuple)
        pred = model(params, Val(:with_variance))
        return mc_stat_likelihood(counts, pred.counts, pred.variance)
    end
    return logfuncdensity(mc_stat ? likelihood_mc_stat : likelihood)
end
