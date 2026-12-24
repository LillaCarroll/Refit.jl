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
    mc_stat_likelihood(obs, pred, pred_var; method = :ms)

Log-likelihood of observed counts `obs` that includes the statistical uncertainty of the
simulation. `pred` is the predicted number of counts in each bin, and `pred_var` is the
variance of that prediction from the finite number of simulated events. For simulated
events with weights `w` in a bin, these are the sum of `w` and the sum of `w^2`. All
three vectors have one entry per bin.

This is the multi-sample likelihood, L_MS
([arXiv:2612.17778](https://arxiv.org/abs/2612.17778), Section 4). With
`m = pred^2 / pred_var` and `β = pred / pred_var`, a bin with `k` observed counts adds

    logΓ(k + m + 1/2) - logΓ(m + 1/2) - k log(1 + β) - m log(1 + 1/β)

The bins are treated as independent. As for [`poisson_likelihood`](@ref), the constant
`-log(k!)` term is dropped.

With `method = :eff` it is the effective likelihood, L_Eff
([arXiv:1901.04645](https://arxiv.org/abs/1901.04645)), which takes the same inputs. It
has `m + 1` in place of `m + 1/2` and of the last `m`. The two agree when the simulation
is much larger than the data. With a small simulation L_Eff favours the components that
are simulated with more events, which can shift the result.

A bin with `pred_var = 0` gives the same value as [`poisson_likelihood`](@ref), and the
result tends to it as the variance goes to zero. A bin with `pred = 0` is treated in the
same way. A negative prediction gives `-Inf`. A negative variance is an error.

L_MS is not a normalised probability of the observed counts: summed over `k`, a bin
gives `sqrt(1 + pred_var / pred)`, not 1. L_Eff is normalised.
"""
function mc_stat_likelihood(
    obs::AbstractVector,
    pred::AbstractVector,
    pred_var::AbstractVector;
    method::Symbol = :ms,
)
    length(obs) == length(pred) == length(pred_var) ||
        throw(DimensionMismatch("obs, pred and pred_var differ in length"))
    method in (:ms, :eff) ||
        throw(ArgumentError("method must be :ms or :eff, not :$method"))
    # what is added to the effective number of simulated events m in the two places it
    # appears in the term of a bin: 1/2 and 0 for L_MS, 1 and 1 for L_Eff
    a, b = method === :ms ? (0.5, 0.0) : (1.0, 1.0)
    # the number type of the prediction, so that derivatives (ForwardDiff) work
    ll = zero(promote_type(eltype(obs), eltype(pred), eltype(pred_var), Float64))
    # a negative variance is an error in any bin, also next to a negative prediction, so
    # the loop goes through all bins before the result is -Inf
    negative = false
    for (k, μ, σ2) in zip(obs, pred, pred_var)
        σ2 < 0 && throw(DomainError(σ2, "the variance of a prediction cannot be negative"))
        if μ < 0
            negative = true
            continue
        end
        ll += _mc_stat_term(k, μ, σ2, a, b)
    end
    return negative ? oftype(ll, -Inf) : ll
end

# The term of one bin. With β = μ / σ2 and the effective number of simulated events
# m = μ^2 / σ2, the multi-sample likelihood without -log(k!) is
#     logΓ(k + m + 1/2) - logΓ(m + 1/2) - k log(1 + β) - m log(1 + 1/β)
# Written like this, no two large terms cancel when the variance is small. The usual form,
# with m log β against (k + m) log(1 + β), loses accuracy there. The effective likelihood
# has m + 1 in place of m + 1/2, and in place of the last m. `a` and `b` are these added
# numbers.
function _mc_stat_term(k, μ, σ2, a, b)
    # an empty prediction, or an exact one
    (μ > 0 && σ2 > 0) || return _poisson_term(k, μ, σ2)
    β = μ / σ2
    m = μ * β
    # a variance too small for a floating-point number: the Poisson limit
    isfinite(m) || return _poisson_term(k, μ, σ2)
    # a prediction far below its uncertainty: m is 0 and 1 / β overflows. The last term
    # then has the limit 0 if b = 0, which the product 0 * Inf would not give
    exponent = m + b
    last_term = iszero(exponent) ? zero(exponent) : exponent * log1p(inv(β))
    return _count_term(k, m + a, β) - last_term
end

# The Poisson term of one bin, as in `poisson_likelihood`, with the number type of the
# term above. Only a bin without a usable variance needs it, so it is not computed for
# the others
_poisson_term(k, μ, σ2) = k * log(μ + eps()) - μ + zero(σ2)

# logΓ(α + k) - logΓ(α) - k log(1 + β): the part of the term that depends on the counts.
# The logarithms take most of the time of the likelihood, so each case uses as few as it
# can
function _count_term(k, α, β)
    k > 0 || return zero(k * α * β)
    if α >= 10
        # both log-gamma functions from Stirling's series, in which their large and nearly
        # equal parts cancel exactly. k log(α + k) and k log(1 + β) are one logarithm
        x = α + k
        ix, iα = inv(x), inv(α)
        series = if α >= 1000
            (ix - iα) / 12 - (ix^3 - iα^3) / 360
        else
            # more terms of the series, so that it holds down to α = 10
            ix2, iα2 = ix^2, iα^2
            ix * (
                1 / 12 - ix2 * (1 / 360 - ix2 * (1 / 1260 - ix2 * (1 / 1680 - ix2 / 1188)))
            ) -
            iα * (
                1 / 12 - iα2 * (1 / 360 - iα2 * (1 / 1260 - iα2 * (1 / 1680 - iα2 / 1188)))
            )
        end
        return (α - 0.5) * log1p(k / α) + k * (log(x / (1 + β)) - 1) + series
    end
    if k <= 12 && isinteger(k)
        # few counts: the ratio of the two gamma functions is a short product
        product = α
        for j = 1:(Int(k)-1)
            product *= α + j
        end
        return log(product) - k * log1p(β)
    end
    return loggamma(α + k) - loggamma(α) - k * log1p(β)
end

# logΓ(α + k) - logΓ(α)
_loggamma_diff(k, α) = _count_term(k, α, zero(α))

"""
    build_likelihood(counts, model; likelihood = :poisson)

Build the log-likelihood of the measured `counts` as a function of the parameters of
`model`, by default the Poisson likelihood.

`counts` is a flat vector with one entry per bin, in the same order as the output
of `model(params)`. Get it from a histogram with [`get_counts`](@ref), so that the
bins are the ones the model predicts. `model` comes from
[`build_forward_model`](@ref).

`likelihood` chooses the likelihood of each bin:
- `:poisson`: [`poisson_likelihood`](@ref) of the prediction `model(params)`, which
  treats the simulated spectra as exact
- `:ms`: the multi-sample likelihood, which includes the statistical uncertainty of the
  simulation. It is [`mc_stat_likelihood`](@ref) of the prediction and its variance, from
  `model(params, Val(:with_variance))`
- `:eff`: the effective likelihood, the other `method` of [`mc_stat_likelihood`](@ref)

For `:ms` and `:eff` the components of the model need a `variance` (see
[`build_forward_model`](@ref)): one without it is treated as exact, and with none the
result is the Poisson likelihood. A bin whose prediction has no variance, for example one
with only an analytic component, has its Poisson likelihood.

Returns a log-density function: evaluate it with
`DensityInterface.logdensityof(likelihood, params)`.
"""
function build_likelihood(
    counts::AbstractVector{<:Real},
    model::Function;
    likelihood::Symbol = :poisson,
)
    likelihood in (:poisson, :ms, :eff) ||
        throw(ArgumentError("likelihood must be :poisson, :ms or :eff, not :$likelihood"))
    poisson(params::NamedTuple) = poisson_likelihood(counts, model(params))
    likelihood === :poisson && return logfuncdensity(poisson)
    function with_mc_stat(params::NamedTuple)
        pred = model(params, Val(:with_variance))
        return mc_stat_likelihood(counts, pred.counts, pred.variance; method = likelihood)
    end
    return logfuncdensity(with_mc_stat)
end

"""
    check_mc_stat(model, params; threshold = 0.5)

Check whether empty simulated bins could be a problem for a fit that includes the
statistical uncertainty of the simulation (`likelihood = :ms` or `:eff` in
[`build_likelihood`](@ref)). `model` comes from [`build_forward_model`](@ref), and
`params` are the fit parameters to check at, usually the best fit.

If a simulation has no events in a bin, the model predicts exactly zero there, with no
uncertainty. But zero simulated events doesn't mean zero expected: it only means the
simulation expected about one event or fewer. So the bin could be hiding up to roughly
one simulated event's worth of counts. That amount is the event weight: the activity
times `norm` (times the analytic function, if there is one), divided by the number of
simulated primaries.

A bin is flagged when the simulation is empty there and the event weight is more than
`threshold` times the statistical uncertainty of the bin, `sqrt(predicted counts + 1)`.
This criterion is a rule of thumb, not a test with a known error rate.
Empty bins are fine when the weight is small. They are also fine where the source really
doesn't contribute, for example above the end of its spectrum. The check can't tell that
case apart, so look at where the flagged bins are.

Each simulation with flagged bins gets a warning. To fix it, use wider bins where the
simulation is sparse (see `binning` in [`build_forward_model`](@ref)) or simulate more
events.

Returns one named tuple per simulation that has a `variance`:
- `components`: its component names (more than one if they share the simulation)
- `event_weight`: the largest event weight over the bins, in counts
- `empty_bins`: how many bins of the fit have no simulated events
- `flagged_bins`: indices of the flagged bins, in the order of the model's bins

The event weight is estimated from the whole simulated spectrum (variance divided by
counts), which is exact when all simulated events have the same weight.
"""
function check_mc_stat(model::Function, params::NamedTuple; threshold::Real = 0.5)
    threshold > 0 || throw(ArgumentError("threshold must be positive"))
    return map(model(params, Val(:event_weights))) do s
        uncertainty = sqrt.(s.counts .+ 1)
        flagged = findall(s.empty .& (s.event_weight .> threshold .* uncertainty))
        event_weight = maximum(s.event_weight; init = 0.0)
        if !isempty(flagged)
            name = join(s.components, ", ")
            hidden = round(maximum(s.event_weight[flagged]); sigdigits = 2)
            @warn "$name: the simulation has no events in $(length(flagged)) bin(s) of \
                the fit where a single simulated event would be worth up to $hidden \
                counts. That's not small compared to the statistical uncertainty there, \
                and the model treats these bins as exactly zero. Try wider bins where \
                the simulation is sparse, or simulate more events."
        end
        return (
            components = s.components,
            event_weight = event_weight,
            empty_bins = count(s.empty),
            flagged_bins = flagged,
        )
    end
end
