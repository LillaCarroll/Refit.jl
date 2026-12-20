"""
    get_best_fit_histograms(parameters, model, bin_edges)

Histograms of the prediction of the model for the `parameters` (a named tuple, for
example the best fit). `model` and `bin_edges` come from
[`build_forward_model`](@ref).

Returns an ordered dictionary `name => Histogram` with the total prediction in `:total`,
followed by the contribution of each component under its name in the model, sorted by
name. A region skipped by the binning, such as a blinded one, and the range outside of
the fit are empty bins (see [`counts_to_histogram`](@ref)).
"""
function get_best_fit_histograms(
    parameters::NamedTuple,
    model::Function,
    bin_edges::NamedTuple{(:low, :high)},
)
    parts = model(parameters, Val(:by_component))
    :total in keys(parts) && throw(
        ArgumentError("a component cannot be called :total, the name is used for the sum"),
    )

    hists = OrderedDict{Symbol,Histogram{Float64,1}}(
        :total => counts_to_histogram(model(parameters), bin_edges),
    )
    for name in keys(parts)
        hists[name] = counts_to_histogram(parts[name], bin_edges)
    end
    return hists
end

"""
    get_posterior_bands(samples, model, bin_edges; n = 10_000, groups = nothing,
                        quantiles = (0.16, 0.84), contains = nothing, smallest = nothing)

Uncertainty bands of the prediction of the model, from the posterior `samples` (for
example from `bat_sample`: the parameters of each sample are in `samples.v` and its
weight in `samples.weight`). `model` and `bin_edges` come from
[`build_forward_model`](@ref).

`n` samples are drawn from the posterior, with a probability proportional to their
weight, and the prediction of each one is computed as in
[`get_best_fit_histograms`](@ref). With `groups`, the sources are summed into groups as
in [`group_histograms`](@ref). In each bin, the band goes from the lower to the upper of
the `quantiles` of the `n` predicted counts. The default is the central 68% interval.
With `smallest`, a probability such as 0.68, the band is instead the shortest interval
that holds this probability in each bin. For a skewed distribution, such as that of an
activity whose prior is an upper limit, it reaches further towards the most probable
counts than the central interval.

With `contains`, parameters such as the global mode (the best fit), each band contains
the prediction for these parameters and still holds the same probability. The prediction
at the mode can lie outside the central interval, for example when an activity is close
to 0. The band is then moved the least needed: from the quantile at the prediction to
the quantile 68% (or `quantiles[2] - quantiles[1]`) above it, or from 68% below it.

Returns an ordered dictionary with the same keys as [`get_best_fit_histograms`](@ref) (or
[`group_histograms`](@ref) with `groups`), with `(low, high, median)` for each key: the two
edges of the band and the median of the predicted counts in each bin, as `Histogram`s.
Draw them with the `band` keyword of [`plot_hist!`](@ref).
"""
function get_posterior_bands(
    samples,
    model::Function,
    bin_edges::NamedTuple{(:low, :high)};
    kwargs...,
)
    return first(_posterior_bands(samples, model, bin_edges; kwargs...))
end

# The bands of get_posterior_bands, with the predicted counts they come from: one matrix
# for each source or group, one row per drawn sample and one column per bin, and the bin
# edges
function _posterior_bands(
    samples,
    model::Function,
    bin_edges::NamedTuple{(:low, :high)};
    n::Integer = 10_000,
    groups::Union{Nothing,AbstractVector{<:Pair}} = nothing,
    quantiles::Union{Nothing,Tuple{Real,Real}} = nothing,
    contains::Union{Nothing,NamedTuple} = nothing,
    smallest::Union{Nothing,Real} = nothing,
)
    isnothing(smallest) ||
        isnothing(quantiles) && isnothing(contains) ||
        throw(ArgumentError("smallest cannot be given with quantiles or contains"))
    isnothing(smallest) ||
        0 < smallest <= 1 ||
        throw(ArgumentError("smallest must be between 0 and 1"))
    quantiles = something(quantiles, (0.16, 0.84))
    0 <= quantiles[1] < quantiles[2] <= 1 ||
        throw(ArgumentError("quantiles must be increasing and between 0 and 1"))

    draws = _draws(samples, n)
    predictions = OrderedDict{Symbol,Matrix{Float64}}()
    edges = nothing
    for (row, i) in enumerate(draws)
        hists = get_best_fit_histograms(samples.v[i], model, bin_edges)
        isnothing(groups) || (hists = group_histograms(hists, groups))
        for (name, h) in hists
            counts = get!(() -> zeros(n, length(h.weights)), predictions, name)
            counts[row, :] = h.weights
        end
        edges = first(values(hists)).edges
    end

    fixed = nothing
    if !isnothing(contains)
        fixed = get_best_fit_histograms(contains, model, bin_edges)
        isnothing(groups) || (fixed = group_histograms(fixed, groups))
    end
    bands = _bands(predictions, edges; quantiles, fixed, smallest)
    return bands, predictions, edges
end

# The bands of the predicted counts of each source or group, see get_posterior_bands.
# `fixed` are the histograms that the bands contain, or `nothing`
function _bands(predictions, edges; quantiles, fixed, smallest)
    bands = OrderedDict{
        Symbol,
        NamedTuple{(:low, :high, :median),NTuple{3,Histogram{Float64,1}}},
    }()
    for (name, counts) in predictions
        low, high, median = (zeros(size(counts, 2)) for _ = 1:3)
        for (bin, column) in enumerate(eachcol(counts))
            # one sort per bin, from which all the quantiles are read
            sorted = sort(column)
            low[bin], high[bin] =
                !isnothing(smallest) ? _smallest_interval(sorted, smallest) :
                isnothing(fixed) ?
                (
                    quantile(sorted, quantiles[1]; sorted = true),
                    quantile(sorted, quantiles[2]; sorted = true),
                ) : _band_containing(sorted, fixed[name].weights[bin], quantiles...)
            median[bin] = quantile(sorted, 0.5; sorted = true)
        end
        bands[name] = (
            low = Histogram(edges, low),
            high = Histogram(edges, high),
            median = Histogram(edges, median),
        )
    end
    return bands
end

# The band of the predicted counts `sorted` in one bin, with the probability `q2 - q1`,
# that contains the value `y`: the band from the quantile `q1` to `q2` if it contains
# `y`, otherwise the band moved the least needed to reach `y`.
function _band_containing(sorted, y, q1, q2)
    width = q2 - q1
    below = searchsortedlast(sorted, y) / length(sorted)
    start = clamp(q1, below - width, below)
    low, high = (quantile(sorted, q; sorted = true) for q in (start, start + width))
    return min(low, y), max(high, y)
end

# The shortest interval that contains the fraction `level` of the weights of the samples `x`.
function _smallest_interval(
    x::AbstractVector{<:Real},
    weights::AbstractVector{<:Real},
    level::Real,
)
    length(x) == length(weights) ||
        throw(DimensionMismatch("samples and weights differ in length"))
    order = sortperm(x)
    sorted = x[order]
    cumulative = cumsum(Float64.(weights[order]))
    target = level * last(cumulative)

    best_width = Inf
    best = (first(sorted), last(sorted))
    stop = 1
    for start in eachindex(sorted)
        # the weight in start:stop is cumulative[stop] - cumulative[start - 1]
        before = start == 1 ? 0.0 : cumulative[start-1]
        while cumulative[stop] - before < target
            stop == length(sorted) && return best
            stop += 1
        end
        width = sorted[stop] - sorted[start]
        if width < best_width
            best_width = width
            best = (sorted[start], sorted[stop])
        end
    end
    return best
end

# The shortest interval that contains the fraction `level` of the values `x`, all of the
# same weight. One sort, or none if `x` is sorted
function _smallest_interval(x::AbstractVector{<:Real}, level::Real)
    sorted = issorted(x) ? x : sort(x)
    k = ceil(Int, level * length(sorted))  # the values in the interval
    start = argmin(sorted[k:end] .- sorted[1:(end-k+1)])
    return sorted[start], sorted[start+k-1]
end

# Whether the density of the values `x`, which are not negative, at 0 is at least 70% of
# their highest density. The density of a window with 10% of the values is 0.1 over its
# width: the window from 0 to the 10% quantile is compared with the shortest one, at the
# highest density. Values far from 0 have a wide window from 0, and are no upper limit
function _is_upper_limit(x)
    sorted = sort(x)
    low, high = _smallest_interval(sorted, 0.1)
    return quantile(sorted, 0.1; sorted = true) < (high - low) / 0.7
end

"""Indices of `n` samples drawn from `samples` with a probability proportional to their weight."""
function _draws(samples, n)
    n > 0 || throw(ArgumentError("n must be positive"))
    return sample(eachindex(samples.v), Weights(Float64.(samples.weight)), n)
end

"""
    get_predicted_counts(samples, model, bin_edges, ranges; n = 10_000)

The counts predicted by the model in the energy `ranges`, for each of `n` samples drawn
from `samples` with a probability proportional to their weight, as in
[`get_posterior_bands`](@ref). `samples` can come from a fit, or be drawn from the
priors, for example with `bat_sample(prior, IIDSampling(nsamples = 10^5)).result`.

`ranges` is an interval in keV, for example `1930 .. 2190`, or a vector of intervals,
which are added. The bins of the model must cover them: their ends are edges of the
bins, and no bins between them are left out of the model.

Returns an ordered dictionary with the counts of each drawn sample: the total in
`:total`, followed by each component of the model, sorted by name. For example,
`quantile(counts[:total], [0.16, 0.5, 0.84])` gives the median and the central 68%
interval.
"""
function get_predicted_counts(
    samples,
    model::Function,
    bin_edges::NamedTuple{(:low, :high)},
    ranges;
    n::Integer = 10_000,
)
    ranges = vcat(ranges)
    inside = [
        any(r -> leftendpoint(r) <= low && high <= rightendpoint(r), ranges) for
        (low, high) in zip(bin_edges.low, bin_edges.high)
    ]
    sum(bin_edges.high[inside] .- bin_edges.low[inside]; init = 0.0) ≈ sum(width, ranges) ||
        throw(ArgumentError("the bins of the model do not cover $ranges"))

    draws = _draws(samples, n)
    counts = OrderedDict{Symbol,Vector{Float64}}(:total => zeros(n))
    for (row, i) in enumerate(draws)
        parts = model(samples.v[i], Val(:by_component))
        :total in keys(parts) && throw(
            ArgumentError(
                "a component cannot be called :total, the name is used for the sum",
            ),
        )
        for (name, c) in pairs(parts)
            values = get!(() -> zeros(n), counts, name)
            values[row] = sum(view(c, inside))
            counts[:total][row] += values[row]
        end
    end
    return counts
end

"""
    background_index(samples, model, bin_edges; livetime, mass,
                     window = [1930 .. 2099, 2109 .. 2114, 2124 .. 2190], n = 10_000)

Background index at the Q-value of the 0νββ decay of ``^{76}``Ge for `n` samples drawn
from `samples`: the counts of [`get_predicted_counts`](@ref) in `window`, divided by the
width of the window and by the exposure. `livetime` and `mass` are quantities with units
(from Unitful.jl), for example `10u"yr"` and `1000u"kg"`: the live time in the `norm` of
the model and the mass of the HPGe detectors of the simulation.

`window` is in keV. The default is 1930 to 2190 keV without the γ lines of ``^{208}``Tl
at 2104 keV and of ``^{214}``Bi at 2119 keV, 240 keV in total. The bins of the model must
cover it, for example with `binning = [[1930, 2099], [2109, 2114], [2124, 2190]]` in
[`build_forward_model`](@ref), one bin for each part.

Returns an ordered dictionary as [`get_predicted_counts`](@ref), with the background
index of each sample in counts/(keV kg yr). For example, `quantile(bi[:total], 0.9)` is
the upper limit at 90% probability.
"""
function background_index(
    samples,
    model::Function,
    bin_edges::NamedTuple{(:low, :high)};
    livetime::Unitful.Time,
    mass::Unitful.Mass,
    window = [1930 .. 2099, 2109 .. 2114, 2124 .. 2190],
    n::Integer = 10_000,
)
    exposure = sum(width, vcat(window)) * u"keV" * mass * livetime
    scale = uconvert(u"keV^-1*kg^-1*yr^-1", 1 / exposure)
    counts = get_predicted_counts(samples, model, bin_edges, window; n)
    return OrderedDict(name => scale .* c for (name, c) in counts)
end

"""
    normalised_poisson_residual(mu, obs)

Residual of the observed counts `obs` with respect to the predicted counts `mu`,
in units of standard deviations. Takes two numbers and returns a `Float64`, or two
arrays of the same size and returns a `Vector{Float64}`.

For `mu >= 50` the Poisson distribution is close to a Gaussian and the residual is
`(obs - mu) / sqrt(mu)`. For smaller `mu` it is the p-value of `obs` (the probability
of at least `obs` counts above the mode, or of at most `obs` counts below it),
converted into the number of standard deviations of a Gaussian. The sign is positive
for an excess of data. A bin with `obs < 1` and a prediction below 1 has residual 0.
"""
function normalised_poisson_residual(mu::Real, obs::Real)
    x = obs < 1 ? 0 : obs
    if mu < 50
        mode = floor(Int, mu)
        x == 0 && mode == 0 && return 0.0

        if x < mode
            prob = Distributions.cdf(Distributions.Poisson(mu), x)
            sgn = -1
        else
            prob = 1 - Distributions.cdf(Distributions.Poisson(mu), x - 1)
            sgn = 1
        end
        return sgn * Distributions.quantile(Distributions.Normal(), 1 - prob)
    else
        return (x - mu) / sqrt(mu)
    end
end

function normalised_poisson_residual(mu::AbstractArray{<:Real}, obs::AbstractArray{<:Real})
    size(mu) == size(obs) || throw(DimensionMismatch("mu and obs differ in size"))
    return vec(normalised_poisson_residual.(mu, obs))
end

"""
    summed_model(models)

The sum of the forward `models` of [`build_forward_model`](@ref), all with the same
bins. For example the model of the sum of the spectra of several detectors or cuts that
are fitted together. Like the models it sums, the result is called as
- `model(params)`: the predicted counts per bin, summed over the models,
- `model(params, Val(:by_component))`: a named tuple with the predicted counts of each
  component, summed over the models that have it, in the order of the sorted names,
- `model(params, Val(:with_variance))`: `(counts = ..., variance = ...)`, the predicted
  counts and their variance from the finite number of simulated events, both summed
  over the models. Adding the variances is only right when the models do not share a
  simulation, as for separate groups of detectors. Models made from the same simulated
  events, for example two selections of one simulation, fluctuate together, and their
  summed variance is then too small,
- `model(params, Val(:event_weights))`: for [`check_mc_stat`](@ref), the simulations of
  all the models, each checked against the prediction of its own model.

The bins are not checked here: [`sum_spectra`](@ref) checks them.
"""
function summed_model(models)
    total(p) = sum(m(p) for m in models)
    function total(p, by_component::Val{:by_component})
        parts = [m(p, by_component) for m in models]
        names = Tuple(sort(unique(Iterators.flatten(keys.(parts)))))
        return NamedTuple{names}(
            Tuple(sum(q[n] for q in parts if haskey(q, n)) for n in names),
        )
    end
    function total(p, with_variance::Val{:with_variance})
        parts = [m(p, with_variance) for m in models]
        return (
            counts = sum(q.counts for q in parts),
            variance = sum(q.variance for q in parts),
        )
    end
    # the simulations of all the models, each with the prediction of its own model: the
    # models are fitted to their own spectra, not to the sum
    total(p, event_weights::Val{:event_weights}) =
        reduce(vcat, [m(p, event_weights) for m in models])
    return total
end

"""
    sum_spectra(spectra)

The sum of fitted `spectra` with the same bins, each a named tuple with `counts`
(the measured counts per bin, see [`get_counts`](@ref)), and the `model` and `bin_edges`
of [`build_forward_model`](@ref). For example the sum
of the spectra of several detectors or cuts that are fitted together, to plot it.

Returns `(counts, model, bin_edges)`: the summed counts, the [`summed_model`](@ref) and
the common bin edges in keV. Spectra with different bins are an error.
"""
function sum_spectra(spectra)
    isempty(spectra) && throw(ArgumentError("no spectra to sum"))
    allequal(s.bin_edges for s in spectra) ||
        throw(ArgumentError("the spectra differ in binning"))
    return (
        counts = sum(s.counts for s in spectra),
        model = summed_model([s.model for s in spectra]),
        bin_edges = first(spectra).bin_edges,
    )
end
