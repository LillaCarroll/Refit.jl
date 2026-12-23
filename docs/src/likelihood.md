# Likelihood

`poisson_likelihood` compares measured and predicted counts in each bin. The counts
in a bin follow a Poisson distribution with the predicted counts ``\lambda_i`` as
mean, so for measured counts ``k_i`` the log-likelihood is

```math
\ln L = \sum_i \left( k_i \ln \lambda_i - \lambda_i \right).
```

The constant term ``-\ln k_i!`` is left out. It does not depend on the parameters,
so it does not change the position of the maximum or the shape of the posterior.

## Measured counts

The likelihood compares two vectors of the same length: the measured counts and
the prediction of the [forward model](forward_model.md). Entry `i` of both is the
number of counts in the same energy bin. The measured counts are **not** a histogram.

`get_counts` extracts them from the data histogram `data`. It takes the lower and
upper edge of each bin, in keV:

```@setup demo
include("example_data.jl")
```

```@example demo
# 100 keV bins between 500 and 3200 keV
low = collect(500.0:100.0:3100.0)  # lower edge of each bin
bin_edges = (low = low, high = low .+ 100.0);  # upper edge = lower edge + 100 keV

# measured counts in each bin, as a Vector{Float64}
counts = get_counts(data, bin_edges)
```

The bins can be any bins whose edges are also edges of `data`, otherwise an error is
raised. A bin can span several bins of `data`, which are then summed.

The bin edges can also come from the forward model. `build_forward_model` returns the
edges of the bins it predicts, whatever energy range and binning it uses.
Using them guarantees that the measured and predicted bins match:

```@example demo
# merge pairs of bins (20 keV bins) and keep 500 to 3200 keV
model, bin_edges = build_forward_model(
    mc_dict;
    e_low = 500,
    e_high = 3200,
    binning = 2,
    norm = 1e-3 * livetime,
);

# the measured counts in exactly the bins of the model
counts = get_counts(data, bin_edges)
counts
```

Without a model from `build_forward_model`, [`select_bins`](@ref) selects the bins of the
data with the same keywords, and returns the counts and the bin edges:

```@example demo
counts, bin_edges = select_bins(data; e_low = 500, e_high = 3200, binning = 2)
counts == get_counts(data, bin_edges)
```

## Building the likelihood

```@example demo
using DensityInterface

# the likelihood of the measured counts as a function of the parameters
likelihood = build_likelihood(counts, model);

params = (
    K40_hpge_bulk = 40.0,
    Pb212_to_Pb208_hpge_bulk = 10.0,
    two_vbb_hpge_bulk = 100.0,
)

# log-likelihood for these parameters
logdensityof(likelihood, params)
```

The value is largest when the prediction matches the data. Here the data were made
with these activities, so changing one of them lowers the value:

```@example demo
other = merge(params, (K40_hpge_bulk = 50.0,))
logdensityof(likelihood, other)
```

`poisson_likelihood(counts, pred)` is the underlying function. It raises a
`DimensionMismatch` if the two vectors differ in length. A bin with a predicted
count of zero is allowed: a tiny number (`eps()`) is added to the prediction inside
the logarithm, so the result stays finite. A negative prediction has no Poisson
probability, and the log-likelihood is then `-Inf`, so that a sampler or an optimiser
rejects these parameters.

!!! warning "By default the simulated spectra are taken as exact"
    The Poisson likelihood treats the simulated spectra as exact: their statistical
    fluctuations are not part of the uncertainty of the result. This is fine when the
    simulation is much larger than the data. If it is not, include its uncertainty as
    described in the next section.

## Statistical uncertainty of the simulation

A simulated spectrum comes from a finite number of events, so the prediction of the
model has a statistical uncertainty of its own. `build_likelihood` can include it:

```julia
# the spectra with the variance of each bin
components = Dict(
    :K40 => read_pdf("K40-tier_pdf.lh5"; variance = true),
    :Tl208 => read_pdf("Tl208-tier_pdf.lh5"; variance = true),
)
model, bin_edges = build_forward_model(components; e_low = 500, e_high = 3200)

counts = get_counts(data, bin_edges)
likelihood = build_likelihood(counts, model; likelihood = :ms)
```

`read_pdf` with `variance = true` returns the spectrum and the variance of each of its
bins, `(pdf = ..., variance = ...)` (see
[Reading simulated spectra](reading.md#Variance-of-a-simulated-spectrum)). The model
carries the variance along with the prediction: `model(params, Val(:with_variance))`
returns both. A component without a `variance` is treated as exact, so spectra with and
without it can be mixed.

The keyword `likelihood` chooses the likelihood of each bin. The default, `:poisson`, is
the Poisson likelihood above. With `likelihood = :ms` it is [`mc_stat_likelihood`](@ref)
of the measured counts, the prediction and its variance: the multi-sample likelihood
(Argüelles, Schneider and Yuan,
[arXiv:2612.17778](https://arxiv.org/abs/2612.17778)). `likelihood = :eff` uses the
effective likelihood instead (same authors,
[arXiv:1901.04645](https://arxiv.org/abs/1901.04645)). Both tend to the Poisson
likelihood when the variance is small, and they agree when the simulation is much larger
than the data. With a small simulation the effective likelihood favours the components
that are simulated with more events, which can shift the result.

### How it works

The simulation does not give the expected number of counts in a bin, only an estimate
of it → the prediction ``\mu``, with the variance ``\sigma^2``. Both likelihoods
average the Poisson probability of the measured counts over the values that the true
expectation can have, given this estimate. In other words the true expectation of every
bin is marginalized. Its values are described by a gamma distribution that follows from
a simulation of ``m = \mu^2 / \sigma^2`` events of the same weight
``\sigma^2 / \mu``. For one simulation of unweighted events, ``m`` is the number of
simulated events in the bin. For several simulations in one bin it is an effective
number.

With ``\beta = \mu / \sigma^2``, a bin with ``k`` measured counts adds

```math
\ln L = \ln\Gamma(k + m + a) - \ln\Gamma(m + a) - k \ln(1 + \beta)
        - (m + b) \ln(1 + 1/\beta)
```

to the log-likelihood, without the constant ``-\ln k!``, where ``a = 1/2`` and
``b = 0`` for `:ms`, and ``a = b = 1`` for `:eff`.

The two differ only in the prior of the true expectation. The effective likelihood has
a uniform prior. The multi-sample likelihood has a prior proportional to the inverse of
the square root of the expectation, times the factor ``\sqrt{1 + \sigma^2/\mu}``,
which removes the preference of the effective likelihood for the components that are
simulated with more events. This factor depends on the fit parameters; two consequences
follow:

- The multi-sample likelihood is not a normalised probability of the measured counts.
  Summed over ``k``, a bin gives ``\sqrt{1 + \sigma^2/\mu}``, not 1. So pseudo-data
  cannot be drawn from it, and the evidence of a fit with `likelihood = :ms` cannot be
  compared between models as for a normalised likelihood, for example in a Bayes
  factor.
- In a Bayesian fit it acts as part of the prior: the result is the posterior of a
  normalised likelihood (the formula above with ``a = b = 1/2``), with the prior of
  the parameters times this factor in every bin.

### When to trust it

Both likelihoods are approximations made for bins in which every simulation has many
events. In tests with about ten simulated events per bin in the smaller simulation, a
fitted activity was off by a few percent on average. They are no substitute for a
simulation that is large enough: compare the result with that of the Poisson
likelihood, and take a large difference as a sign that the simulation is too small.
The exact likelihood for unweighted simulations, which is the profile likelihood of
Barlow and Beeston (Comput. Phys. Commun. 77 (1993) 219), treats every simulation on its
own and is not part of Refit.

Bins in which a simulation has no event at all need different treatment (see
[Bins without simulated events](@ref)). If such a simulation stands for many counts
per simulated event, the result can be further from the truth than with the Poisson
likelihood.

A bin whose prediction has no variance has exactly its Poisson likelihood. This is the
case where no simulated spectrum contributes and the prediction comes from an analytic
component alone, for example the region above the γ lines in a background fit.

Limitations:

- The bins are treated as independent. If nearly all the events of a simulation are
  inside the fit range, the intervals come out too wide. This can be the case for a
  source inside the detectors, such as 2νββ, when the fit range covers most of its
  spectrum. The number of simulated events in the fit range is then nearly fixed, but
  every bin is treated as if it fluctuated on its own, which adds an uncertainty of the
  normalisation that the simulation does not have. The result is conservative.
- Two components made from the same simulation, for example with
  [`scale_component`](@ref), are only treated as one simulation if they share the same
  `variance` histogram.
- A simultaneous fit of several spectra does not know about a simulation that they
  share. [`summed_model`](@ref) adds the variances of its models, which is too small
  when they are made from the same simulated events, for example two selections of one
  simulation.
- The functions that draw and save the results do not show this uncertainty.

### Spectra on a grid of parameters

A [generalised histogram](generalised_hist.md) carries its variance in the same way.
`read_generalised_pdf` with `variance = true` returns `(pdf = ..., variance = ...)`,
where the variance is a generalised histogram on the same grid, with the variance of
each bin at every grid point:

```julia
components = Dict(
    :K42 => read_generalised_pdf("K42-tier_pdf.lh5"; variance = true),
    :Tl208 => read_pdf("Tl208-tier_pdf.lh5"; variance = true),
)
model, bin_edges = build_forward_model(components; e_low = 500, e_high = 3200)
likelihood = build_likelihood(get_counts(data, bin_edges), model; likelihood = :ms)
```

At every evaluation the model interpolates the variance at the current values of the
grid parameters, with [`get_variance`](@ref). The interpolated spectrum is a weighted
sum of the spectra at the neighbouring grid points, so its variance depends on whether
these fluctuate together. The keyword `grid_correlation` of `build_forward_model` says
which:

- `grid_correlation = :full`, the default: they fluctuate together, as when all grid
  points are made from the same simulated events. The standard deviations are
  interpolated, and squared. This variance is never too small. If the grid points are
  in fact independent it is too large, by up to a factor of 2 halfway between two grid
  points.
- `grid_correlation = :none`: every grid point is a simulation of its own. The
  variances are added with the squares of the interpolation weights.

At a grid point both give the variance of that grid point.

!!! warning "The parameters of the grid need a large simulation"
    The variance describes how much the spectrum fluctuates at given values of the
    parameters. It does not describe the fluctuations of the difference between
    neighbouring grid points, and this difference is what tells the fit how the
    spectrum changes with a parameter of the grid. So with a simulation that is not
    much larger than the data, the interval of a grid parameter can still come out too
    narrow, the more so the finer the grid. In tests with the model of the
    [FCCD tutorial](tutorial_fccd.md), the intervals had the expected coverage
    with a simulation ten times the size of the data, and too little with a simulation
    of the size of the data on a fine grid.

### Bins without simulated events

In a bin where a simulation has no event, its prediction is exactly zero with no
uncertainty. This is right where the source does not contribute, for example above the
end of its spectrum. It is wrong where the simulation is just too small: the bin can
then hide up to about one simulated event, which may stand for many counts in the data.
[`check_mc_stat`](@ref) finds these bins for given parameters, for example the best
fit, and prints a warning. Its criterion is a rule of thumb: it flags an empty bin when
one simulated event would be worth more than half the statistical uncertainty of the
bin.

```julia
check_mc_stat(model, best_fit)
```

If it warns, use wider bins where the simulation is sparse (see [Binning](binning.md))
or simulate more events.

## Simultaneous fits

`build_likelihood` handles one measured spectrum and one model. Spectra measured
independently, for example by two detectors or two detector types, can still be fitted
together. Their counts are independent, so the log-likelihood of all of them is the sum
of the log-likelihoods of each spectrum ``s``:

```math
\ln L = \sum_s \ln L_s
```

Build a model and a likelihood for each spectrum, and combine them with
`joint_likelihood` of BAT.jl, which adds their log-likelihoods:

```julia
using BAT

likelihood_a = build_likelihood(get_counts(data_a, bin_edges_a), model_a)
likelihood_b = build_likelihood(get_counts(data_b, bin_edges_b), model_b)

likelihood = joint_likelihood(likelihood_a, likelihood_b)
```

`likelihood` is used like any other, for example in a `PosteriorMeasure` of BAT.jl. All
the models get the same named tuple of parameters, and each reads only those it needs:
- a component with the same name in two models has one activity, shared by both
  spectra. Components with different names, for example a flat background for each
  detector, have their own parameters
- each model has its own binning, energy range and `norm`, for example
  the livetime of each detector
- `get_priors` estimates ranges from one spectrum at a time. A parameter of several
  spectra needs one range, for example the widest of them

The tutorial [Simultaneous fits](tutorial_simultaneous.md) shows a complete
example.
