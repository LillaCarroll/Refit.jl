module Refit

import BayesianBlocks
using DensityInterface
import HDF5
import Random
using SpecialFunctions: loggamma
import Distributions
using Distributions: Normal, Uniform, UnivariateDistribution, truncated
using IntervalSets
using OrderedCollections: OrderedDict
using StatsBase
import Unitful
using Unitful: @u_str, uconvert, ustrip
using ValueShapes: NamedTupleDist

include("hist_utils.jl")
include("generalised_hist.jl")
include("forward_model.jl")
include("likelihood.jl")
include("priors.jl")
include("io.jl")
include("simflow.jl")
include("activities.jl")
include("results.jl")
include("plots.jl")
include("pseudo_data.jl")
include("helpers.jl")

export rebin_hist, add_histograms, integrate_hist, get_counts, counts_to_histogram
export select_bins
export uniform_binning_with_peaks, bayesian_blocks_binning
export GeneralisedHistogram, get_weights, get_histogram, get_variance
export build_forward_model, scale_component
export sum_constrained_activities
export poisson_likelihood, mc_stat_likelihood, build_likelihood, check_mc_stat
export get_max_norm, get_max_activity, get_priors, build_prior_dist
export read_hist, read_pdf, read_generalised_hist, read_generalised_pdf
export SimProd, simids, pdf_file, has_pdf, pdf_groups, cut_groups, hpge_groups
export activity_prior, half_normal_limit, exponential_limit, lognormal_limit
export activity_priors, get_activity, background_index
export get_best_fit_histograms, get_posterior_bands, write_best_fit, write_parameter_values
export get_predicted_counts
export summed_model, sum_spectra
export normalised_poisson_residual
export plot_hist!,
    mark_blinded!, plot_residuals!, fit_axes, group_histograms, plot_posterior!
export plot_spectrum!, plot_posteriors!
export plot_best_fit, plot_parameter_posteriors
export generate_fake_data
end # module Refit
