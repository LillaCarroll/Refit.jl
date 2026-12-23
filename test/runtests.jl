using Aqua
using Refit
using Test

include("test_hist_utils.jl")
include("test_generalised_hist.jl")
include("test_forward_model.jl")
include("test_likelihood.jl")
include("test_mc_stat_likelihood.jl")
include("test_variance.jl")
include("test_variance_grid.jl")
include("test_priors.jl")
include("test_workflow.jl")
include("test_io.jl")
include("test_simflow.jl")
include("test_activities.jl")
include("test_results.jl")
include("test_pseudo_data.jl")
include("test_helpers.jl")
Aqua.test_all(Refit, persistent_tasks = false)
