using DensityInterface
using ForwardDiff
using LegendHDF5IO
using Refit
using StatsBase
using Test

@testset "read_pdf with variance" begin
    source = joinpath(@__DIR__, "test_files", "test_histograms.lh5")
    binning = lh5open(f -> f["hist/binning/axis_0"], source, "r")
    n_bins = length(read_hist("hist", source).weights)
    # numbers of simulated events in two groups
    n1 = Float64.(mod.(1:n_bins, 7))
    n2 = Float64.(mod.(3 .* (1:n_bins), 5))

    files = [tempname() * ".lh5" for _ = 1:2]
    for (file, scale, n_prim) in zip(files, [1, 2], [1000, 500])
        lh5open(file, "w") do f
            f["pdf/mul_surv/binning/axis_0"] = binning
            f["pdf/mul_surv/weights"] = scale .* n1
            f["pdf/mul_other/binning/axis_0"] = binning
            f["pdf/mul_other/weights"] = scale .* n2
            f["nr_sim_events"] = n_prim
        end
    end
    file = files[1]

    # the spectrum is the same with and without the variance
    both = read_pdf(file; variance = true)
    @test keys(both) == (:pdf, :variance)
    @test both.pdf == read_pdf(file)
    @test both.variance isa Histogram
    @test both.variance.edges == both.pdf.edges
    # a bin with n events has the variance n, and n / N^2 per primary
    @test both.variance.weights ≈ n1 ./ 1000^2

    # groups add their variances, each times the square of its weight
    groups = ["pdf/mul_surv", "pdf/mul_other"]
    both = read_pdf(file; groups, variance = true)
    @test both.pdf == read_pdf(file; groups)
    @test both.variance.weights ≈ (n1 .+ n2) ./ 1000^2
    both = read_pdf(file; groups, weights = [0.7, 0.3], variance = true)
    @test both.pdf == read_pdf(file; groups, weights = [0.7, 0.3])
    @test both.variance.weights ≈ (0.7^2 .* n1 .+ 0.3^2 .* n2) ./ 1000^2

    # no division by the number of primaries
    both = read_pdf(file; n_prim_field = nothing, variance = true)
    @test both.pdf.weights == n1
    @test both.variance.weights == n1

    # several files: the normalised weights 0.75 and 0.25, squared for the variance
    weighted = Dict(files[1] => 3.0, files[2] => 1.0)
    both = read_pdf(weighted; variance = true)
    @test both.pdf == read_pdf(weighted)
    @test both.variance.weights ≈ 0.75^2 .* n1 ./ 1000^2 .+ 0.25^2 .* (2 .* n1) ./ 500^2
    # the spectrum of many events has the relative uncertainty 1 / sqrt(events)
    i = argmax(n1)
    @test sqrt(read_pdf(file; variance = true).variance.weights[i]) /
          read_pdf(file).weights[i] ≈ 1 / sqrt(n1[i])

    # negative counts are not numbers of events
    negative = tempname() * ".lh5"
    lh5open(negative, "w") do f
        f["pdf/mul_surv/binning/axis_0"] = binning
        f["pdf/mul_surv/weights"] = -n1
        f["nr_sim_events"] = 10
    end
    @test_throws ArgumentError read_pdf(negative; variance = true)
    @test read_pdf(negative).weights ≈ -n1 ./ 10
end

@testset "forward model with variance" begin
    edges = 0.0:1000.0:5000.0
    h1 = Histogram(edges, [1.0, 2.0, 3.0, 4.0, 5.0])
    v1 = Histogram(edges, [0.1, 0.2, 0.3, 0.4, 0.5])
    h2 = Histogram(edges, [10.0, 20.0, 30.0, 40.0, 50.0])
    v2 = Histogram(edges, [1.0, 0.0, 2.0, 0.5, 3.0])
    components = Dict(:a => (pdf = h1, variance = v1), :b => (pdf = h2, variance = v2))
    kwargs = (e_low = 1000, e_high = 4000, norm = 2e-3)
    fm, bin_edges = build_forward_model(components; kwargs...)
    p = (a = 3.0, b = 0.5)

    # the prediction is not changed by the variances: the same numbers as without them
    plain, plain_edges = build_forward_model(Dict(:a => h1, :b => h2); kwargs...)
    @test bin_edges == plain_edges
    @test fm(p) == plain(p)
    @test fm(p, Val(:by_component)) == plain(p, Val(:by_component))
    pred = fm(p, Val(:with_variance))
    @test keys(pred) == (:counts, :variance)
    @test pred.counts == fm(p)
    # (activity * norm)^2 times the variance of the simulated spectrum, summed
    @test pred.variance ≈
          (3.0 * 2e-3)^2 .* [0.2, 0.3, 0.4] .+ (0.5 * 2e-3)^2 .* [0.0, 2.0, 0.5]
    @inferred fm(p, Val(:with_variance))
    @test fm((b = 0.5, a = 3.0), Val(:with_variance)) == pred

    # a model without variances predicts exactly
    exact = plain(p, Val(:with_variance))
    @test exact.counts == plain(p)
    @test exact.variance == zeros(3)
    # a component without a variance is exact, the others are not
    mixed, _ =
        build_forward_model(Dict(:a => (pdf = h1, variance = v1), :b => h2); kwargs...)
    @test mixed(p, Val(:with_variance)).counts == plain(p)
    @test mixed(p, Val(:with_variance)).variance ≈ (3.0 * 2e-3)^2 .* [0.2, 0.3, 0.4]

    # a generalised histogram has no variance yet and is treated as exact, next to a
    # histogram with a variance: on its own, and with an analytic function
    grid = GeneralisedHistogram([h2, h1], :x => 0.0:1.0:1.0)
    with_grid = Dict(
        :a => (pdf = h1, variance = v1),
        :g => grid,
        :g_scaled => (pdf = grid, activity = q -> q.g, analytic = (E, q) -> q.f),
    )
    grid_model, _ = build_forward_model(with_grid; e_low = 0, e_high = 5000)
    q = (a = 3.0, g = 0.5, f = 0.2, x = 0.3)
    pred = grid_model(q, Val(:with_variance))
    @test pred.counts == grid_model(q)
    @test pred.variance ≈ 3.0^2 .* v1.weights
    @inferred grid_model(q, Val(:with_variance))

    # merged bins add their variances
    for binning in (2, [0.0, 1000.0, 3000.0, 5000.0], [[0, 1000, 2000], [3000, 5000]])
        merged, merged_edges =
            build_forward_model(components; e_low = 0, e_high = 5000, binning)
        expected =
            get_counts(v1, merged_edges) .* 3.0^2 .+ get_counts(v2, merged_edges) .* 0.5^2
        @test merged(p, Val(:with_variance)).variance ≈ expected
        @test merged(p, Val(:with_variance)).counts == merged(p)
    end

    # an activity function and an analytic function multiply the counts, and their square
    # the variance. An analytic component with no simulation has no variance
    g(E, q) = 1 + q.s * E / 1000
    full = Dict(
        :a => (pdf = h1, variance = v1),
        :b => (pdf = h2, variance = v2, activity = q -> 2 * q.c, analytic = g),
        :flat => (analytic = (E, q) -> q.bkg,),
    )
    q = (a = 3.0, c = 0.25, s = 0.2, bkg = 0.004)
    for points_per_bin in (1, 4)
        model, e = build_forward_model(full; e_low = 0, e_high = 5000, points_per_bin)
        pred = model(q, Val(:with_variance))
        @test pred.counts == model(q)
        centres = (e.low .+ e.high) ./ 2
        # g is linear in the energy, so its average over a bin is its value at the centre
        @test pred.variance ≈
              3.0^2 .* v1.weights .+ (0.5 .* g.(centres, Ref(q))) .^ 2 .* v2.weights
        @inferred model(q, Val(:with_variance))
    end

    # two components of one simulation, with the same variance histogram: their factors
    # are added before they are squared
    shared = Dict(
        :a => (pdf = h1, variance = v1),
        :a_cut => (pdf = h1, variance = v1, activity = q -> q.a * q.f),
        :b => (pdf = h2, variance = v2),
    )
    model, _ = build_forward_model(shared; e_low = 0, e_high = 5000)
    q = (a = 3.0, b = 0.5, f = 0.2)
    pred = model(q, Val(:with_variance))
    @test pred.counts == model(q)
    @test pred.variance ≈ (3.0 + 0.6)^2 .* v1.weights .+ 0.5^2 .* v2.weights
    # with an analytic function: 1 - f of the events in one, f in the other
    split = Dict(
        :a => scale_component((pdf = h1, variance = v1), (E, q) -> 1 - q.f),
        :a_cut => scale_component(
            (pdf = h1, variance = v1),
            (E, q) -> q.f;
            activity = q -> q.a,
        ),
    )
    model, _ = build_forward_model(split; e_low = 0, e_high = 5000)
    pred = model((a = 3.0, f = 0.2), Val(:with_variance))
    @test pred.counts ≈ 3.0 .* h1.weights
    @test pred.variance ≈ 3.0^2 .* v1.weights
    # the same numbers in another histogram are another simulation
    copied = Dict(
        :a => (pdf = h1, variance = v1),
        :a_cut => (pdf = h1, variance = deepcopy(v1), activity = q -> q.a * q.f),
    )
    model, _ = build_forward_model(copied; e_low = 0, e_high = 5000)
    @test model((a = 3.0, f = 0.2), Val(:with_variance)).variance ≈
          (3.0^2 + 0.6^2) .* v1.weights

    # scale_component keeps the variance, and only then has the key
    scaled = scale_component((pdf = h1, variance = v1), (E, q) -> q.f)
    @test scaled.variance === v1
    @test !haskey(scale_component(h1, (E, q) -> q.f), :variance)

    # invalid variances
    other_bins = Histogram(0.0:500.0:2500.0, [0.1, 0.2, 0.3, 0.4, 0.5])
    @test_throws ArgumentError build_forward_model(
        Dict(:a => (pdf = h1, variance = other_bins)),
    )
    @test_throws ArgumentError build_forward_model(
        Dict(:a => (pdf = h1, variance = Histogram(edges, [0.1, -0.2, 0.3, 0.4, 0.5]))),
    )
    @test_throws ArgumentError build_forward_model(
        Dict(:a => (pdf = h1, variance = [0.1, 0.2, 0.3, 0.4, 0.5])),
    )
    @test_throws ArgumentError build_forward_model(
        Dict(:flat => (analytic = (E, q) -> 1.0, variance = v1));
        edges,
    )
    gh = GeneralisedHistogram([h1, h2], :x => 0.0:1.0:1.0)
    @test_throws ArgumentError build_forward_model(Dict(:g => (pdf = gh, variance = v1)))

    # priors are found as for a histogram
    data = Histogram(edges, [7.0, 2.0, 3.0, 5.0, 1.0])
    @test get_priors(components, data; e_low = 0, e_high = 5000) ==
          get_priors(Dict(:a => h1, :b => h2), data; e_low = 0, e_high = 5000)

    # the sum of models adds counts and variances
    total = summed_model([fm, mixed])
    @test total(p, Val(:with_variance)).counts == total(p)
    @test total(p, Val(:with_variance)).variance ≈
          fm(p, Val(:with_variance)).variance .+ mixed(p, Val(:with_variance)).variance
end

@testset "build_likelihood with mc_stat" begin
    edges = 0.0:1000.0:5000.0
    h1 = Histogram(edges, [1.0, 2.0, 3.0, 4.0, 5.0])
    v1 = Histogram(edges, [0.1, 0.2, 0.3, 0.4, 0.5])
    h2 = Histogram(edges, [5.0, 4.0, 3.0, 2.0, 1.0])
    v2 = Histogram(edges, [0.5, 0.0, 0.3, 0.2, 0.1])
    components = Dict(
        :a => (pdf = h1, variance = v1),
        :b => (
            pdf = h2,
            variance = v2,
            activity = p -> 2 * p.c,
            analytic = (E, p) -> 1 + p.s * E / 1000,
        ),
        :flat => (analytic = (E, p) -> p.bkg,),
    )
    model, _ = build_forward_model(components; e_low = 0, e_high = 5000, norm = 0.5)
    counts = [20.0, 25.0, 30.0, 30.0, 35.0]
    p = (a = 3.0, c = 1.5, s = 0.2, bkg = 0.004)

    # the default is the Poisson likelihood, as before
    @test logdensityof(build_likelihood(counts, model), p) ==
          poisson_likelihood(counts, model(p))
    @test logdensityof(build_likelihood(counts, model; likelihood = :poisson), p) ==
          poisson_likelihood(counts, model(p))

    likelihood = build_likelihood(counts, model; likelihood = :ms)
    pred = model(p, Val(:with_variance))
    @test logdensityof(likelihood, p) ≈
          mc_stat_likelihood(counts, pred.counts, pred.variance)
    @test logdensityof(likelihood, p) != poisson_likelihood(counts, model(p))
    @inferred logdensityof(likelihood, p)

    # :eff is the effective likelihood
    effective = build_likelihood(counts, model; likelihood = :eff)
    @test logdensityof(effective, p) ≈
          mc_stat_likelihood(counts, pred.counts, pred.variance; method = :eff)
    @test logdensityof(effective, p) != logdensityof(likelihood, p)
    @inferred logdensityof(effective, p)
    @test_throws ArgumentError build_likelihood(counts, model; likelihood = :other)

    # a region where the simulated spectra are empty and only an analytic component
    # contributes, like the region of the alphas in a background fit: these bins have no
    # variance, and exactly their Poisson likelihood
    low = Histogram(edges, [1.0, 2.0, 3.0, 0.0, 0.0])
    low_variance = Histogram(edges, [0.1, 0.2, 0.3, 0.0, 0.0])
    with_alphas = Dict(
        :a => (pdf = low, variance = low_variance),
        :alphas => (analytic = (E, p) -> p.bkg,),
    )
    alpha_model, _ = build_forward_model(with_alphas; e_low = 0, e_high = 5000)
    alpha_pred = alpha_model(p, Val(:with_variance))
    @test alpha_pred.variance[4:5] == [0.0, 0.0]
    @test all(>(0), alpha_pred.counts[4:5])
    for kind in (:ms, :eff)
        in_all_bins(c) =
            logdensityof(build_likelihood(c, alpha_model; likelihood = kind), p)
        # changing the counts of the last two bins changes the likelihood by as much as
        # it changes the Poisson likelihood
        change =
            in_all_bins([20.0, 25.0, 30.0, 7.0, 2.0]) -
            in_all_bins([20.0, 25.0, 30.0, 3.0, 9.0])
        @test change ≈
              poisson_likelihood([7.0, 2.0], alpha_pred.counts[4:5]) -
              poisson_likelihood([3.0, 9.0], alpha_pred.counts[4:5])
    end
    # a model that predicts nothing in a bin, with or without counts in it
    nothing_there, _ = build_forward_model(
        Dict(:a => (pdf = low, variance = low_variance));
        e_low = 0,
        e_high = 5000,
    )
    for kind in (:ms, :eff),
        c in ([20.0, 25.0, 30.0, 0.0, 0.0], [20.0, 25.0, 30.0, 2.0, 0.0])

        value = logdensityof(build_likelihood(c, nothing_there; likelihood = kind), p)
        @test isfinite(value)
        @test value - logdensityof(build_likelihood(c, nothing_there), p) ≈
              mc_stat_likelihood(
            c[1:3],
            3.0 .* low.weights[1:3],
            9.0 .* low_variance.weights[1:3];
            method = kind,
        ) - poisson_likelihood(c[1:3], 3.0 .* low.weights[1:3])
    end

    # without variances it is the Poisson likelihood
    exact, _ = build_forward_model(
        Dict(:a => h1, :b => (pdf = h2, activity = p -> 2 * p.c));
        e_low = 0,
        e_high = 5000,
    )
    @test logdensityof(build_likelihood(counts, exact; likelihood = :ms), p) ==
          poisson_likelihood(counts, exact(p))

    # the gradient with ForwardDiff against finite differences
    names = keys(p)
    f(v) = logdensityof(likelihood, NamedTuple{names}(Tuple(v)))
    v0 = collect(values(p))
    gradient = ForwardDiff.gradient(f, v0)
    step(i) = 1e-6 .* (eachindex(v0) .== i)
    finite_differences =
        [(f(v0 .+ step(i)) - f(v0 .- step(i))) / 2e-6 for i in eachindex(v0)]
    @test gradient ≈ finite_differences rtol = 1e-5

    wrong_length = build_likelihood([1.0, 2.0], model; likelihood = :ms)
    @test_throws DimensionMismatch logdensityof(wrong_length, p)
end

@testset "check_mc_stat" begin
    edges = 0.0:1000.0:5000.0
    # a simulation of 40 events of weight 0.25 per primary unit, empty in two bins, and a
    # large one of weight 0.001, empty in one bin
    n_small = [10.0, 0.0, 20.0, 0.0, 10.0]
    n_large = [4000.0, 3000.0, 0.0, 2000.0, 1000.0]
    small = (
        pdf = Histogram(edges, 0.25 .* n_small),
        variance = Histogram(edges, 0.25^2 .* n_small),
    )
    large = (
        pdf = Histogram(edges, 0.001 .* n_large),
        variance = Histogram(edges, 0.001^2 .* n_large),
    )
    model, _ = build_forward_model(
        Dict(:small => small, :large => large, :flat => (analytic = (E, p) -> p.bkg,));
        e_low = 0,
        e_high = 5000,
        norm = 2,
    )
    p = (small = 8.0, large = 3.0, bkg = 0.001)

    # one event of the small simulation is 8 * 2 * 0.25 = 4 counts, of the large one
    # 3 * 2 * 0.001 = 0.006 counts. The prediction in the empty bins of the small one is
    # 19 and 13 counts: 4 is more than half of sqrt(20) and of sqrt(14)
    report =
        @test_logs (:warn, r"small: the simulation has no events in 2 bin") check_mc_stat(
            model,
            p,
        )
    @test length(report) == 2
    by_name = Dict(only(r.components) => r for r in report)
    @test by_name[:small].event_weight ≈ 4.0
    @test by_name[:small].empty_bins == 2
    @test by_name[:small].flagged_bins == [2, 4]
    @test by_name[:large].event_weight ≈ 0.006
    @test by_name[:large].empty_bins == 1
    @test isempty(by_name[:large].flagged_bins)

    # a smaller activity, or a larger threshold: no bin is flagged and nothing is printed
    quiet = @test_logs check_mc_stat(model, (small = 0.5, large = 3.0, bkg = 0.001))
    @test all(r -> isempty(r.flagged_bins), quiet)
    @test all(
        r -> isempty(r.flagged_bins),
        @test_logs check_mc_stat(model, p; threshold = 2)
    )
    @test_throws ArgumentError check_mc_stat(model, p; threshold = 0)

    # the weight of an event follows the analytic function, bin by bin, and components
    # of one simulation are counted together
    shared = Dict(
        :small => scale_component(small, (E, q) -> 1 - q.f),
        :small_cut => scale_component(small, (E, q) -> q.f; activity = q -> q.small),
        :large => (; large..., analytic = (E, q) -> E / 1000),
    )
    model, _ = build_forward_model(shared; e_low = 0, e_high = 5000, norm = 2)
    q = (small = 8.0, large = 3.0, f = 0.3)
    report =
        @test_logs (:warn, r"small, small_cut: the simulation has no events") check_mc_stat(
            model,
            q,
        )
    by_name = Dict(Tuple(r.components) => r for r in report)
    @test by_name[(:small, :small_cut)].event_weight ≈ 4.0
    @test by_name[(:small, :small_cut)].flagged_bins == [2, 4]
    @test by_name[(:large,)].event_weight ≈ 0.006 * 4.5

    # a model without variances has nothing to check, and the model itself is unchanged
    plain, _ = build_forward_model(Dict(:small => small.pdf); e_low = 0, e_high = 5000)
    @test isempty(@test_logs check_mc_stat(plain, (small = 8.0,)))

    # the sum of models checks the simulations of all of them
    total = summed_model([model, model])
    report = @test_logs (:warn,) (:warn,) check_mc_stat(total, q)
    @test length(report) == 4
end
