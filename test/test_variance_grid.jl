using DensityInterface
using ForwardDiff
using LegendHDF5IO
using Refit
using StatsBase
using Test

@testset "get_variance" begin
    edges = 0.0:1000.0:3000.0
    v0 = Histogram(edges, [4.0, 0.0, 9.0])
    v1 = Histogram(edges, [16.0, 0.0, 1.0])
    variance = GeneralisedHistogram([v0, v1], :x => 0.0:1.0:1.0)

    # at a grid point both are the variance of that grid point
    for correlation in (:full, :none)
        @test get_variance(variance, (x = 0.0,); correlation) ≈ v0.weights
        @test get_variance(variance, (x = 1.0,); correlation) ≈ v1.weights
    end
    @test get_variance(variance, (x = 0.3,)) ==
          get_variance(variance, (x = 0.3,); correlation = :full)

    # in between: the standard deviations are interpolated and squared, or the variances
    # are added with the squares of the weights
    for t in (0.25, 0.5, 0.9)
        full = get_variance(variance, (x = t, other = 1.0); correlation = :full)
        none = get_variance(variance, (x = t,); correlation = :none)
        @test full ≈ ((1 - t) .* [2.0, 0.0, 3.0] .+ t .* [4.0, 0.0, 1.0]) .^ 2
        @test none ≈ (1 - t)^2 .* v0.weights .+ t^2 .* v1.weights
        # full correlation is the larger one, by at most a factor of 2
        @test all(none .<= full .<= 2 .* none .+ 1e-12)
    end
    # equal variances: unchanged with full correlation, halved in the middle without
    same = GeneralisedHistogram([v0, v0], :x => 0.0:1.0:1.0)
    @test get_variance(same, (x = 0.5,)) ≈ v0.weights
    @test get_variance(same, (x = 0.5,); correlation = :none) ≈ v0.weights ./ 2

    # two parameters: the four corners of the cell
    grid = GeneralisedHistogram(
        [Histogram(edges, fill(Float64(i * j)^2, 3)) for i = 1:2, j = 1:3],
        :a => 0.0:1.0:1.0,
        :b => 0.0:0.5:1.0,
    )
    # sqrt(variance) = i * j is linear in both, so with full correlation the interpolated
    # standard deviation is (1 + a) * (1 + 2 b)
    @test get_variance(grid, (a = 0.3, b = 0.7)) ≈ fill((1.3 * 2.4)^2, 3)
    w = [0.7 * 0.6, 0.3 * 0.6, 0.7 * 0.4, 0.3 * 0.4]
    @test get_variance(grid, (a = 0.3, b = 0.7); correlation = :none) ≈
          fill(sum(w .^ 2 .* [4.0, 16.0, 9.0, 36.0]), 3)

    @test_throws DomainError get_variance(variance, (x = 1.5,))
    @test_throws ArgumentError get_variance(variance, (x = 0.5,); correlation = :half)
    @inferred get_variance(variance, (x = 0.5,))
    # derivatives with respect to the parameter
    for correlation in (:full, :none)
        f(x) = sum(get_variance(variance, (x = x,); correlation))
        @test ForwardDiff.derivative(f, 0.4) ≈ (f(0.4 + 1e-6) - f(0.4 - 1e-6)) / 2e-6 rtol =
            1e-6
    end
end

@testset "read_generalised_pdf with variance" begin
    file = joinpath(@__DIR__, "test_files", "fccd", "templates.lh5")
    raw = read_generalised_hist("pdf/geds", file)
    n_primaries = Refit.read_scalar("nr_sim_events", file)

    both = read_generalised_pdf(file; groups = "pdf/geds", variance = true)
    @test keys(both) == (:pdf, :variance)
    plain = read_generalised_pdf(file; groups = "pdf/geds")
    @test both.pdf.counts == plain.counts
    @test both.variance isa GeneralisedHistogram
    @test both.variance.grid == plain.grid
    @test both.variance.bin_edges == plain.bin_edges
    # a bin with n events has the variance n, and n / N^2 per primary
    @test all(both.variance.counts .≈ map(c -> c ./ n_primaries^2, raw.counts))

    # a weight is squared, and without the number of primaries the variance is the counts
    both = read_generalised_pdf(file; groups = "pdf/geds", weights = [0.5], variance = true)
    @test all(both.variance.counts .≈ map(c -> 0.25 .* c ./ n_primaries^2, raw.counts))
    both = read_generalised_pdf(
        file;
        groups = "pdf/geds",
        n_prim_field = nothing,
        variance = true,
    )
    @test both.variance.counts == raw.counts

    # several files: the squares of the normalised weights. The same file twice with
    # weights 3 and 1: (0.75^2 + 0.25^2) times the variance of one
    copy = tempname() * ".lh5"
    cp(file, copy)
    files = Dict(file => 3.0, copy => 1.0)
    both = read_generalised_pdf(files; groups = "pdf/geds", variance = true)
    @test all(both.pdf.counts .≈ plain.counts)
    @test all(
        both.variance.counts .≈
        map(c -> (0.75^2 + 0.25^2) .* c ./ n_primaries^2, raw.counts),
    )
    @test all(read_generalised_pdf(files; groups = "pdf/geds").counts .≈ plain.counts)
end

@testset "forward model with the variance of a generalised histogram" begin
    edges = 0.0:1000.0:4000.0
    shape(x) = Histogram(edges, [10.0, 20.0, 30.0, 40.0] .+ x .* [40.0, 20.0, 0.0, -20.0])
    spread(x) = Histogram(edges, [1.0, 4.0, 9.0, 16.0] .+ x .* [3.0, 0.0, 7.0, -12.0])
    grid = 0.0:0.5:1.0
    gh = GeneralisedHistogram([shape(x) for x in grid], :x => grid)
    ghv = GeneralisedHistogram([spread(x) for x in grid], :x => grid)
    h = Histogram(edges, [5.0, 4.0, 3.0, 2.0])
    v = Histogram(edges, [0.5, 0.4, 0.3, 0.2])
    components = Dict(:g => (pdf = gh, variance = ghv), :h => (pdf = h, variance = v))
    kwargs = (e_low = 0, e_high = 4000, norm = 0.5)
    p = (g = 2.0, h = 3.0, x = 0.3)

    plain, _ = build_forward_model(Dict(:g => gh, :h => h); kwargs...)
    for correlation in (:full, :none)
        model, _ =
            build_forward_model(components; kwargs..., grid_correlation = correlation)
        @test model(p) == plain(p)
        pred = model(p, Val(:with_variance))
        @test pred.counts == plain(p)
        @test pred.variance ≈
              (2.0 * 0.5)^2 .* get_variance(ghv, p; correlation) .+
              (3.0 * 0.5)^2 .* v.weights
        @inferred model(p, Val(:with_variance))
    end
    # the default is full correlation
    model, _ = build_forward_model(components; kwargs...)
    full, _ = build_forward_model(components; kwargs..., grid_correlation = :full)
    @test model(p, Val(:with_variance)) == full(p, Val(:with_variance))
    @test_throws ArgumentError build_forward_model(components; grid_correlation = :half)

    # merged bins add their variances at every grid point, before the interpolation
    model, e = build_forward_model(components; e_low = 0, e_high = 4000, binning = 2)
    merged = GeneralisedHistogram(
        [Histogram(0.0:2000.0:4000.0, get_counts(spread(x), e)) for x in grid],
        :x => grid,
    )
    @test model(p, Val(:with_variance)).variance ≈
          2.0^2 .* get_variance(merged, p) .+ 3.0^2 .* get_counts(v, e)

    # an analytic function and an activity function, and two components of one grid
    g(E, q) = 1 + q.s * E / 1000
    shared = Dict(
        :g => (pdf = gh, variance = ghv, analytic = g),
        :g_cut => (pdf = gh, variance = ghv, activity = q -> q.g * q.f),
    )
    model, e = build_forward_model(shared; e_low = 0, e_high = 4000)
    q = (g = 2.0, f = 0.25, s = 0.2, x = 0.8)
    pred = model(q, Val(:with_variance))
    @test pred.counts == model(q)
    centres = (e.low .+ e.high) ./ 2
    @test pred.variance ≈ (2.0 .* g.(centres, Ref(q)) .+ 0.5) .^ 2 .* get_variance(ghv, q)

    # the likelihood and its gradient, inside a grid cell
    counts = [30.0, 45.0, 50.0, 60.0]
    model, _ = build_forward_model(components; e_low = 0, e_high = 4000)
    likelihood = build_likelihood(counts, model; likelihood = :ms)
    pred = model(p, Val(:with_variance))
    @test logdensityof(likelihood, p) ≈
          mc_stat_likelihood(counts, pred.counts, pred.variance)
    names = keys(p)
    f(u) = logdensityof(likelihood, NamedTuple{names}(Tuple(u)))
    u0 = collect(values(p))
    step(i) = 1e-6 .* (eachindex(u0) .== i)
    finite_differences =
        [(f(u0 .+ step(i)) - f(u0 .- step(i))) / 2e-6 for i in eachindex(u0)]
    @test ForwardDiff.gradient(f, u0) ≈ finite_differences rtol = 1e-5

    # invalid variances
    other_grid = GeneralisedHistogram([spread(x) for x in grid], :x => 0.0:1.0:2.0)
    other_bins = GeneralisedHistogram(
        [Histogram(0.0:500.0:2000.0, spread(x).weights) for x in grid],
        :x => grid,
    )
    negative =
        GeneralisedHistogram([Histogram(edges, fill(-1.0, 4)) for _ in grid], :x => grid)
    for bad in (other_grid, other_bins, negative, v)
        @test_throws ArgumentError build_forward_model(
            Dict(:g => (pdf = gh, variance = bad)),
        )
    end
    @test_throws ArgumentError build_forward_model(Dict(:h => (pdf = h, variance = ghv)))

    # priors are found as without the variance
    data = Histogram(edges, [70.0, 60.0, 50.0, 40.0])
    @test get_priors(components, data; e_low = 0, e_high = 4000) ==
          get_priors(Dict(:g => gh, :h => h), data; e_low = 0, e_high = 4000)

    # check_mc_stat: a grid is empty in a bin where it is at the grid points around the
    # parameter values
    sparse(x) = Histogram(edges, x < 0.75 ? [0.0, 2.0, 0.0, 2.0] : [2.0, 2.0, 0.0, 2.0])
    events = GeneralisedHistogram([sparse(x) for x in grid], :x => grid)
    model, _ = build_forward_model(
        Dict(
            :g => (pdf = events, variance = events),
            :flat => (analytic = (E, q) -> 0.001,),
        );
        e_low = 0,
        e_high = 4000,
    )
    report = only(
        @test_logs (:warn, r"g: the simulation has no events in 2 bin") check_mc_stat(
            model,
            (g = 5.0, x = 0.2),
        )
    )
    @test report.event_weight ≈ 5.0
    @test report.flagged_bins == [1, 3]
    # between the last two grid points the first bin has events at one of them
    report = only(@test_logs (:warn,) check_mc_stat(model, (g = 5.0, x = 0.8)))
    @test report.flagged_bins == [3]
end
