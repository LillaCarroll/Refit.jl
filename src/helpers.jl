# Convenience functions for common models. They are optional: they make some models
# simpler to write, and are not needed to use the rest of the package.

"""
    sum_constrained_activities(total, sources)

The activity functions of `sources` whose activities add up to the fit parameter
`total`. Each source has a weight, the fit parameter `w_<source>`, and the activity
`total * w_<source> / sum(w)`. Only the ratios of the weights matter.

Returns a `Dict` from the name of each source to its activity, in the units of `total`,
as a function `p -> ...` of the fit parameters. Give it as the `activity` of the
component of that source in the dictionary of [`build_forward_model`](@ref):

```julia
activity = sum_constrained_activities(:K42_total, [:K42_nplus, :K42_pplus])
components[:K42_nplus] = (pdf = h_nplus, activity = activity[:K42_nplus])
components[:K42_pplus] = (pdf = h_pplus, activity = activity[:K42_pplus])
```

The fit parameters are then `K42_total`, `w_K42_nplus` and `w_K42_pplus`.
[`get_priors`](@ref) skips components with an activity function, so these parameters
need priors by hand, for example `0 .. 1` for each weight. The same functions give the
activity of each source from the posterior samples, for example `activity[:K42_nplus](best)`.

A small number (1e-7) is added to the sum of the weights, so that the activities stay
finite when all weights are 0.
"""
function sum_constrained_activities(total::Symbol, sources::AbstractVector{Symbol})
    weight = (p, s) -> getproperty(p, Symbol("w_", s))
    weight_sum = p -> sum(weight(p, s) for s in sources) + 1e-7
    return Dict(
        s => (p -> getproperty(p, total) * weight(p, s) / weight_sum(p)) for s in sources
    )
end

"""
    scale_component(component, g; activity = nothing)

Multiply the spectrum of a `component` of [`build_forward_model`](@ref), in any of its
forms, by `g(E, params)`: a function of the energy `E` in keV and of the fit parameters.
For example the efficiency of a cut, or the fraction of the events that a cut moves to
another spectrum. An `analytic` function that the component already has is kept, and
multiplied by `g`.

The activity of the component is kept. A component that has no `activity` function (a
`Histogram`, or a `GeneralisedHistogram`) gets `activity` if it is given. Its activity
is otherwise the fit parameter with the name of the component. Give `activity` when the
scaled component is stored under another name, for example
`activity = p -> p.K42_holder`. A `variance` of the component is kept as it is: the
scaled component and the original are then treated as one simulation by the variance of
[`build_forward_model`](@ref).

```julia
components[:K42_holder_lar_ineff] =
    scale_component(components[:K42_holder], (E, p) -> p.lar_ineff; activity = p -> p.K42_holder)
```
"""
function scale_component(component, g::Function; activity = nothing)
    spec = _component_spec(component)
    old = spec.analytic
    analytic = isnothing(old) ? g : (E, p) -> old(E, p) * g(E, p)
    isnothing(spec.pdf) && return (; analytic)
    scaled = (pdf = spec.pdf, activity = something(spec.activity, Some(activity)), analytic)
    return isnothing(spec.variance) ? scaled : (; scaled..., variance = spec.variance)
end
