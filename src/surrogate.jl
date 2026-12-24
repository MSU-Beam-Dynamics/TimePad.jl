# Learned replacements for sections of a simulation.
#
# A section maps the bunch at one time to the bunch at a later time. For every bunch the
# linear part of that map, self-field included, is computed by `linear_map`. The network adds
# the rest:
#
#     X_out = c_out + M · N⁻¹ · Φ(N (X_in - c_in))
#
# with the centroids c and the linear map M of this very bunch. N removes the correlation of
# each (q, p) pair and scales it to unit size. Φ is a stack of shears p += W ∇V(q),
# q += W ∇T(p), whose potentials depend on the settings, the charge and the moments of the
# bunch. N multiplies the area of plane i by 1/aᵢ and the diagonal W ∝ 1/aᵢ makes up for it,
# so what the network adds is symplectic, as the motion in given fields is. An untrained Φ is the
# identity.

"""
    SectionData

Training data for one section, made by [`section_data`](@ref). `inputs[i]` and
`outputs[i]` are `N×6` matrices of the same particles before and after the section,
`charges[i]` the bunch charge and `settings[:, i]` the values of `knobs`. To train a
model of your own, start from these arrays.
"""
struct SectionData{S<:Simulation}
    section::S
    knobs::Vector{Knob}
    settings::Matrix{Float64}
    charges::Vector{Float64}
    species::Species
    inputs::Vector{Matrix{Float64}}
    outputs::Vector{Matrix{Float64}}
end
Base.length(d::SectionData) = length(d.inputs)
Base.show(io::IO, d::SectionData) = print(io, "SectionData(", length(d), " bunches, knobs ", d.knobs, ")")
Base.getindex(d::SectionData, i::AbstractVector) =
    SectionData(d.section, d.knobs, d.settings[:, i], d.charges[i], d.species, d.inputs[i], d.outputs[i])

"""
    section_data(section, bunches; knobs=[], settings=zeros(0, n)) -> SectionData

Track every bunch through `section`, a [`Simulation`](@ref) usually made with
[`cut`](@ref), with `knobs` set to the column `settings[:, i]` for bunch `i`. Bunches are
tracked in parallel, or one after another if the section has a `device`. Give it bunches as they really arrive at the section, over the whole
range of upstream settings and charges that the surrogate will be used for.
"""
function section_data(section::Simulation, bunches::AbstractVector{Bunch}; knobs=Knob[],
                      settings::AbstractMatrix=zeros(length(knobs), length(bunches)))
    n = length(bunches)
    n > 0 || throw(ArgumentError("no bunches given"))
    size(settings) == (length(knobs), n) ||
        throw(DimensionMismatch("settings is $(size(settings)), expected $((length(knobs), n))"))
    species = bunches[1].species
    all(b -> b.species == species, bunches) || throw(ArgumentError("all bunches must be of one species"))
    outputs = Vector{Matrix{Float64}}(undef, n)
    keep = Vector{Vector{Bool}}(undef, n)
    serial = _change(section; threaded=false)
    function track(i; kw...)
        b, _ = propagate(bunches[i], with_knobs(serial, knobs, @view settings[:, i]); kw...)
        outputs[i] = b.X
        keep[i] = b.alive
    end
    if section.device === nothing
        Threads.@threads :dynamic for i in 1:n
            track(i)
        end
    else
        workspace = _workspace(serial, length(bunches[1]))
        foreach(i -> length(bunches[i]) == length(bunches[1]) ? track(i; workspace) : track(i), 1:n)
    end
    lost = sum(count(bunches[i].alive) - count(keep[i]) for i in 1:n) / sum(b -> count(b.alive), bunches)
    lost <= 0.005 || throw(ArgumentError(
        "$(round(100lost; digits=1))% of the particles are lost in this section; a surrogate cannot represent losses"))
    return SectionData(serial, collect(Knob, knobs), Matrix{Float64}(settings), [b.charge for b in bunches], species,
                       [bunches[i].X[keep[i], :] for i in 1:n], [outputs[i][keep[i], :] for i in 1:n])
end

# ── network ──────────────────────────────────────────────────────────────────

const NMOMENTS = 30     # 6 centroids, 6 log rms sizes, 15 correlations, 3 kurtoses

struct ShearNet
    ncontext::Int
    hidden::Int
    width::Int
    depth::Int
end
# Every shear has `width` features with amplitudes and offsets, a symmetric 3×3 matrix
# and a constant kick; all of these depend on the context.
_ncoef(n::ShearNet) = 2n.width + 9
_ntrunk(n::ShearNet) = n.hidden * (n.ncontext + 1)
_nlayer(n::ShearNet) = 3n.width + _ncoef(n) * (n.hidden + 1)
_nparameters(n::ShearNet) = _ntrunk(n) + n.depth * _nlayer(n)

function _initial_parameters(rng, n::ShearNet)
    theta = zeros(_nparameters(n))
    theta[1:n.hidden*n.ncontext] .= randn(rng, n.hidden * n.ncontext) ./ sqrt(n.ncontext)
    for l in 1:n.depth
        p = _ntrunk(n) + (l - 1) * _nlayer(n)
        theta[p+1:p+3n.width] .= randn(rng, 3n.width) .* 0.7
        p += 3n.width
        theta[p+n.width+1:p+2n.width] .= 3 .* rand(rng, n.width) .- 1.5     # offsets; amplitudes start at 0
    end
    return theta
end

@inline _activation(s) = s / sqrt(1 + s * s)

# Coefficients of all shears (columns of `coef`) for one context.
function condition!(coef, h, theta, context, n::ShearNet)
    nh, nx, nk = n.hidden, n.ncontext, _ncoef(n)
    @inbounds for i in 1:nh
        s = theta[nh*nx+i]
        for j in 1:nx
            s += theta[(j-1)*nh+i] * context[j]
        end
        h[i] = _activation(s)
    end
    @inbounds for l in 1:n.depth
        p = _ntrunk(n) + (l - 1) * _nlayer(n) + 3n.width
        for k in 1:nk
            coef[k, l] = theta[p+k]
        end
        for i in 1:nh
            hi = h[i]
            @simd for k in 1:nk
                coef[k, l] += theta[p+i*nk+k] * hi
            end
        end
    end
    return nothing
end

@inline function _shear(q1, q2, q3, theta, coef, l, n::ShearNet)
    w = n.width
    p = _ntrunk(n) + (l - 1) * _nlayer(n)
    f1, f2, f3 = 0.0, 0.0, 0.0
    @inbounds @simd for i in 1:w
        k1, k2, k3 = theta[p+i], theta[p+w+i], theta[p+2w+i]
        v = coef[i, l] * _activation(k1 * q1 + k2 * q2 + k3 * q3 + coef[w+i, l])
        f1 += k1 * v
        f2 += k2 * v
        f3 += k3 * v
    end
    @inbounds begin
        s11, s12, s13 = coef[2w+1, l], coef[2w+2, l], coef[2w+3, l]
        s22, s23, s33 = coef[2w+4, l], coef[2w+5, l], coef[2w+6, l]
        return (f1 + s11 * q1 + s12 * q2 + s13 * q3 + coef[2w+7, l], f2 + s12 * q1 + s22 * q2 + s23 * q3 + coef[2w+8, l],
                f3 + s13 * q1 + s23 * q2 + s33 * q3 + coef[2w+9, l])
    end
end

@inline function shears(v::SVector{6}, theta, coef, w::SVector{3,Float64}, n::ShearNet)
    x, px, y, py, z, pz = v
    for l in 1:n.depth
        if isodd(l)
            d1, d2, d3 = _shear(x, y, z, theta, coef, l, n)
            px += w[1] * d1
            py += w[2] * d2
            pz += w[3] * d3
        else
            d1, d2, d3 = _shear(px, py, pz, theta, coef, l, n)
            x += w[1] * d1
            y += w[2] * d2
            z += w[3] * d3
        end
    end
    return SVector(x, px, y, py, z, pz)
end

# ── surrogate ────────────────────────────────────────────────────────────────

"""
    Surrogate(data; width=32, depth=12, hidden=48, rng)

Surrogate of the section that `data` was made with. Untrained, it is the section's
[`linear_map`](@ref) for the bunch at hand; [`train!`](@ref) adds a nonlinear,
symplectic correction.

The bunch enters through its charge, its first and second moments, and the kurtosis along
x, y and z. So any number of particles will do, but distributions that agree in all of
these are treated alike.
"""
struct Surrogate
    net::ShearNet
    theta::Vector{Float64}
    knobs::Vector{Knob}
    species::Species
    t_in::Float64
    t_out::Float64
    center::Vector{Float64}             # normalisation of the context
    spread::Vector{Float64}
    lower::Vector{Float64}              # context covered by the training data
    upper::Vector{Float64}
    zspan::Tuple{Float64,Float64}
    fingerprint::UInt64
end
Base.show(io::IO, s::Surrogate) = print(io, "Surrogate(", length(s.theta), " parameters, knobs ", s.knobs, ", t = ", s.t_in, " … ", s.t_out, " s)")

function Surrogate(data::SectionData; width::Integer=32, depth::Integer=12, hidden::Integer=48, rng::AbstractRNG=Xoshiro(0))
    section = data.section
    n = length(data)
    contexts = zeros(NMOMENTS + 1 + length(data.knobs), n)
    variance = zeros(6)
    for i in 1:n
        center, sigma = zeros(6), zeros(6, 6)
        alive = fill(true, size(data.inputs[i], 1))
        bunch_moments!(center, sigma, data.inputs[i], alive)
        raw_context!((@view contexts[:, i]), center, sigma, data.inputs[i], alive, data.charges[i], @view data.settings[:, i])
        variance .+= diag(sigma) ./ n
    end
    center = vec(sum(contexts; dims=2)) ./ n
    # Moments fluctuate from bunch to bunch by sampling noise alone. Without a floor that
    # noise would be scaled up to the size of a real signal.
    noise = [0.1 .* sqrt.(variance); fill(0.05, 21); fill(0.3, 3); 0.02 * abs(center[NMOMENTS+1]);
             [0.01 * max(abs(c), 1e-12) for c in center[NMOMENTS+2:end]]]
    spread = max.(sqrt.(vec(sum(abs2, contexts .- center; dims=2)) ./ n), noise)
    lower, upper = vec(minimum(contexts; dims=2)), vec(maximum(contexts; dims=2))
    zs = [extrema(@view X[:, 5]) for X in Iterators.flatten((data.inputs, data.outputs))]
    zspan = (minimum(first, zs), maximum(last, zs))
    net = ShearNet(size(contexts, 1), hidden, width, depth)
    return Surrogate(net, _initial_parameters(rng, net), copy(data.knobs), data.species, section.plan.t0, tstop(section.plan),
                     center, spread, lower, upper, zspan, fingerprint(section, data.knobs, zspan))
end

# Everything a surrogate silently depends on: the elements acting on the beam in the
# section (with the knobs masked), the steps and the self-field model.
function fingerprint(sim::Simulation, knobs, zspan)
    h = hash((sim.plan.t0, sim.plan.dts, sim.spacecharge, sim.line.aperture))
    h = sim.cathode === nothing ? h : hash((sim.cathode.beta, sim.cathode.image, sim.cathode.zimage), h)
    h = foldl((h, w) -> _hash_effect(w, h), sim.wakes; init=h)
    sim.csr === nothing || (h = hash((sim.csr.cells, sim.plan.path.r, sim.plan.path.u, sim.plan.offset), h))
    for name in sort(sim.line.names)
        el = sim.line[name]
        lo, hi = zrange(el)
        (hi < zspan[1] || lo > zspan[2]) && continue
        h = _hash_element(el, [k.second for k in knobs if k.first == name], hash(name, h))
    end
    return h
end
_hash_element(el, masked, h) = foldl((h, f) -> f in masked ? h : _hash_field(getfield(el, f), hash(f, h)), fieldnames(typeof(el)); init=hash(nameof(typeof(el)), h))
_hash_field(x, h) = hash(x, h)
_hash_field(x::AxisMap, h) = hash((x.z0, x.dz, x.table), h)
_hash_field(x::FieldTable, h) = hash(x.data, h)
_hash_field(x::FieldElement, h) = _hash_element(x, (), h)

# What the network is told about a bunch: moments, charge and settings.
function raw_context!(context, center, sigma, X, alive, charge, settings)
    p = 12
    @inbounds for j in 1:6
        context[j] = center[j]
        context[6+j] = 0.5 * log(sigma[j, j])
        for k in 1:j-1
            p += 1
            context[p] = sigma[k, j] / sqrt(sigma[k, k] * sigma[j, j])
        end
    end
    @inbounds for d in 1:3
        j = 2d - 1
        s = 0.0
        n = 0
        for i in axes(X, 1)
            alive[i] || continue
            s += (X[i, j] - center[j])^4
            n += 1
        end
        context[27+d] = s / n / sigma[j, j]^2
    end
    @inbounds context[NMOMENTS+1] = charge
    @inbounds for k in eachindex(settings)
        context[NMOMENTS+1+k] = settings[k]
    end
    return nothing
end

# All that a surrogate computes once per bunch. The fields are mutable arrays, so that
# TimePadEnzymeExt can differentiate `prepare!`.
struct Prepared
    center::Vector{Float64}         # centroid before …
    center_out::Vector{Float64}     # … and after
    sigma::Matrix{Float64}
    normal::Matrix{Float64}         # N
    matrix::Matrix{Float64}         # M
    back::Matrix{Float64}           # M · N⁻¹
    weights::Vector{Float64}        # diagonal of W, scaled to mean 1
    context::Vector{Float64}
    hidden::Vector{Float64}
    coef::Matrix{Float64}
    probes::Matrix{Float64}
    delta::Vector{Float64}
end
Prepared(n::ShearNet) = Prepared(zeros(6), zeros(6), zeros(6, 6), zeros(6, 6), zeros(6, 6), zeros(6, 6), zeros(3), zeros(n.ncontext),
                                 zeros(n.hidden), zeros(_ncoef(n), n.depth), zeros(6, PROBES), zeros(6))

function prepare!(w::Prepared, X, alive, charge, settings, groups, plan::StepPlan, kappa, q4pe, theta, s::Surrogate)
    bunch_moments!(w.center, w.sigma, X, alive)
    start_probes!(w.probes, w.center, w.sigma, w.delta)
    track_probes!(w.probes, w.sigma, w.delta, groups, plan.dts, plan.t0, kappa, q4pe * charge)
    finish_probes!(w.center_out, w.matrix, w.probes, w.delta)
    total = 0.0
    @inbounds for p in 1:3
        q, u = 2p - 1, 2p
        slope = w.sigma[q, u] / w.sigma[q, q]
        sq = sqrt(w.sigma[q, q])
        su = sqrt(w.sigma[u, u] - slope * w.sigma[q, u])
        w.normal[q, q] = 1 / sq
        w.normal[u, q] = -slope / su
        w.normal[u, u] = 1 / su
        # N⁻¹ has the columns (sq, slope·sq) and (0, su).
        for j in 1:6
            w.back[j, q] = sq * (w.matrix[j, q] + slope * w.matrix[j, u])
            w.back[j, u] = su * w.matrix[j, u]
        end
        w.weights[p] = 1 / (sq * su)
        total += w.weights[p]
    end
    @inbounds for p in 1:3
        w.weights[p] *= 3 / total
    end
    raw_context!(w.context, w.center, w.sigma, X, alive, charge, settings)
    @inbounds for i in eachindex(w.context)
        w.context[i] = (w.context[i] - s.center[i]) / s.spread[i]
    end
    condition!(w.coef, w.hidden, theta, w.context, s.net)
    return nothing
end
function prepare!(w::Prepared, s::Surrogate, b::Bunch, sim::Simulation)
    unit = sim.spacecharge === nothing ? 0.0 : sign(b.species.charge) / (4pi * EPS0)
    prepare!(w, b.X, b.alive, b.charge, knob_values(sim.line, s.knobs), sim.line.groups, sim.plan, _kappa(b.species), unit, s.theta, s)
    return w
end

function apply_shears!(X, alive, theta, w::Prepared, net::ShearNet, range)
    weights = SVector(w.weights[1], w.weights[2], w.weights[3])
    @inbounds for i in range
        alive[i] || continue
        d = SVector(ntuple(j -> X[i, j] - w.center[j], Val(6)))
        v = SVector(w.normal[1, 1] * d[1], w.normal[2, 1] * d[1] + w.normal[2, 2] * d[2],
                    w.normal[3, 3] * d[3], w.normal[4, 3] * d[3] + w.normal[4, 4] * d[4],
                    w.normal[5, 5] * d[5], w.normal[6, 5] * d[5] + w.normal[6, 6] * d[6])
        v = shears(v, theta, w.coef, weights, net)
        for j in 1:6
            X[i, j] = w.center_out[j] + w.back[j, 1] * v[1] + w.back[j, 2] * v[2] + w.back[j, 3] * v[3] +
                      w.back[j, 4] * v[4] + w.back[j, 5] * v[5] + w.back[j, 6] * v[6]
        end
    end
    return nothing
end

"""
    apply!(surrogate, bunch, sim)

Move `bunch` from the start to the end of the section `sim` with the surrogate, at the
settings of `sim.line`.
"""
function apply!(s::Surrogate, b::Bunch, sim::Simulation)
    abs(b.t - s.t_in) <= 1e-6 * (s.t_out - s.t_in) ||
        throw(ArgumentError("the bunch is at t = $(b.t) s, the surrogate starts at t = $(s.t_in) s"))
    b.species == s.species || throw(ArgumentError("the surrogate was trained for another species"))
    w = prepare!(Prepared(s.net), s, b, sim)
    n = length(b)
    _pfor(c -> apply_shears!(b.X, b.alive, s.theta, w, s.net, _chunk(n, c)), cld(n, CHUNK), sim.threaded)
    b.t = s.t_out
    return b
end

"""
    outside_domain(surrogate, bunch, sim; margin=0.1) -> Vector{String}

Names of the inputs that lie outside the range seen in training, widened by `margin`
times that range. Empty if the surrogate may be used for `bunch` at the settings of `sim`.
"""
function outside_domain(s::Surrogate, b::Bunch, sim::Simulation; margin::Real=0.1)
    context, center, sigma = zeros(s.net.ncontext), zeros(6), zeros(6, 6)
    bunch_moments!(center, sigma, b.X, b.alive)
    raw_context!(context, center, sigma, b.X, b.alive, b.charge, knob_values(sim.line, s.knobs))
    out = String[]
    for i in eachindex(context)
        slack = margin * (s.upper[i] - s.lower[i]) + (i <= NMOMENTS ? s.spread[i] : 1e-9 * abs(s.center[i]))
        s.lower[i] - slack <= context[i] <= s.upper[i] + slack || push!(out, _context_name(s, i))
    end
    return out
end
function _context_name(s::Surrogate, i)
    c = ("x", "ux", "y", "uy", "z", "uz")
    i <= 6 && return "mean " * c[i]
    i <= 12 && return "rms " * c[i-6]
    i <= 27 && return "correlation " * [c[k] * "-" * c[j] for j in 1:6 for k in 1:j-1][i-12]
    i <= 30 && return "kurtosis of " * c[2(i-27)-1]
    i == 31 && return "charge"
    k = s.knobs[i-31]
    return "$(k.first).$(k.second)"
end

"""
    train!(surrogate, data; epochs=1500, batch=8, particles=256, rate=3e-3, validation=0.2,
           output_weight=3, rng, verbose=false) -> NamedTuple

Fit `surrogate` to `data` with Adam, on gradients from Enzyme (needs `using Enzyme`).
Every step uses `batch` bunches and `particles` random particles of each. The fraction
`validation` of the bunches is held out; the parameters that did best on them are kept.

The loss is the mean squared error of the coordinates, taken back to the start of the
section by the linear map and measured in units of the bunch's own size and emittance
there, plus `output_weight` times the mean squared error after the section in units of the
rms sizes there. The first term resolves the emittance, the second the sizes. Returns `(; train, validation, held_out)`: both loss histories and the indices
of the bunches that were held out.
"""
function train! end

"""
    surrogate_errors(surrogate, data) -> Matrix

Relative errors of `(σx, σy, σz, εx, εy, εz)` after the section, one column per bunch.
"""
function surrogate_errors(s::Surrogate, data::SectionData)
    out = zeros(6, length(data))
    for i in 1:length(data)
        b = Bunch(data.inputs[i]; charge=data.charges[i], species=data.species, t=s.t_in)
        apply!(s, b, with_knobs(data.section, data.knobs, data.settings[:, i]))
        Y = data.outputs[i]
        for p in 1:3
            out[p, i] = rms_size(b.X, b.alive, 2p - 1) / rms_size(Y, b.alive, 2p - 1) - 1
            out[p+3, i] = rms_emittance(b.X, b.alive, p) / rms_emittance(Y, b.alive, p) - 1
        end
    end
    return out
end

# ── pipelines ────────────────────────────────────────────────────────────────

"""
    SurrogateSection(surrogate, sim; outside=:fallback)

`surrogate` standing in for the simulation `sim`. `outside` says what happens to a bunch
or setting beyond the training data: `:fallback` tracks `sim` instead (with a warning),
`:error` stops, `:ignore` extrapolates.

Construction fails if `sim` differs from the section the surrogate was trained on in
anything but its knobs.

`surrogate` may be of any type with methods for [`TimePad.apply!`](@ref) and
[`TimePad.outside_domain`](@ref), e.g. a wrapped Lux model.
"""
struct SurrogateSection{S,L<:Beamline,D}
    surrogate::S
    sim::Simulation{L,D}
    outside::Symbol
    function SurrogateSection(s, sim::Simulation{L,D}; outside::Symbol=:fallback) where {L,D}
        outside in (:fallback, :error, :ignore) || throw(ArgumentError("outside must be :fallback, :error or :ignore"))
        _check_section(s, sim)
        return new{typeof(s),L,D}(s, sim, outside)
    end
end
_check_section(s, sim) = nothing
function _check_section(s::Surrogate, sim::Simulation)
    fingerprint(sim, s.knobs, s.zspan) == s.fingerprint || throw(ArgumentError(
        "this section is not the one the surrogate was trained on: an element that is not one of its knobs " *
        "$(s.knobs), the time steps or the space-charge model differ. Train a new surrogate."))
end
with_knobs(s::SurrogateSection, knobs, values) =
    SurrogateSection(s.surrogate, with_knobs(s.sim, knobs, values); outside=s.outside)
with_device(s::SurrogateSection, device; kw...) =
    SurrogateSection(s.surrogate, with_device(s.sim, device; kw...); outside=s.outside)

# Whether the surrogate, and not the tracking code, handles this bunch.
function uses_surrogate(s::SurrogateSection, b::Bunch)
    b.spin === nothing || throw(ArgumentError(
        "a surrogate does not know what happens to the spins: track the section, or drop them with polarize!(bunch, nothing)"))
    s.outside === :ignore && return true
    bad = outside_domain(s.surrogate, b, s.sim)
    isempty(bad) && return true
    s.outside === :error && throw(DomainError(bad, "outside the training data of the surrogate"))
    @warn "Surrogate not used: outside its training data in $(join(bad, ", ")). Tracking the section instead." maxlog = 5
    return false
end
function propagate!(b::Bunch, s::SurrogateSection; every::Integer=0, kw...)
    uses_surrogate(s, b) || return propagate!(b, s.sim; every, kw...)
    stats = every > 0 ? [beam_stats(b)] : typeof(beam_stats(b))[]
    apply!(s.surrogate, b, s.sim)
    every > 0 && push!(stats, beam_stats(b))
    return stats
end

"""
    Pipeline(sections)

[`Simulation`](@ref)s and [`SurrogateSection`](@ref)s tracked one after another.
[`propagate`](@ref), [`with_knobs`](@ref) and [`value_and_gradient`](@ref) take a pipeline
in place of a simulation; settings are changed in all sections. A `Screen` inside a
section that a surrogate handles records nothing.
"""
struct Pipeline
    sections::Vector{Union{Simulation,SurrogateSection}}
end
with_knobs(p::Pipeline, knobs, values) = Pipeline([with_knobs(s, knobs, values) for s in p.sections])
with_device(p::Pipeline, device; kw...) = Pipeline([with_device(s, device; kw...) for s in p.sections])
Base.show(io::IO, p::Pipeline) = print(io, "Pipeline(", join([s isa Simulation ? "tracked" : "surrogate" for s in p.sections], " → "), ")")
function propagate!(b::Bunch, p::Pipeline; screens::AbstractVector{Screen}=Screen[], kw...)
    stats = typeof(beam_stats(b))[]
    total = [_clear!(Screen(screen.z), b) for screen in screens]
    for s in p.sections
        foreach(screen -> _clear!(screen, b), screens)
        append!(stats, s isa Simulation || !isempty(screens) ? propagate!(b, s; screens, kw...) : propagate!(b, s; kw...))
        for (t, screen) in zip(total, screens), (to, from) in ((t.data, screen.data), (t.spin, screen.spin))
            from === nothing && continue
            crossed = .!isnan.(from)
            to[crossed] .= from[crossed]
        end
    end
    for (t, screen) in zip(total, screens)
        screen.data, screen.spin = t.data, t.spin
    end
    return stats
end

"""
    replace_section(sim, z1 => z2, surrogate; outside=:fallback) -> Pipeline

`sim` with the part between the reference positions `z1` and `z2` done by `surrogate`.
Use the same positions with which the section was [`cut`](@ref) for training.
"""
function replace_section(sim::Simulation, span::Pair{<:Real,<:Real}, surrogate; outside::Symbol=:fallback)
    z1, z2 = span
    z = sim.plan.zref
    inner = [v for v in (z1, z2) if argmin(abs.(z .- v)) ∉ (1, length(z))]
    pieces = cut(sim, inner...)
    middle = argmin(abs.(z .- z1)) == 1 ? 1 : 2
    return Pipeline([i == middle ? SurrogateSection(surrogate, p; outside) : p for (i, p) in enumerate(pieces)])
end
