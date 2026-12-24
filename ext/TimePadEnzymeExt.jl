"""
    TimePadEnzymeExt

Adjoint of `propagate`. One step is a chain of small kernels, and each is reversed by its
own Enzyme call, on the same threads as the forward step. So nothing is taped across
steps, and the FFTs need no Enzyme rule: their adjoint is written out below.
"""
module TimePadEnzymeExt

using TimePad
using TimePad: Workspace, SpaceChargeWork, LineWork, StepInfo, NGEOM, DEPOSIT_BLOCKS, AxisMap, FieldTable,
               begin_step!, step!, find_losses!, finish_step!, first_drift!, geometry!, deposit!, charge!, selffield!,
               green_corners!, image_corners!, fill_green!, fill_green_image!, fill_charge!, convolve!, _transform!, _inverse!, add_field!,
               linefields!, line_geometry!, line_deposit!, line_field!, _line_effects,
               _pfor, _block, _copy, _chunk, _check_start, C_LIGHT, CHUNK,
               apply_shears!, condition!, prepare!, Prepared, shears, uses_surrogate, _ncoef,
               SVector, SMatrix, StaticArray, Random
using Enzyme
using LinearAlgebra
import Enzyme.EnzymeRules

# Field-map data are constants, see FieldTable.
EnzymeRules.inactive_type(::Type{<:AxisMap}) = true
EnzymeRules.inactive_type(::Type{<:FieldTable}) = true

const REVERSE = Enzyme.set_runtime_activity(Enzyme.Reverse)

struct SelfFieldShadow
    g::Vector{Float64}
    eb::Array{Float64,4}
    rho::Array{Float64,3}
    corner::Array{Float64,3}
    corner_image::Array{Float64,3}
    padded::Array{Float64,3}
    green::Array{Float64,3}
    phi::Array{Float64,3}
    # one copy per task
    g_task::Vector{Vector{Float64}}
    eb_task::Vector{Array{Float64,4}}
    rho_task::Vector{Array{Float64,3}}
    chat::Array{ComplexF64,3}
end
function SelfFieldShadow(w::SpaceChargeWork)
    z(a) = zero(a)
    tasks = max(DEPOSIT_BLOCKS, size(w.corner_image, 3))
    return SelfFieldShadow(z(w.g), z(w.eb), z(w.rho), z(w.corner), z(w.corner_image), z(w.padded), z(w.green), z(w.phi),
        [z(w.g) for _ in 1:tasks], [z(w.eb) for _ in 1:DEPOSIT_BLOCKS], [z(w.rho) for _ in 1:DEPOSIT_BLOCKS], z(w.plan.ahat))
end

struct LineShadow
    g::Matrix{Float64}
    rho::Array{Float64,3}
    field::Array{Float64,3}
    # one copy per task
    g_task::Vector{Matrix{Float64}}
    field_task::Vector{Array{Float64,3}}
    blocks::Vector{Matrix{Float64}}
end
LineShadow(w::LineWork) = LineShadow(zero(w.g), zero(w.rho), zero(w.field), [zero(w.g) for _ in 1:DEPOSIT_BLOCKS],
                                     [zero(w.field) for _ in 1:DEPOSIT_BLOCKS], [zero(b) for b in w.blocks])

struct AdjointWork{G,S,L}
    mid::Matrix{Float64}            # coordinates at the middle of the step
    scratch::Matrix{Float64}
    spin::Union{Nothing,Matrix{Float64}}
    dpart::Vector{Float64}
    fields::Vector{Matrix{Float64}}
    dfields::Vector{Matrix{Float64}}
    dgroups::Vector{G}              # one shadow of the beamline per task
    sc::S
    lines::L
end
function AdjointWork(sim::Simulation, w::Workspace, b::Bunch)
    n = length(b)
    return AdjointWork(zeros(n, 6), zeros(n, 6), _copy(b.spin), zeros(n), [zeros(CHUNK, 6) for _ in 1:DEPOSIT_BLOCKS], [zeros(CHUNK, 6) for _ in 1:DEPOSIT_BLOCKS],
        [Enzyme.make_zero(sim.line.groups) for _ in 1:DEPOSIT_BLOCKS], w.sc === nothing ? nothing : SelfFieldShadow(w.sc),
        w.lines === nothing ? nothing : LineShadow(w.lines))
end

_dup(x, dx) = Duplicated(x, dx)
_dup(::Nothing, dx) = Const(nothing)
_dup(x::Tuple{}, dx) = Const(x)

# dL/d(a), dL/d(b) for out = convolve(a, b), given dL/d(out).
function convolve_adjoint!(da, db, dout, a, b, p, chat)
    scale = 1 / length(dout)
    _transform!(chat, dout, p)
    _transform!(p.bhat, b, p)
    @. p.bhat = conj(p.bhat) * chat * scale
    _inverse!(da, p.bhat, p)
    _transform!(p.ahat, a, p)
    @. p.ahat = conj(p.ahat) * chat * scale
    _inverse!(db, p.ahat, p)
    return nothing
end

# Reverse of selffield!: from d.eb to `dX`, `dpart` and the charge factor, whose
# derivative is returned.
function selffield_adjoint!(dX, dpart, d::SelfFieldShadow, w::SpaceChargeWork, X, part, status, coulomb, image, threaded)
    dcoulomb = 0.0
    for b in 1:w.sc.bins
        isnan(w.g[NGEOM+b]) && continue
        charge!(w, X, part, status, b, threaded)
        fill!(d.rho, 0.0)
        for mirrored in (image ? (false, true) : (false,))
            corner, dcorner, corners!, green! = mirrored ? (w.corner_image, d.corner_image, image_corners!, fill_green_image!) :
                                                           (w.corner, d.corner, green_corners!, fill_green!)
            planes = size(corner, 3)
            _pfor(k -> corners!(corner, w.g, b, k:k), planes, threaded)
            green!(w.green, corner, w.g, b)
            fill_charge!(w.padded, w.rho, mirrored)
            convolve!(w.phi, w.padded, w.green, w.plan)

            fill!(d.phi, 0.0)
            grad = Enzyme.autodiff(REVERSE, Const(add_field!), Const, Duplicated(w.eb, d.eb), Duplicated(w.phi, d.phi),
                                   Duplicated(w.g, d.g), Const(b), Active(coulomb), Const(mirrored ? -1.0 : 1.0))[1]
            dcoulomb += grad[5]
            convolve_adjoint!(d.padded, d.green, d.phi, w.padded, w.green, w.plan, d.chat)
            nz = size(w.rho, 3)
            @inbounds for k in 1:nz, j in axes(w.rho, 2), i in axes(w.rho, 1)
                d.rho[i, j, k] += d.padded[i, j, mirrored ? nz + 1 - k : k]
            end
            fill!(dcorner, 0.0)
            Enzyme.autodiff(REVERSE, Const(green!), Const, Duplicated(w.green, d.green), Duplicated(corner, dcorner),
                            Duplicated(w.g, d.g), Const(b))
            _pfor(planes, threaded) do k
                fill!(d.g_task[k], 0.0)
                Enzyme.autodiff(REVERSE, Const(corners!), Const, Duplicated(corner, dcorner),
                                Duplicated(w.g, d.g_task[k]), Const(b), Const(k:k))
            end
            foreach(k -> d.g .+= d.g_task[k], 1:planes)
        end
        n = size(X, 1)
        _pfor(DEPOSIT_BLOCKS, threaded) do k
            fill!(d.g_task[k], 0.0)
            copyto!(d.rho_task[k], d.rho)
            Enzyme.autodiff(REVERSE, Const(deposit!), Const, Duplicated(w.blocks[k], d.rho_task[k]), Duplicated(X, dX),
                            Duplicated(part, dpart), Const(status), Const(b), Duplicated(w.g, d.g_task[k]), Const(w.sc), Const(_block(n, DEPOSIT_BLOCKS, k)))
        end
        foreach(k -> d.g .+= d.g_task[k], 1:DEPOSIT_BLOCKS)
    end
    Enzyme.autodiff(REVERSE, Const(geometry!), Const, Duplicated(w.g, d.g), Duplicated(X, dX), Duplicated(part, dpart),
                    Const(status), Const(w.sc))
    return dcoulomb
end

# Reverse of linefields!: from d.field and d.g to `dX`, `dpart` and the charge factor, whose
# derivative is returned. The kernels are constants.
function linefields_adjoint!(dX, dpart, d::LineShadow, w::LineWork, X, part, status, coulomb, threaded)
    dcoulomb = 0.0
    n = size(X, 1)
    fill!(d.rho, 0.0)
    for (k, (f, kernel)) in enumerate(zip(w.frames, w.kernels))
        grad = Enzyme.autodiff(REVERSE, Const(line_field!), Const, Duplicated(w.field, d.field), Duplicated(w.rho, d.rho),
                               Duplicated(w.g, d.g), Const(k), Const(f.cells), Const(kernel.lag), Const(kernel.longitudinal),
                               Const(kernel.transverse), Active(coulomb))[1]
        dcoulomb += grad[9]
        _pfor(DEPOSIT_BLOCKS, threaded) do b
            fill!(d.g_task[b], 0.0)
            copyto!(d.blocks[b], @view d.rho[:, :, k])
            Enzyme.autodiff(REVERSE, Const(line_deposit!), Const, Duplicated(w.blocks[b], d.blocks[b]), Duplicated(X, dX),
                            Duplicated(part, dpart), Const(status), Duplicated(w.g, d.g_task[b]), Const(k), Const(f),
                            Const(_block(n, DEPOSIT_BLOCKS, b)))
        end
        foreach(b -> d.g .+= d.g_task[b], 1:DEPOSIT_BLOCKS)
        Enzyme.autodiff(REVERSE, Const(line_geometry!), Const, Duplicated(w.g, d.g), Const(k), Duplicated(X, dX), Const(status), Const(f))
    end
    return dcoulomb
end

# Turn dX and dspin from the derivatives at the end of a step into those at its start, `X` and
# `spin`. Returns the derivative with respect to the charge factor.
function step_adjoint!(dX, dspin, a::AdjointWork, X, spin, w::Workspace, sim::Simulation, s::StepInfo)
    n = size(X, 1)
    chunks = length(w.fields)
    half = C_LIGHT * s.dt / 2
    threaded = sim.threaded
    copyto!(a.mid, X)
    fill!(a.dpart, 0.0)
    _pfor(c -> first_drift!(a.mid, w.part, w.status, _chunk(n, c), half, s.beta), chunks, threaded)
    eb, g, sc = nothing, nothing, nothing
    if s.selffield
        selffield!(w.sc, a.mid, w.part, w.status, s.coulomb, s.image, threaded)
        eb, g, sc = w.sc.eb, w.sc.g, w.sc.sc
    end
    lf, lg, frames = nothing, nothing, nothing
    if s.lines
        linefields!(w.lines, _line_effects(sim), sim.plan, s.step, a.mid, w.part, w.status, s.coulomb, threaded)
        lf, lg, frames = w.lines.field, w.lines.g, w.lines.frames
    end
    copyto!(a.scratch, a.mid)
    spin === nothing || copyto!(a.spin, spin)
    groups = sim.line.groups
    _pfor(DEPOSIT_BLOCKS, threaded) do k
        deb, dg = s.selffield ? (a.sc.eb_task[k], a.sc.g_task[k]) : (nothing, nothing)
        s.selffield && (fill!(deb, 0.0); fill!(dg, 0.0))
        dlf, dlg = s.lines ? (a.lines.field_task[k], a.lines.g_task[k]) : (nothing, nothing)
        s.lines && (fill!(dlf, 0.0); fill!(dlg, 0.0))
        for c in _block(chunks, DEPOSIT_BLOCKS, k)
            fill!(a.dfields[k], 0.0)
            Enzyme.autodiff(REVERSE, Const(finish_step!), Const, Duplicated(a.scratch, dX), _dup(a.spin, dspin), Duplicated(w.part, a.dpart),
                            Duplicated(a.fields[k], a.dfields[k]), Const(w.status), _dup(groups, a.dgroups[k]), _dup(eb, deb), _dup(g, dg), Const(sc),
                            _dup(lf, dlf), _dup(lg, dlg), Const(frames),
                            Const(s.t + s.dt / 2), Const(s.h), Const(half), Const(s.beta), Const(s.anomaly), Const(_chunk(n, c)))
        end
    end
    dcoulomb = 0.0
    if s.lines
        d = a.lines
        d.field .= d.field_task[1]
        d.g .= d.g_task[1]
        for k in 2:DEPOSIT_BLOCKS
            d.field .+= d.field_task[k]
            d.g .+= d.g_task[k]
        end
        dcoulomb += linefields_adjoint!(dX, a.dpart, d, w.lines, a.mid, w.part, w.status, s.coulomb, threaded)
    end
    if s.selffield
        d = a.sc
        fill!(d.g, 0.0)
        _pfor(size(d.eb, 4), threaded) do k
            @views d.eb[:, :, :, k] .= d.eb_task[1][:, :, :, k]
            for task in 2:DEPOSIT_BLOCKS
                @views d.eb[:, :, :, k] .+= d.eb_task[task][:, :, :, k]
            end
        end
        foreach(k -> d.g .+= d.g_task[k], 1:DEPOSIT_BLOCKS)
        dcoulomb += selffield_adjoint!(dX, a.dpart, d, w.sc, a.mid, w.part, w.status, s.coulomb, s.image, threaded)
    end
    copyto!(a.scratch, X)
    _pfor(chunks, threaded) do c
        Enzyme.autodiff(REVERSE, Const(first_drift!), Const, Duplicated(a.scratch, dX), Duplicated(w.part, a.dpart), Const(w.status),
                        Const(_chunk(n, c)), Const(half), Const(s.beta))
    end
    return dcoulomb
end

# ── whole simulation ─────────────────────────────────────────────────────────

# Forward pass that remembers what the reverse pass needs.
struct Tape
    bunch::Bunch                    # initial bunch
    states::Vector{Matrix{Float64}} # X before steps 1, 1 + stride, 1 + 2stride, …
    spins::Vector{Union{Nothing,Matrix{Float64}}}   # and the spins
    stride::Int
    lost::Vector{Int}               # step in which a particle was lost
    times::Vector{Float64}          # t before every step
end

function record(sim::Simulation, bunch::Bunch, w::Workspace, memory)
    _check_start(bunch, sim)
    n = length(sim.plan)
    stride = n * (sizeof(bunch.X) + (bunch.spin === nothing ? 0 : sizeof(bunch.spin))) <= memory ? 1 : ceil(Int, sqrt(n))
    b = copy(bunch)
    lost = [a ? typemax(Int) : 0 for a in b.alive]
    states, spins = Matrix{Float64}[], Union{Nothing,Matrix{Float64}}[]
    times = Float64[]
    for (i, dt) in enumerate(sim.plan.dts)
        (i - 1) % stride == 0 && (push!(states, copy(b.X)); push!(spins, _copy(b.spin)))
        push!(times, b.t)
        info = begin_step!(w, sim, b.X, b.alive, b.charge, b.species, b.t, i)
        step!(b.X, b.spin, w, sim, info)
        find_losses!(b.alive, b.X, w.status, sim)
        for p in eachindex(lost)
            b.alive[p] || lost[p] != typemax(Int) || (lost[p] = i)
        end
        b.t += dt
        any(b.alive) || error("all particles were lost by t = $(b.t) s")
    end
    return b, Tape(copy(bunch), states, spins, stride, lost, times)
end

# Pull dX and dspin back through `sim`. Returns the derivative with respect to the charge and the
# shadow of the beamline.
function pull_back!(dX, dspin, tape::Tape, sim::Simulation, w::Workspace)
    bunch = tape.bunch
    npart = length(bunch)
    a = AdjointWork(sim, w, bunch)
    alive = similar(bunch.alive)
    info(X, i) = begin_step!(w, sim, X, alive .= tape.lost .>= i, bunch.charge, bunch.species, tape.times[i], i)
    dcoulomb = 0.0
    segment = [zeros(npart, 6) for _ in 2:tape.stride]
    spin_segment = [_copy(bunch.spin) for _ in 2:tape.stride]
    n = length(sim.plan)
    for s in length(tape.states):-1:1
        first_ = (s - 1) * tape.stride + 1
        last_ = min(n, s * tape.stride)
        states, spins = [[tape.states[s]]; segment], [[tape.spins[s]]; spin_segment]
        for i in first_:last_-1
            X = copyto!(states[i-first_+2], states[i-first_+1])
            spin = spins[i-first_+2]
            spin === nothing || copyto!(spin, spins[i-first_+1])
            step!(X, spin, w, sim, info(X, i))
        end
        for i in last_:-1:first_
            X = states[i-first_+1]
            dcoulomb += step_adjoint!(dX, dspin, a, X, spins[i-first_+1], w, sim, info(X, i))
        end
    end
    groups = a.dgroups[1]
    for k in 2:DEPOSIT_BLOCKS
        foreach(_accumulate!, groups, a.dgroups[k])
    end
    return dcoulomb * sign(bunch.species.charge) / npart / (4pi * TimePad.EPS0), groups
end

_accumulate!(a::Vector, b::Vector) = a .= _sum.(a, b)
_sum(a::Union{AbstractFloat,StaticArray}, b) = a + b
_sum(a::Union{AxisMap,FieldTable}, b) = a
_sum(a::E, b::E) where {E<:FieldElement} = E((_sum(getfield(a, i), getfield(b, i)) for i in 1:fieldcount(E))...)

function loss_and_seed(loss, b::Bunch)
    dX, dspin = zero(b.X), b.spin === nothing ? nothing : zero(b.spin)
    spins = dspin !== nothing && applicable(loss, b.X, b.alive, b.spin) ? (Duplicated(copy(b.spin), dspin),) : ()
    value = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.ReverseWithPrimal), Const(loss), Active,
                            Duplicated(copy(b.X), dX), Const(b.alive), spins...)[2]
    return value, dX, dspin
end

function TimePad.value_and_gradient(loss, sim::Simulation, bunch::Bunch; kw...)
    return value_and_gradient(loss, Pipeline([sim]), bunch; kw...)
end

function TimePad.value_and_gradient(loss, p::Pipeline, bunch::Bunch; knobs=Knob[], memory::Real=2^30)
    all(s -> (s isa Simulation ? s : s.sim).device === nothing, p.sections) || throw(ArgumentError(
        "gradients are computed on the processor only: pass with_device(sim, nothing)"))
    b = bunch
    records = map(p.sections) do section
        if section isa Simulation || !uses_surrogate(section, b)
            sim = section isa Simulation ? section : section.sim
            w = Workspace(sim, length(b))
            b, tape = record(sim, b, w, memory / length(p.sections))
            return (; section=sim, tape, w)
        else
            before = b
            b, _ = propagate(b, section)
            return (; section, tape=before, w=nothing)
        end
    end
    value, dX, dspin = loss_and_seed(loss, b)
    dcharge = 0.0
    line = first(p.sections) isa Simulation ? first(p.sections).line : first(p.sections).sim.line
    groups = Enzyme.make_zero(line.groups)
    total = Beamline(groups, line.names, line.where_, 0.0)
    for r in reverse(records)
        if r.section isa Simulation
            dq, dgroups = pull_back!(dX, dspin, r.tape, r.section, r.w)
            foreach(_accumulate!, groups, dgroups)
        else
            dq, dsettings, dgroups = surrogate_adjoint!(dX, r.section, r.tape)
            foreach(_accumulate!, groups, dgroups)
            for (knob, v) in zip(r.section.surrogate.knobs, dsettings)
                g, i = TimePad._locate(total, knob.first)
                TimePad._set_field!(groups[g], i, knob.second, getfield(groups[g][i], knob.second) + v)
            end
        end
        dcharge += dq
    end
    return (; value, knobs=knob_values(total, knobs), line=total, charge=dcharge, X=dX, spin=dspin, bunch=b)
end

# ── surrogates ───────────────────────────────────────────────────────────────

# Pull dX back through a surrogate. Returns the derivatives with respect to the charge, to
# the settings as inputs of the network, and to the beamline as used by the linear map.
function surrogate_adjoint!(dX, section::SurrogateSection{Surrogate}, before::Bunch)
    s, sim = section.surrogate, section.sim
    w = prepare!(Prepared(s.net), s, before, sim)
    n = length(before)
    scratch = copy(before.X)
    shadows = [Enzyme.make_zero(w) for _ in 1:DEPOSIT_BLOCKS]
    chunks = cld(n, CHUNK)
    _pfor(DEPOSIT_BLOCKS, sim.threaded) do k
        for c in _block(chunks, DEPOSIT_BLOCKS, k)
            Enzyme.autodiff(REVERSE, Const(apply_shears!), Const, Duplicated(scratch, dX), Const(before.alive), Const(s.theta),
                            Duplicated(w, shadows[k]), Const(s.net), Const(_chunk(n, c)))
        end
    end
    dw = shadows[1]
    for k in 2:DEPOSIT_BLOCKS, f in fieldnames(Prepared)
        getfield(dw, f) .+= getfield(shadows[k], f)
    end
    settings = knob_values(sim.line, s.knobs)
    dsettings = zero(settings)
    groups = sim.line.groups
    dgroups = Enzyme.make_zero(groups)
    unit = sim.spacecharge === nothing ? 0.0 : sign(before.species.charge) / (4pi * TimePad.EPS0)
    copyto!(scratch, before.X)
    grad = Enzyme.autodiff(REVERSE, Const(prepare!), Const, Duplicated(w, dw), Duplicated(scratch, dX), Const(before.alive),
                           Active(before.charge), Duplicated(settings, dsettings), _dup(groups, dgroups), Const(sim.plan),
                           Const(TimePad._kappa(before.species)), Const(unit), Const(s.theta), Const(s))[1]
    return grad[4], dsettings, dgroups
end

# Mean squared error of the particles `chosen` of one bunch: in normalised coordinates, and
# after the section, where `out` turns it into units of the rms sizes there.
function bunch_loss(theta, coef, h, context, X, Y, weights, out, output_weight, chosen, net)
    condition!(coef, h, theta, context, net)
    total = 0.0
    @inbounds for i in chosen
        e = shears(SVector(X[1, i], X[2, i], X[3, i], X[4, i], X[5, i], X[6, i]), theta, coef, weights, net) -
            SVector(Y[1, i], Y[2, i], Y[3, i], Y[4, i], Y[5, i], Y[6, i])
        for j in 1:6
            d = out[j, 1] * e[1] + out[j, 2] * e[2] + out[j, 3] * e[3] + out[j, 4] * e[4] + out[j, 5] * e[5] + out[j, 6] * e[6]
            total += e[j]^2 + output_weight * d^2
        end
    end
    return total / (6 * length(chosen))
end

function TimePad.train!(s::Surrogate, data::SectionData; epochs::Integer=1500, batch::Integer=8, particles::Integer=256,
                        rate::Real=3e-3, validation::Real=0.2, output_weight::Real=3, rng=Random.Xoshiro(1), verbose::Bool=false)
    n = length(data)
    output_weight = Float64(output_weight)
    data.knobs == s.knobs || throw(ArgumentError("the surrogate and the data have different knobs"))
    held = n >= 2 ? clamp(round(Int, validation * n), 0, n - 1) : 0
    order = Random.randperm(rng, n)
    test, fit = order[1:held], order[held+1:end]

    # Normalised coordinates before and after, the latter taken back by the linear map.
    prepared = Vector{Prepared}(undef, n)
    X, Y = Vector{Matrix{Float64}}(undef, n), Vector{Matrix{Float64}}(undef, n)
    Threads.@threads for i in 1:n
        b = Bunch(data.inputs[i]; charge=data.charges[i], species=data.species, t=s.t_in)
        w = prepare!(Prepared(s.net), s, b, with_knobs(data.section, data.knobs, data.settings[:, i]))
        prepared[i] = w
        X[i] = w.normal * (data.inputs[i]' .- w.center)
        Y[i] = w.back \ (data.outputs[i]' .- w.center_out)
    end
    contexts = [w.context for w in prepared]
    weights = [SVector{3}(w.weights) for w in prepared]
    outs = map(prepared, data.outputs) do w, Z
        all_ = axes(Z, 1) .> 0
        SMatrix{6,6}(w.back ./ [rms_size(Z, all_, j) for j in 1:6])
    end

    buffers() = (zeros(_ncoef(s.net), s.net.depth), zeros(s.net.hidden))
    evaluate(theta, set) = isempty(set) ? NaN : sum(set) do i
        bunch_loss(theta, buffers()..., contexts[i], X[i], Y[i], weights[i], outs[i], output_weight, axes(X[i], 2), s.net)
    end / length(set)
    batch = min(batch, length(fit))
    slots = [(; theta=zero(s.theta), coef=buffers()[1], dcoef=buffers()[1], h=buffers()[2], dh=buffers()[2]) for _ in 1:batch]
    losses = zeros(batch)
    gradient = zero(s.theta)
    m, v = zero(s.theta), zero(s.theta)
    theta = copy(s.theta)
    best, best_theta = evaluate(theta, isempty(test) ? fit : test), copy(theta)
    history, checks = Float64[], Float64[best]
    steps = max(1, length(fit) ÷ batch)
    count = 0
    for epoch in 1:epochs
        Random.shuffle!(rng, fit)
        mean_loss = 0.0
        for step in 1:steps
            members = @view fit[(step-1)*batch+1:step*batch]
            chosen = [rand(rng, 1:size(X[i], 2), min(particles, size(X[i], 2))) for i in members]
            _pfor(batch, true) do k
                b, i = slots[k], members[k]
                foreach(a -> fill!(a, 0.0), (b.theta, b.dcoef, b.dh))
                losses[k] = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.ReverseWithPrimal), Const(bunch_loss), Active,
                    Duplicated(theta, b.theta), Duplicated(b.coef, b.dcoef), Duplicated(b.h, b.dh), Const(contexts[i]),
                    Const(X[i]), Const(Y[i]), Const(weights[i]), Const(outs[i]), Const(output_weight), Const(chosen[k]), Const(s.net))[2]
            end
            fill!(gradient, 0.0)
            foreach(b -> gradient .+= b.theta ./ batch, slots)
            mean_loss += sum(losses) / batch / steps
            count += 1
            eta = rate * min(1, count / 50) * (0.01 + 0.99 * (1 + cospi(count / (epochs * steps))) / 2)
            @. m = 0.9 * m + 0.1 * gradient
            @. v = 0.999 * v + 0.001 * gradient^2
            @. theta -= eta * (m / (1 - 0.9^count)) / (sqrt(v / (1 - 0.999^count)) + 1e-12)
        end
        push!(history, mean_loss)
        if epoch % max(1, epochs ÷ 50) == 0
            check = evaluate(theta, isempty(test) ? fit : test)
            push!(checks, check)
            check < best && ((best, best_theta) = (check, copy(theta)))
            verbose && println("epoch ", epoch, "  training loss ", round(mean_loss; sigdigits=3), "  validation ", round(check; sigdigits=3))
        end
    end
    copyto!(s.theta, best_theta)
    return (; train=history, validation=checks, held_out=sort(test))
end

end # module TimePadEnzymeExt
