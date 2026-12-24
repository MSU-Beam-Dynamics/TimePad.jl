# Time stepping: drift half a step, kick at the midpoint, drift half a step.

"""
    Cathode(beta; image=true, zimage=Inf)

Emission from a conducting plane at `z = 0`. Particles at `z <= 0` approach it with
velocity `beta·c`, feel no field, and start to move freely when they cross it.
`image` adds the cathode's image charge until the mean `z` of the emitted
particles passes `zimage`. See [`cathode_beta`](@ref), [`cathode_bunch`](@ref).
"""
struct Cathode
    beta::Float64
    image::Bool
    zimage::Float64
end
function Cathode(beta::Real; image::Bool=true, zimage::Real=Inf)
    0 < beta < 1 || throw(ArgumentError("emission velocity must satisfy 0 < beta < 1"))
    return Cathode(beta, image, zimage)
end

"""
    StepPlan(t0, dts, zref)

A fixed sequence of time steps. `zref[n+1]` is where the reference particle is after
step `n`; it only serves to translate positions into steps. The plan is made once and
then kept while settings vary, so that a simulation is one fixed, differentiable
function of its settings. See [`plan_steps`](@ref), which also records the path of the
reference particle, needed for [`CSR`](@ref).
"""
struct StepPlan
    t0::Float64
    dts::Vector{Float64}
    zref::Vector{Float64}
    path::Union{Nothing,ReferencePath}
    offset::Int                     # steps of `path` before the first of this plan
    function StepPlan(t0, dts, zref, path=nothing, offset=0)
        length(zref) == length(dts) + 1 || throw(DimensionMismatch("zref needs one more entry than dts"))
        all(>(0), dts) || throw(ArgumentError("time steps must be positive"))
        return new(t0, dts, zref, path, offset)
    end
end
Base.length(p::StepPlan) = length(p.dts)
tstop(p::StepPlan) = foldl(+, p.dts; init=p.t0)
Base.show(io::IO, p::StepPlan) = print(io, "StepPlan(", length(p), " steps, t = ", p.t0, " … ", tstop(p),
    " s, z = ", p.zref[1], " … ", p.zref[end], " m)")

"""
    Simulation(line, plan; spacecharge=nothing, cathode=nothing, wakes=[], csr=nothing,
               threaded=true, device=nothing, precision=nothing)

Everything needed to track a [`Bunch`](@ref) with [`propagate`](@ref): the external fields and
the steps, and the forces of the bunch on itself, a [`SpaceCharge`](@ref), any number of
[`Wakefield`](@ref)s and [`CSR`](@ref).

`device` is where to track: `nothing` for the processor, `MetalBackend()` after `using Metal`
for an Apple GPU, or `CUDABackend()` after `using CUDA` for an NVIDIA GPU; any other backend
of KernelAbstractions.jl should work, too. `precision` is `Float64`, the default where the
device has it, or `Float32`: fields and kicks are then computed in single precision, but
coordinates keep about 14 digits. See [`with_device`](@ref).
"""
struct Simulation{L<:Beamline,D}
    line::L
    plan::StepPlan
    spacecharge::Union{Nothing,SpaceCharge}
    cathode::Union{Nothing,Cathode}
    wakes::Vector{Wakefield}
    csr::Union{Nothing,CSR}
    threaded::Bool
    device::D                       # nothing or a Device
end
function Simulation(line::Beamline, plan::StepPlan; spacecharge=nothing, cathode=nothing, wakes=Wakefield[], csr=nothing,
                    threaded::Bool=true, device=nothing, precision=nothing)
    spacecharge !== nothing && spacecharge.align && cathode !== nothing && cathode.image &&
        throw(ArgumentError("a cathode image needs align = false: the image plane is z = 0"))
    csr === nothing || plan.path !== nothing || throw(ArgumentError(
        "CSR needs the path of the reference particle: make the plan with plan_steps"))
    return Simulation(line, plan, spacecharge, cathode, collect(Wakefield, wakes), csr, threaded, _device(device, precision))
end
# The same simulation but for what is given.
_change(sim::Simulation; line=sim.line, plan=sim.plan, threaded=sim.threaded, device=sim.device) =
    Simulation(line, plan, sim.spacecharge, sim.cathode, sim.wakes, sim.csr, threaded, device)
with_line(sim::Simulation, line::Beamline) = _change(sim; line)
# Forces that depend on the line density.
_line_effects(sim::Simulation) = sim.csr === nothing ? sim.wakes : Any[sim.wakes; sim.csr]

# A backend of KernelAbstractions.jl and the precision to use on it. TimePadGPUExt, which is
# loaded with that package, makes and uses it.
struct Device{B}
    backend::B
    precision::DataType
end
_device(::Nothing, precision) = precision in (nothing, Float64) ? nothing :
    throw(ArgumentError("without a `device`, tracking is in Float64"))
_device(d::Device, precision) = precision === nothing ? d : _device(d.backend, precision)
_device(device, precision) = throw(ArgumentError(
    "`device` must be a backend of KernelAbstractions.jl, such as MetalBackend() or CUDABackend(), not $(repr(device))"))

"""
    with_device(sim, device; precision=nothing)

`sim`, a [`Simulation`](@ref) or a [`Pipeline`](@ref), to be tracked on another `device`;
`nothing` is the processor.
"""
with_device(sim::Simulation, device; precision=nothing) = _change(sim; device=_device(device, precision))
with_knobs(sim::Simulation, knobs, values) = with_line(sim, with_knobs(sim.line, knobs, values))
Base.show(io::IO, s::Simulation) = print(io, "Simulation(", s.line, ", ", s.plan,
    isempty(s.wakes) ? "" : ", $(length(s.wakes)) wakefields", s.csr === nothing ? "" : ", CSR",
    s.device === nothing ? "" : ", $(nameof(typeof(s.device.backend))) in $(s.device.precision)", ")")

const CHUNK = 512       # particles per task

struct Workspace{W<:Union{Nothing,SpaceChargeWork},L<:Union{Nothing,LineWork}}
    status::Vector{Int32}
    part::Vector{Float64}               # part of the step in which a particle is free
    fields::Vector{Matrix{Float64}}     # external + self field, one N×6 block per chunk
    sc::W
    lines::L
end
function Workspace(sim::Simulation, n::Int)
    threads = sim.threaded ? min(4, Threads.nthreads()) : 1
    sc = sim.spacecharge === nothing ? nothing : SpaceChargeWork(sim.spacecharge; threads)
    effects = _line_effects(sim)
    return Workspace(zeros(Int32, n), ones(n), [zeros(CHUNK, 6) for _ in 1:cld(n, CHUNK)], sc,
                     isempty(effects) ? nothing : LineWork(effects))
end
_chunk(n::Int, i::Int) = ((i - 1) * CHUNK + 1):min(i * CHUNK, n)

# ── particle kernels ─────────────────────────────────────────────────────────

# A particle that leaves the cathode during a step takes part in it with the weight
# `part`, the fraction of the step after its crossing: its charge, its kick and its drifts
# are scaled by it. This keeps emission second order in the step, and the result continuous
# in the emission time. `part` is 1 for all others. `half` is c·dt/2.

# First half drift. Particles behind the cathode approach it with the velocity `beta`.
function first_drift!(X, part, status, range, half, beta)
    # Not zero without a cathode: a compiler may evaluate the division for every particle, and
    # its adjoint would be 0·∞.
    whole = beta > 0 ? 2 * beta * half : one(half)
    @inbounds for i in range
        if status[i] == WAITING
            X[i, 5] += beta * half
        elseif status[i] > 0
            z, f = X[i, 5], one(half)
            if beta > 0 && z <= 0
                f = 1.0 + _short(z) / whole
                z = zero(z)
            end
            part[i] = f
            ux, uy, uz = _short(X[i, 2]), _short(X[i, 4]), _short(X[i, 6])
            d = f * half / sqrt(1 + ux * ux + uy * uy + uz * uz)
            X[i, 1] += ux * d
            X[i, 3] += uy * d
            X[i, 5] = z + uz * d
        end
    end
    return nothing
end

function last_drift!(X, part, status, range, half, beta)
    @inbounds for i in range
        if status[i] == WAITING
            X[i, 5] += beta * half
        elseif status[i] > 0
            ux, uy, uz = _short(X[i, 2]), _short(X[i, 4]), _short(X[i, 6])
            d = part[i] * half / sqrt(1 + ux * ux + uy * uy + uz * uz)
            X[i, 1] += ux * d
            X[i, 3] += uy * d
            X[i, 5] += uz * d
        end
    end
    return nothing
end

@inline external!(F, X, status, ::Tuple{}, t, range) = nothing
@inline function external!(F, X, status, groups::Tuple, t, range)
    _external_group!(F, X, status, groups[1], t, range)
    return external!(F, X, status, Base.tail(groups), t, range)
end
function _external_group!(F, X, status, group::Vector, t, range)
    first_ = first(range)
    @inbounds for n in eachindex(group)
        el = group[n]
        lo, hi = zrange(el)
        c, s = phasor(el, t)
        for i in range
            z = X[i, 5]
            (status[i] > 0 && lo <= z <= hi) || continue
            f = emfield(el, X[i, 1], X[i, 3], z, c, s)
            j = i - first_ + 1
            F[j, 1] += f[1]
            F[j, 2] += f[2]
            F[j, 3] += f[3]
            F[j, 4] += f[4]
            F[j, 5] += f[5]
            F[j, 6] += f[6]
        end
    end
    return nothing
end

# Boris rotation, the scheme of IMPACT-T. `h` is (q/mc)·dt/2 in m/V. Generic in the
# number type, so the same kernel also pushes Taylor polynomials.
@inline function boris(ux, uy, uz, ex, ey, ez, bx, by, bz, h)
    (ax, ay, az), (rx, ry, rz) = _boris_rotation(ux, uy, uz, ex, ey, ez, bx, by, bz, h)
    return (ax + rx + h * ex, ay + ry + h * ey, az + rz + h * ez)
end
# Momenta of two words get the change of the momentum added, which has an error of its own
# size only and not of the size of the momentum.
@inline function boris(ux::Twofold, uy::Twofold, uz::Twofold, ex, ey, ez, bx, by, bz, h)
    _, (rx, ry, rz) = _boris_rotation(_short(ux), _short(uy), _short(uz), ex, ey, ez, bx, by, bz, h)
    return (ux + (2.0 * (h * ex) + rx), uy + (2.0 * (h * ey) + ry), uz + (2.0 * (h * ez) + rz))
end
# Momentum after half the electric kick, and its change by the magnetic rotation.
@inline function _boris_rotation(ux, uy, uz, ex, ey, ez, bx, by, bz, h)
    ax = ux + h * ex
    ay = uy + h * ey
    az = uz + h * ez
    k = (h * C_LIGHT) / sqrt(1.0 + ax * ax + ay * ay + az * az)
    tx, ty, tz = k * bx, k * by, k * bz
    q = 2.0 / (1.0 + tx * tx + ty * ty + tz * tz)
    px = ax + (ay * tz - az * ty)
    py = ay + (az * tx - ax * tz)
    pz = az + (ax * ty - ay * tx)
    return (ax, ay, az), (q * (py * tz - pz * ty), q * (pz * tx - px * tz), q * (px * ty - py * tx))
end

function kick!(X, F, part, status, range, h)
    first_ = first(range)
    @inbounds for i in range
        status[i] > 0 || continue
        j = i - first_ + 1
        ux, uy, uz = boris(X[i, 2], X[i, 4], X[i, 6], F[j, 1], F[j, 2], F[j, 3], F[j, 4], F[j, 5], F[j, 6],
                           h * part[i])
        X[i, 2] = ux
        X[i, 4] = uy
        X[i, 6] = uz
    end
    return nothing
end

# Turn the spins in the fields of the kick that follows, by the equation of Thomas, Bargmann,
# Michel and Telegdi. The rotation is that of `boris`, with the momentum in the middle of the
# kick: for G = 0 in a magnetic field, spin and momentum turn alike. `G` is (g-2)/2.
precess!(::Nothing, X, F, part, status, range, h, G) = nothing
function precess!(spin, X, F, part, status, range, h, G)
    first_ = first(range)
    @inbounds for i in range
        status[i] > 0 || continue
        j = i - first_ + 1
        ex, ey, ez, bx, by, bz = F[j, 1], F[j, 2], F[j, 3], F[j, 4], F[j, 5], F[j, 6]
        k = h * part[i]
        (ax, ay, az), (rx, ry, rz) = _boris_rotation(_short(X[i, 2]), _short(X[i, 4]), _short(X[i, 6]), ex, ey, ez, bx, by, bz, k)
        gamma = sqrt(1.0 + ax * ax + ay * ay + az * az)
        ux, uy, uz = ax + 0.5 * rx, ay + 0.5 * ry, az + 0.5 * rz
        m = (k * C_LIGHT) * (G + 1.0 / gamma)
        p = (k * C_LIGHT) * G * (ux * bx + uy * by + uz * bz) / (gamma * (gamma + 1.0))
        e = k * (G + 1.0 / (gamma + 1.0)) / gamma
        tx = m * bx - p * ux - e * (uy * ez - uz * ey)
        ty = m * by - p * uy - e * (uz * ex - ux * ez)
        tz = m * bz - p * uz - e * (ux * ey - uy * ex)
        q = 2.0 / (1.0 + tx * tx + ty * ty + tz * tz)
        sx, sy, sz = _short(spin[i, 1]), _short(spin[i, 2]), _short(spin[i, 3])
        px = sx + (sy * tz - sz * ty)
        py = sy + (sz * tx - sx * tz)
        pz = sz + (sx * ty - sy * tx)
        spin[i, 1] += q * (py * tz - pz * ty)
        spin[i, 2] += q * (pz * tx - px * tz)
        spin[i, 3] += q * (px * ty - py * tx)
    end
    return nothing
end

# ── one step ─────────────────────────────────────────────────────────────────

# Everything about a step that is decided by branches, not by smooth functions.
struct StepInfo
    t::Float64          # at the start of the step
    dt::Float64
    step::Int           # number of the step
    selffield::Bool
    image::Bool
    lines::Bool         # wakefields and CSR
    coulomb::Float64    # signed macroparticle charge / 4πε0 [V·m]
    h::Float64          # (q/mc)·dt/2
    beta::Float64       # emission velocity, 0 without a cathode
    anomaly::Float64    # (g-2)/2
end

function begin_step!(w::Workspace, sim::Simulation, X, alive, charge, species::Species, t, step)
    dt = sim.plan.dts[step]
    cat = sim.cathode
    nbins = sim.spacecharge === nothing ? 1 : sim.spacecharge.bins
    beta = cat === nothing ? 0.0 : cat.beta
    flying, z = assign_bins!(w.status, X, alive, cat === nothing ? -Inf : -beta * C_LIGHT * dt, nbins)
    return _step_info(sim, size(X, 1), flying, z, charge, species, t, step)
end
# For `flying` of `n` particles beyond the cathode, at the mean position `z`.
function _step_info(sim::Simulation, n, flying, z, charge, species::Species, t, step)
    cat = sim.cathode
    dt = sim.plan.dts[step]
    enough = charge > 0 && flying >= 8
    selffield = sim.spacecharge !== nothing && enough
    image = selffield && cat !== nothing && cat.image && z < cat.zimage
    coulomb = sign(species.charge) * charge / n / (4pi * EPS0)
    return StepInfo(t, dt, step, selffield, image, enough && !(isempty(sim.wakes) && sim.csr === nothing), coulomb,
                    species.charge * C_LIGHT / species.mass * dt / 2, cat === nothing ? 0.0 : cat.beta, species.anomaly)
end

function step!(X, spin, w::Workspace, sim::Simulation, s::StepInfo)
    n = size(X, 1)
    chunks = length(w.fields)
    half = C_LIGHT * s.dt / 2
    _pfor(c -> first_drift!(X, w.part, w.status, _chunk(n, c), half, s.beta), chunks, sim.threaded)
    if s.selffield
        selffield!(w.sc, X, w.part, w.status, s.coulomb, s.image, sim.threaded)
    end
    if s.lines
        linefields!(w.lines, _line_effects(sim), sim.plan, s.step, X, w.part, w.status, s.coulomb, sim.threaded)
    end
    eb, g, sc = s.selffield ? (w.sc.eb, w.sc.g, w.sc.sc) : (nothing, nothing, nothing)
    lf, lg, frames = s.lines ? (w.lines.field, w.lines.g, w.lines.frames) : (nothing, nothing, nothing)
    _pfor(chunks, sim.threaded) do c
        finish_step!(X, spin, w.part, w.fields[c], w.status, sim.line.groups, eb, g, sc, lf, lg, frames,
                     s.t + s.dt / 2, s.h, half, s.beta, s.anomaly, _chunk(n, c))
    end
    return nothing
end

# Kick and second half drift for the particles in `range`. This is the part of a step that
# treats particles independently; TimePadEnzymeExt differentiates it.
function finish_step!(X, spin, part, F, status, groups, eb, g, sc, lf, lg, frames, t, h, half, beta, anomaly, range)
    fill!(F, 0.0)
    sc === nothing || gather!(F, X, status, eb, g, sc, range)
    if frames !== nothing
        for k in eachindex(frames)
            line_gather!(F, X, status, lf, lg, k, frames[k], range)
        end
    end
    external!(F, X, status, groups, t, range)
    precess!(spin, X, F, part, status, range, h, anomaly)
    kick!(X, F, part, status, range, h)
    last_drift!(X, part, status, range, half, beta)
    return nothing
end

# Mark particles beyond the aperture, or fallen back onto the cathode.
find_losses!(alive, X, status, sim::Simulation) =
    find_losses!(alive, X, status, sim.line.aperture^2, sim.cathode !== nothing, eachindex(alive))
function find_losses!(alive, X, status, r2, cathode::Bool, range)
    @inbounds for i in range
        status[i] > 0 || continue
        if _short(X[i, 1])^2 + _short(X[i, 3])^2 > r2 || (cathode && X[i, 5] <= 0)
            alive[i] = false
        end
    end
    return nothing
end

# ── driver ───────────────────────────────────────────────────────────────────

"""
    Screen(z)

Records every particle as it crosses the plane `z`: after tracking, `screen.data` is
`N×6` with columns `(x, ux, y, uy, t, uz)` and `NaN` rows for particles that did not
cross. `screen.spin` is `N×3` with the spins, or `nothing` for a bunch without.
"""
mutable struct Screen
    z::Float64
    data::Matrix{Float64}
    spin::Union{Nothing,Matrix{Float64}}
end
Screen(z::Real) = Screen(z, zeros(0, 6), nothing)
function _clear!(screen::Screen, b::Bunch)
    screen.data = fill(NaN, length(b), 6)
    screen.spin = b.spin === nothing ? nothing : fill(NaN, length(b), 3)
    return screen
end

_record_spin!(screen, ::Nothing, after, i, f) = nothing
_record_spin!(screen, before, after, i, f) = foreach(j -> screen.spin[i, j] = before[i, j] + f * (after[i, j] - before[i, j]), 1:3)
function record!(screen::Screen, before, after, spin_before, spin_after, alive, t, dt)
    @inbounds for i in axes(after, 1)
        z0, z1 = before[i, 5], after[i, 5]
        (alive[i] && z0 < screen.z <= z1) || continue
        f = (screen.z - z0) / (z1 - z0)
        for j in 1:6
            screen.data[i, j] = j == 5 ? t + f * dt : before[i, j] + f * (after[i, j] - before[i, j])
        end
        _record_spin!(screen, spin_before, spin_after, i, f)
    end
end

"""
    propagate!(bunch, sim; every=0, screens=Screen[]) -> Vector of beam_stats
    propagate(bunch, sim; every=0, screens=Screen[]) -> (bunch, stats)

Track `bunch` through all steps of `sim`. `every > 0` records [`beam_stats`](@ref)
at the start, after every `every` steps, and at the end. The result is the same, bit
for bit, for any number of threads, and in every run on the same device.
"""
function propagate!(b::Bunch, sim::Simulation; every::Integer=0, screens::AbstractVector{Screen}=Screen[],
                    workspace=_workspace(sim, length(b)))
    _check_start(b, sim)
    return _propagate!(b, sim, workspace, every, screens)
end
_workspace(sim::Simulation{<:Beamline,Nothing}, n::Int) = Workspace(sim, n)
function _propagate!(b::Bunch, sim::Simulation, workspace::Workspace, every, screens)
    stats = typeof(beam_stats(b))[]
    every > 0 && push!(stats, beam_stats(b))
    foreach(screen -> _clear!(screen, b), screens)
    before, spin_before = isempty(screens) ? (b.X, b.spin) : (similar(b.X), _copy(b.spin))
    for (n, dt) in enumerate(sim.plan.dts)
        if !isempty(screens)
            copyto!(before, b.X)
            b.spin === nothing || copyto!(spin_before, b.spin)
        end
        info = begin_step!(workspace, sim, b.X, b.alive, b.charge, b.species, b.t, n)
        step!(b.X, b.spin, workspace, sim, info)
        find_losses!(b.alive, b.X, workspace.status, sim)
        foreach(screen -> record!(screen, before, b.X, spin_before, b.spin, b.alive, b.t, dt), screens)
        b.t += dt
        any(b.alive) || error("all particles were lost by t = $(b.t) s")
        every > 0 && (n % every == 0 || n == length(sim.plan)) && push!(stats, beam_stats(b))
    end
    return stats
end
function propagate(b::Bunch, sim; kw...)
    new = copy(b)
    return new, propagate!(new, sim; kw...)
end

function _check_start(b::Bunch, sim::Simulation)
    b.spin === nothing || isfinite(b.species.anomaly) || throw(ArgumentError(
        "to track spins, give the species its anomaly (g - 2)/2: Species(mass, charge, anomaly)"))
    tol = 1e-6 * sim.plan.dts[1]
    abs(b.t - sim.plan.t0) <= tol + 8eps(abs(b.t)) || throw(ArgumentError(
        "the bunch is at t = $(b.t) s but the simulation starts at t = $(sim.plan.t0) s"))
end

# ── planning ─────────────────────────────────────────────────────────────────

"""
    plan_steps(line, bunch; zstop, dz=2e-3, dtmax=Inf, du=0.05, per_period=100,
               cathode=nothing, emission_steps=50) -> StepPlan

Choose time steps by tracking the bunch centroid through the external fields alone
until it reaches `zstop`. A step is limited to

- `dz` of travel,
- a change `du` of `γβ`, which resolves the start at a cathode, also for particles
  emitted when the centroid is already fast,
- `1/per_period` of the shortest RF period in `line`,
- `dtmax`, and
- with a `cathode`, about 1/`emission_steps` of the emission time until all particles are out.

The limits are not an error estimate: halve them and compare.
"""
function plan_steps(line::Beamline, b::Bunch; zstop::Real, dz::Real=2e-3, dtmax::Real=Inf, du::Real=0.05,
                    per_period::Real=100, cathode=nothing, emission_steps::Integer=50, maxsteps::Integer=10^6)
    x, ux, y, uy, z, uz = (mean_coordinate(b.X, b.alive, j) for j in 1:6)
    kappa = b.species.charge * C_LIGHT / b.species.mass
    fmax = maximum(_frequency, Iterators.flatten(line.groups); init=0.0)
    limit = min(Float64(dtmax), 1 / (per_period * fmax))
    emission = 0.0
    if cathode !== nothing
        zfirst = minimum(b.X[i, 5] for i in 1:length(b) if b.alive[i])
        emission = max(0.0, -zfirst / (cathode.beta * C_LIGHT))
        z = max(z, 0.0)     # the centroid is followed from the surface
    end
    t = b.t
    dts = Float64[]
    zref = [z]
    path = ReferencePath([SVector(x, y, z)], [SVector(ux, uy, uz)])
    while z < zstop
        length(dts) < maxsteps || error("no end of the step plan after $maxsteps steps (z = $z m)")
        gamma = sqrt(1 + ux^2 + uy^2 + uz^2)
        f = field_at(line, x, y, z, t)
        accel = abs(kappa) * sqrt(f[1]^2 + f[2]^2 + f[3]^2)
        dt = min(limit, dz * gamma / (C_LIGHT * max(uz, 1e-12)), du / max(accel, 1e-30))
        # A field that begins within the step, as at the surface of a cathode, is not seen from its start.
        d = C_LIGHT * dt / 2 / gamma
        f = field_at(line, x + ux * d, y + uy * d, z + uz * d, t + dt / 2)
        dt = min(dt, 2du / max(abs(kappa) * sqrt(f[1]^2 + f[2]^2 + f[3]^2), 1e-30))
        # The last particle crosses in the middle of the last short step. At its very end,
        # rounding could push the crossing into the next, much longer step.
        emitting = t - b.t < emission
        emitting && (dt = min(dt, emission / (emission_steps - 0.5)))
        last = !emitting && uz > 0 && z + C_LIGHT * dt * uz / gamma >= zstop
        last && (dt = (zstop - z) * gamma / (C_LIGHT * uz))
        d = C_LIGHT * dt / 2 / gamma
        x, y, z = x + ux * d, y + uy * d, z + uz * d
        f = field_at(line, x, y, z, t + dt / 2)
        ux, uy, uz = boris(ux, uy, uz, f..., kappa * dt / 2)
        d = C_LIGHT * dt / 2 / sqrt(1 + ux^2 + uy^2 + uz^2)
        x, y, z = x + ux * d, y + uy * d, z + uz * d
        t += dt
        push!(dts, dt)
        push!(zref, z)
        push!(path.r, SVector(x, y, z))
        push!(path.u, SVector(ux, uy, uz))
        uz > 0 || error("the reference particle turns back at z = $z m, t = $t s; check signs and RF phases")
        last && break
    end
    isempty(dts) && throw(ArgumentError("the bunch is already at zstop"))
    return StepPlan(b.t, dts, zref, path)
end
_frequency(el::FieldElement) = hasfield(typeof(el), :freq) ? el.freq : 0.0
_frequency(el::Placed) = _frequency(el.element)

"""
    cut(sim, z1, z2, …) -> Vector{Simulation}

Cut a simulation where its reference particle passes `z1 < z2 < …`, at the nearest step
boundary. Tracking the pieces one after another is identical to tracking `sim`.
"""
function cut(sim::Simulation, zs::Real...)
    p = sim.plan
    issorted(zs; lt=<=) || throw(ArgumentError("cut positions must increase"))
    edges = [1; [argmin(abs.(p.zref .- z)) for z in zs]; length(p.zref)]
    issorted(edges; lt=<=) || throw(ArgumentError(
        "cuts at $zs leave an empty piece; the reference particle covers $(p.zref[1]) … $(p.zref[end]) m"))
    t0 = p.t0
    return map(1:length(edges)-1) do i
        dts = p.dts[edges[i]:edges[i+1]-1]
        piece = StepPlan(t0, dts, p.zref[edges[i]:edges[i+1]], p.path, p.offset + edges[i] - 1)
        t0 = tstop(piece)       # summed exactly as in propagate!
        return _change(sim; plan=piece)
    end
end
