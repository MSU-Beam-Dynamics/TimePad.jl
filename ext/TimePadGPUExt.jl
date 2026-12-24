"""
    TimePadGPUExt

`propagate!` on a device, for every backend of KernelAbstractions.jl: Metal, CUDA, and
`KernelAbstractions.CPU()` for tests.

Particles stay on the device from the first step to the last. The kernels below run the
functions of TimePad's own step on one particle or one node each. What differs is the
bookkeeping: particles are counted and bounded by a reduction, the charge is added up in
integers, and the box, the step and the time are kept in Float64 by the processor, which
waits for the device once per step.
"""
module TimePadGPUExt

using TimePad
using TimePad: Device, StepInfo, Single, Twofold, AxisMap, FieldTable, SVector, SMatrix, StaticArray, FFTW, LinearAlgebra,
               C_LIGHT, NGEOM, LOST, WAITING, _short, _rebuild, _fields, _check_start, _step_info, _set_box!, _bin_gamma,
               _to_axis, _antiderivative, _cell_difference, _potential_difference,
               LineFrame, LINE_PAD, _along, _across, _line_effects, line_frame, line_kernel!, line_deposit!, line_field!, line_gather!,
               _set_line!, _line_ends, first_drift!, last_drift!, deposit!, gather!, kick!, precess!, find_losses!, emfield, phasor, zrange
using KernelAbstractions
using KernelAbstractions: Adapt, @atomic
const KA = KernelAbstractions

function TimePad._device(backend::KA.Backend, precision)
    KA.functional(backend) === false && throw(ArgumentError("$(nameof(typeof(backend))) finds no usable device"))
    double = KA.supports_float64(backend)
    T = something(precision, double ? Float64 : Float32)
    T in (Float32, Float64) || throw(ArgumentError("precision must be Float32 or Float64, got $T"))
    T === Float32 || double || throw(ArgumentError("$(nameof(typeof(backend))) has no Float64: use precision = Float32"))
    return Device(backend, T)
end

# Number types of settings, fields and momenta, and of coordinates.
_scalar(::Type{Float64}) = Float64
_scalar(::Type{Float32}) = Single
_coordinate(::Type{Float64}) = Float64
_coordinate(::Type{Float32}) = Twofold

# ── elements on the device ───────────────────────────────────────────────────

const Nested = Union{AxisMap,FieldTable,FieldElement}

# Numbers as `S`, and field tables in the memory of the device. A table is uploaded once,
# also when it belongs to several elements or to the same element with other settings.
_convert(S, w, x::Nested) = _rebuild(x, map(f -> _convert(S, w, f), _fields(x)))
_convert(S, w, x::Float64) = S(x)
_convert(S, w, x::StaticArray) = map(v -> _convert(S, w, v), x)
_convert(S, w, x::AbstractArray) = get!(() -> _upload(w.backend, map(v -> _convert(S, w, v), x)), w.tables, x)
_convert(S, w, x) = x

function _upload(backend, x::Array{T}) where {T}
    isbitstype(T) || throw(ArgumentError("a table of $T cannot be used on a device"))
    return copyto!(KA.allocate(backend, T, size(x)), x)
end

# The arrays inside an element become device pointers when a kernel is launched.
Adapt.adapt_structure(to, x::Nested) = _rebuild(x, map(f -> Adapt.adapt(to, f), _fields(x)))

_holds_float64(T) = T === Float64 || (T <: AbstractArray ? _holds_float64(eltype(T)) :
                                      isconcretetype(T) && any(_holds_float64, fieldtypes(T)))

# An element of the beamline and its counterpart on the device.
struct DeviceElement{H,E}
    host::H
    element::E
end
function _device_element(S, w, el::FieldElement)
    new = _convert(S, w, el)
    S === Single && any(_holds_float64, map(typeof, _fields(new))) && throw(ArgumentError(
        "$(nameof(typeof(el))) fixes fields to Float64, so it cannot be used in single precision; " *
        "make their types parameters, see FieldElement"))
    return DeviceElement(el, new)
end

# ── workspace ────────────────────────────────────────────────────────────────

# What the processor has to know about the particles, before and after the first half drift.
struct Census{S,P}
    left::Int32             # not lost
    flying::Int32           # beyond the cathode
    z::S                    # sum of the positions before the drift
    ulo::S                  # range of uz
    uhi::S
    lo::NTuple{3,P}         # box after the drift
    hi::NTuple{3,P}
    q::S                    # sum of `part`
    qu::NTuple{3,S}         # sum of part·u
end
_nobody(::Type{Census{S,P}}) where {S,P} = Census{S,P}(0, 0, zero(S), S(Inf), S(-Inf), ntuple(_ -> P(Inf), 3),
    ntuple(_ -> P(-Inf), 3), zero(S), ntuple(_ -> zero(S), 3))
@inline _merge(a::C, b::C) where {C<:Census} = C(a.left + b.left, a.flying + b.flying, a.z + b.z, min(a.ulo, b.ulo),
    max(a.uhi, b.uhi), map(min, a.lo, b.lo), map(max, a.hi, b.hi), a.q + b.q, map(+, a.qu, b.qu))

# The same for energy bins, and for axes along the mean momentum.
struct BinCensus{S,P,N}
    lo::NTuple{3,P}
    hi::NTuple{3,P}
    q::SVector{N,S}
    qu::SVector{N,S}
end
_nobody(::Type{BinCensus{S,P,N}}) where {S,P,N} = BinCensus{S,P,N}(ntuple(_ -> P(Inf), 3), ntuple(_ -> P(-Inf), 3),
    zero(SVector{N,S}), zero(SVector{N,S}))
@inline _merge(a::C, b::C) where {C<:BinCensus} = C(map(min, a.lo, b.lo), map(max, a.hi, b.hi), a.q + b.q, a.qu + b.qu)

# The ends of the bunch along an axis, and its extent across.
struct LineCensus{S,P}
    lo::P
    hi::P
    across::S
end
_nobody(::Type{LineCensus{S,P}}) where {S,P} = LineCensus{S,P}(P(Inf), P(-Inf), zero(S))
@inline _merge(a::C, b::C) where {C<:LineCensus} = C(min(a.lo, b.lo), max(a.hi, b.hi), max(a.across, b.across))

# Partial results, one per workgroup, on the device and on the processor. Workgroups are
# fixed, so the sums do not depend on how the device schedules them.
const GROUP = 128
const LANES = 8
struct Tallies{A,C}
    device::A
    host::Vector{C}
end
Tallies(backend, ::Type{C}, n) where {C} = (m = cld(n, GROUP); Tallies(KA.allocate(backend, C, m), Vector{C}(undef, m)))
# Merge every LANES-th of the first n entries, from the l-th.
Base.@propagate_inbounds function _merge_lane!(mine, l, n)
    for i in l+LANES:LANES:n
        mine[l] = _merge(mine[l], mine[i])
    end
end
Base.@propagate_inbounds function _merge_lanes(mine, n)
    all_ = mine[1]
    for l in 2:min(LANES, n)
        all_ = _merge(all_, mine[l])
    end
    return all_
end
_members(g, n) = min(GROUP, n - (g - 1) * GROUP)

struct GridWork{G,C,P,I,V,H,T,Z,E,F,B}
    sc::SpaceCharge
    g::Vector{Float64}              # as in SpaceChargeWork, kept by the processor
    bins::G
    counts::C                       # charge in units of 1/scale
    scale::Float64
    corner::P
    corner_image::P
    input::I                        # charge and Green function, transformed together
    padded::V                       # the two halves of input
    green::V
    transformed::H
    product::Z
    phi::T
    eb::E
    forward::F
    backward::B
end
function GridWork(backend, ::Type{T}, sc::SpaceCharge, n::Int) where {T}
    S, P = _scalar(T), _coordinate(T)
    new(E, dims...) = KA.allocate(backend, E, dims)
    nx, ny, nz = sc.grid
    double = (2nx, 2ny, 2nz)
    input, product = new(T, double..., 2), new(Complex{T}, nx + 1, 2ny, 2nz)
    # The largest scale with which all charge may end up on one node: no overflow is possible.
    # Rounding then is far below the noise of the particles. Apple GPUs add 32 bits only.
    bits = ceil(Int, log2(max(n, 2)))
    I, scale = T === Float64 ? (Int64, 2.0^min(40, 62 - bits)) : (UInt32, 2.0^(31 - bits))
    bits <= 27 || T === Float64 || throw(ArgumentError("at most 2^27 particles can be tracked in single precision"))
    return GridWork(sc, zeros(NGEOM + sc.bins),
        sc.bins > 1 || sc.align ? Tallies(backend, BinCensus{S,P,sc.bins}, n) : nothing,
        new(I, nx, ny, nz), scale, new(P, nx + 1, ny + 1, nz + 1), new(P, nx + 1, ny + 1, 2nz),
        input, view(input, :, :, :, 1), view(input, :, :, :, 2), new(Complex{T}, nx + 1, 2ny, 2nz, 2), product,
        new(T, double...), new(S, 5, nx, ny, nz), _plan(FFTW.plan_rfft, input), _plan(FFTW.plan_brfft, product, 2nx))
end

# Without a method for its arrays the call ends in FFTW, which cannot read them.
function _plan(plan, a, n...)
    a isa Array || parentmodule(which(plan, typeof.((a, n..., (1, 2, 3))))) !== FFTW ||
        throw(ArgumentError("space charge needs Fourier transforms of $(nameof(typeof(a))), which the installed " *
                            "version of $(parentmodule(typeof(a))) does not have (Metal has them from 1.10 on)"))
    return plan(a, n..., (1, 2, 3))
end

# Wakefields and CSR. The device counts and applies the field; the processor finds it.
struct DeviceLines{G,C,E}
    work::TimePad.LineWork
    census::G
    counts::C                       # charge, and dipole moments in units of the extent across
    host::Array{Int32,2}
    scale::Float64
    field::E
end
function DeviceLines(backend, ::Type{T}, effects, n::Int) where {T}
    S, P = _scalar(T), _coordinate(T)
    cells = maximum(e -> e.cells, effects)
    # As for the grid, but with a sign, and in 32 bits everywhere: far below the noise of the particles.
    scale = 2.0^(30 - ceil(Int, log2(max(n, 2))))
    return DeviceLines(TimePad.LineWork(effects), Tallies(backend, LineCensus{S,P}, n), KA.allocate(backend, Int32, (3, cells)),
                       zeros(Int32, 3, cells), scale, KA.allocate(backend, S, (3, cells, 1)))
end

struct DeviceWorkspace{T,B,X,A,I,V,F,C,G,L}
    precision::Type{T}
    backend::B
    X::X
    before::X                       # coordinates before the step, for screens
    alive::A
    status::I
    part::V
    fields::F
    census::C
    grid::G
    lines::L
    tables::IdDict{Any,Any}
end
function TimePad._workspace(sim::Simulation{<:Beamline,<:Device}, n::Int)
    backend, T = sim.device.backend, sim.device.precision
    return DeviceWorkspace(backend, T, sim.spacecharge, _line_effects(sim), n)
end
function DeviceWorkspace(backend, ::Type{T}, sc, effects, n::Int) where {T}
    S, P = _scalar(T), _coordinate(T)
    new(E, dims...) = KA.allocate(backend, E, dims)
    return DeviceWorkspace(T, backend, new(P, n, 6), new(P, n, 6), new(Bool, n), new(Int32, n), new(S, n), new(S, n, 6),
        Tallies(backend, Census{S,P}, n), sc === nothing ? nothing : GridWork(backend, T, sc, n),
        isempty(effects) ? nothing : DeviceLines(backend, T, effects, n), IdDict{Any,Any}())
end

# ── particle kernels ─────────────────────────────────────────────────────────

# Status and first half drift, as in assign_bins! and first_drift!.
@kernel inbounds = true function start_kernel!(census, X, part, status, @Const(alive), reach, half, beta, nobody::C) where {C}
    i = @index(Global, Linear)     # one line each: KernelAbstractions 0.9 needs this to keep them
    l = @index(Local, Linear)      # over @synchronize
    g = @index(Group, Linear)
    mine = @localmem C (GROUP,)
    mine[l] = _start!(X, part, status, alive, i, reach, half, beta, nobody)
    @synchronize
    l <= LANES && _merge_lane!(mine, l, _members(g, length(part)))
    @synchronize
    l == 1 && (census[g] = _merge_lanes(mine, _members(g, length(part))))
end
Base.@propagate_inbounds function _start!(X, part, status, alive, i, reach, half, beta, nobody::Census{S,P}) where {S,P}
    if !alive[i]
        status[i] = LOST
        return nobody
    end
    z = X[i, 5]
    waiting = z <= reach
    status[i] = waiting ? WAITING : Int32(1)
    first_drift!(X, part, status, i:i, half, beta)
    waiting && return Census{S,P}(1, 0, nobody.z, nobody.ulo, nobody.uhi, nobody.lo, nobody.hi, nobody.q, nobody.qu)
    r = (X[i, 1], X[i, 3], X[i, 5])
    ux, uy, uz = _short(X[i, 2]), _short(X[i, 4]), _short(X[i, 6])
    q = part[i]
    return Census{S,P}(1, 1, _short(beta > 0 ? max(z, zero(z)) : z), uz, uz, r, r, q, (q * ux, q * uy, q * uz))
end

# Energy bins, and sums along the axis n.
@kernel inbounds = true function bin_kernel!(census, @Const(X), @Const(part), status, ulo, width, n, align, nobody::C) where {C}
    i = @index(Global, Linear)
    l = @index(Local, Linear)
    g = @index(Group, Linear)
    mine = @localmem C (GROUP,)
    mine[l] = _bin!(X, part, status, i, ulo, width, n, align, nobody)
    @synchronize
    l <= LANES && _merge_lane!(mine, l, _members(g, length(part)))
    @synchronize
    l == 1 && (census[g] = _merge_lanes(mine, _members(g, length(part))))
end
Base.@propagate_inbounds function _bin!(X, part, status, i, ulo, width, n, align, nobody::BinCensus{S,P,N}) where {S,P,N}
    status[i] > 0 || return nobody
    r = (X[i, 1], X[i, 3], X[i, 5])
    ux, uy, uz = _short(X[i, 2]), _short(X[i, 4]), _short(X[i, 6])
    bin = clamp(unsafe_trunc(Int32, (uz - ulo) * width) + Int32(1), Int32(1), Int32(N))
    status[i] = bin
    u = uz
    if align
        r = _to_axis(n[1], n[2], n[3], r[1], r[2], r[3])
        u = _short(n[1]) * ux + _short(n[2]) * uy + _short(n[3]) * uz
    end
    q = SVector(ntuple(b -> b == bin ? part[i] : zero(S), Val(N)))
    return BinCensus{S,P,N}(r, r, q, q * u)
end

# Charge in integers: their sum does not depend on the order of the particles.
struct Counter{A,S}
    counts::A
    scale::S
end
Adapt.@adapt_structure Counter
Base.@propagate_inbounds function TimePad._deposit!(rho::Counter, q, i, j, k)
    @atomic :monotonic rho.counts[i, j, k] += unsafe_trunc(eltype(rho.counts), q * rho.scale + 0.5)
    return nothing
end
@kernel inbounds = true function deposit_kernel!(rho, @Const(X), @Const(part), @Const(status), b, g, sc)
    i = @index(Global, Linear)
    deposit!(rho, X, part, status, b, g, sc, i:i)
end

@kernel inbounds = true function gather_kernel!(F, @Const(X), @Const(status), @Const(eb), g, sc)
    i = @index(Global, Linear)
    gather!(view(F, i:i, :), X, status, eb, g, sc, i:i)
end

# The bunch along an axis, for wakefields and CSR.
@kernel inbounds = true function line_census_kernel!(census, @Const(X), @Const(status), frame, nobody::C) where {C}
    i = @index(Global, Linear)
    l = @index(Local, Linear)
    g = @index(Group, Linear)
    mine = @localmem C (GROUP,)
    mine[l] = _on_line(X, status, i, frame, nobody)
    @synchronize
    l <= LANES && _merge_lane!(mine, l, _members(g, length(status)))
    @synchronize
    l == 1 && (census[g] = _merge_lanes(mine, _members(g, length(status))))
end
Base.@propagate_inbounds function _on_line(X, status, i, frame, nobody::LineCensus{S,P}) where {S,P}
    status[i] > 0 || return nobody
    s = _along(X, i, frame)
    a, b = _across(X, i, frame)
    return LineCensus{S,P}(s, s, max(abs(a), abs(b)))
end

# Rounded to the nearest integer. `across` is one over the largest distance across.
struct LineCounter{A,S}
    counts::A
    scale::S
    across::S
end
Adapt.@adapt_structure LineCounter
Base.@propagate_inbounds function TimePad._deposit!(rho::LineCounter, q, c, j)
    v = (c == 1 ? q : q * rho.across) * rho.scale
    @atomic :monotonic rho.counts[c, j] += unsafe_trunc(Int32, v < 0 ? v - 0.5 : v + 0.5)
    return nothing
end
@kernel inbounds = true function line_deposit_kernel!(rho, @Const(X), @Const(part), @Const(status), g, frame)
    i = @index(Global, Linear)
    line_deposit!(rho, X, part, status, g, 1, frame, i:i)
end
@kernel inbounds = true function line_gather_kernel!(F, @Const(X), @Const(status), @Const(field), g, frame)
    i = @index(Global, Linear)
    line_gather!(view(F, i:i, :), X, status, field, g, 1, frame, i:i)
end

@kernel inbounds = true function external_kernel!(F, @Const(X), @Const(status), el, lo, hi, c, s)
    i = @index(Global, Linear)
    z = _short(X[i, 5])
    if status[i] > 0 && lo <= z <= hi
        f = emfield(el, _short(X[i, 1]), _short(X[i, 3]), z, c, s)
        for j in 1:6
            F[i, j] += f[j]
        end
    end
end

@kernel inbounds = true function precess_kernel!(spin, @Const(X), @Const(F), @Const(part), @Const(status), h, anomaly)
    i = @index(Global, Linear)
    precess!(spin, X, view(F, i:i, :), part, status, i:i, h, anomaly)
end

@kernel inbounds = true function finish_kernel!(X, alive, @Const(F), @Const(part), @Const(status), h, half, beta, r2, cathode)
    i = @index(Global, Linear)
    kick!(X, view(F, i:i, :), part, status, i:i, h)
    last_drift!(X, part, status, i:i, half, beta)
    find_losses!(alive, X, status, r2, cathode, i:i)
end

# As record!, but the fifth column is the fraction of step `n`: the time needs Float64.
@kernel inbounds = true function record_kernel!(data, step, @Const(before), @Const(X), @Const(alive), z, n)
    i = @index(Global, Linear)
    z0, z1 = before[i, 5], X[i, 5]
    if alive[i] && z0 < z <= z1
        f = _short(z - z0) / _short(z1 - z0)
        for j in 1:6
            data[i, j] = j == 5 ? eltype(data)(f) : before[i, j] + f * _short(X[i, j] - before[i, j])
        end
        step[i] = n
    end
end

# The spins of the particles that record_kernel! has just recorded in step `n`.
@kernel inbounds = true function record_spin_kernel!(data, @Const(step), @Const(before), @Const(X), @Const(spin_before), @Const(spin), z, n)
    i = @index(Global, Linear)
    if step[i] == n
        f = _short(z - before[i, 5]) / _short(X[i, 5] - before[i, 5])
        for j in 1:3
            data[i, j] = spin_before[i, j] + f * _short(spin[i, j] - spin_before[i, j])
        end
    end
end

@kernel inbounds = true function fill_kernel!(a, value)
    a[@index(Global, Linear)] = value
end
@kernel inbounds = true function copy_kernel!(a, @Const(b))
    i = @index(Global, Linear)
    a[i] = b[i]
end

# ── grid kernels ─────────────────────────────────────────────────────────────

# As fill_charge!, for one node of the doubled grid.
@kernel inbounds = true function charge_kernel!(padded, @Const(counts), unit, reversed)
    i, j, k = @index(Global, NTuple)
    nx, ny, nz = size(counts)
    v = zero(eltype(padded))
    if i <= nx && j <= ny && k <= nz
        v = eltype(padded)(counts[i, j, reversed ? nz + 1 - k : k]) * unit
    end
    padded[i, j, k] = v
end

# As green_corners! and image_corners!: node k is at shift + (k - m/2)·hz.
@kernel inbounds = true function corner_kernel!(corner, hx, hy, hz, shift, m)
    i, j, k = @index(Global, NTuple)
    P = eltype(corner)
    corner[i, j, k] = _antiderivative(P(2i - 3) * hx, P(2j - 3) * hy, shift + P(2k - m) * hz)
end

# As fill_green! and fill_green_image!, for one node of the doubled grid with i <= nx and
# j <= ny, and also k <= nz without `image`. mirror_kernel! copies these to all others.
@kernel inbounds = true function green_kernel!(green, @Const(corner), scale, image)
    i, j, k = @index(Global, NTuple)
    nz = size(green, 3) ÷ 2
    cell = !image ? k : k <= nz ? k - 1 + nz : k - nz - 1
    v = zero(eltype(green))
    if k != nz + 1
        v = eltype(green)(scale * _short(_cell_difference(corner, i, j, cell)))
    end
    green[i, j, k] = v
end
@kernel inbounds = true function mirror_kernel!(green, image)
    i, j, k = @index(Global, NTuple)
    nx, ny, nz = size(green) .÷ 2
    if i > nx || j > ny || (k > nz && !image)
        v = zero(eltype(green))
        if i != nx + 1 && j != ny + 1 && k != nz + 1
            v = green[i<=nx ? i : 2nx+2-i, j<=ny ? j : 2ny+2-j, image || k <= nz ? k : 2nz+2-k]
        end
        green[i, j, k] = v
    end
end

# Product of the two halves of `a`.
@kernel inbounds = true function multiply_kernel!(product, @Const(a), n)
    i = @index(Global, Linear)
    product[i] = a[i] * a[i+n]
end

# As add_field!.
@kernel inbounds = true function field_kernel!(eb, @Const(phi), ax, ay, az, beta)
    i, j, k = @index(Global, NTuple)
    _, nx, ny, nz = size(eb)
    dx, dy, dz = _potential_difference(phi, i, j, k, nx, ny, nz)
    ex, ey = ax * dx, ay * dy
    eb[1, i, j, k] += ex
    eb[2, i, j, k] += ey
    eb[3, i, j, k] += az * dz
    eb[4, i, j, k] -= beta * ey
    eb[5, i, j, k] += beta * ex
end

# ── one step ─────────────────────────────────────────────────────────────────

# Wait for the device and read the partial results.
function _collect!(t::Tallies, backend)
    KA.synchronize(backend)
    return copyto!(t.host, t.device)
end

# Box, axes and mean γβ of the bins, as geometry!. The sums are finished in Float64.
function _geometry!(d::GridWork, w::DeviceWorkspace{T}, census, lo, hi) where {T}
    S, P = _scalar(T), _coordinate(T)
    sc, g, nb = d.sc, d.g, d.sc.bins
    if d.bins === nothing
        _set_box!(g, sc, lo[1], hi[1], lo[2], hi[2], lo[3], hi[3], 0.0, 0.0, 1.0)
        g[NGEOM+1] = sum(c -> Float64(c.qu[3]), census) / sum(c -> Float64(c.q), census)
        return nothing
    end
    n = (0.0, 0.0, 1.0)
    if sc.align
        s = ntuple(j -> sum(c -> Float64(c.qu[j]), census), 3)
        any(!iszero, s) && (n = s ./ sqrt(sum(abs2, s)))
    end
    ulo, uhi = minimum(c -> Float64(c.ulo), census), maximum(c -> Float64(c.uhi), census)
    C = eltype(d.bins.host)
    bin_kernel!(w.backend, GROUP)(d.bins.device, w.X, w.part, w.status, S(ulo), S(uhi > ulo ? nb / (uhi - ulo) : 0.0),
                           P.(n), sc.align, _nobody(C); ndrange=length(w.part))
    bins = _collect!(d.bins, w.backend)
    x = ntuple(j -> (minimum(c -> Float64(c.lo[j]), bins), maximum(c -> Float64(c.hi[j]), bins)), 3)
    _set_box!(g, sc, x[1]..., x[2]..., x[3]..., n...)
    for b in 1:nb
        q = sum(c -> Float64(c.q[b]), bins)
        g[NGEOM+b] = q > 0 ? sum(c -> Float64(c.qu[b]), bins) / q : NaN
    end
    return nothing
end

# Transforms are queued like kernels, except those of FFTW.
function _transform!(y, plan, x, backend)
    x isa Array && KA.synchronize(backend)
    return LinearAlgebra.mul!(y, plan, x)
end

# Self-field of all bins on the grid, as selffield!.
function _selffield!(d::GridWork, w::DeviceWorkspace{T}, s::StepInfo) where {T}
    S, P, backend = _scalar(T), _coordinate(T), w.backend
    g, sc = d.g, d.sc
    gd = SVector{NGEOM,P}(ntuple(i -> P(g[i]), NGEOM))
    fill_kernel!(backend)(d.eb, zero(S); ndrange=length(d.eb))
    for b in 1:sc.bins
        isnan(g[NGEOM+b]) && continue
        fill_kernel!(backend)(d.counts, zero(eltype(d.counts)); ndrange=length(d.counts))
        deposit_kernel!(backend)(Counter(d.counts, S(d.scale)), w.X, w.part, w.status, b, gd, sc; ndrange=length(w.part))
        # Lengths of the Green function are in units of the largest cell.
        gamma = _bin_gamma(g, b)
        unit = max(g[4], g[5], g[6] * gamma)
        hx, hy, hz = g[4] / unit, g[5] / unit, g[6] * gamma / unit
        nz = sc.grid[3]
        for image in (s.image ? (false, true) : (false,))
            charge_kernel!(backend)(d.padded, d.counts, T(1 / d.scale), image; ndrange=size(d.padded))
            corner = image ? d.corner_image : d.corner
            shift = image ? 2gamma * g[3] / unit + (nz - 1) * hz : 0.0
            corner_kernel!(backend)(corner, P(hx / 2), P(hy / 2), P(hz / 2), P(shift), image ? 2nz + 1 : 3; ndrange=size(corner))
            scale = (image ? -1 : 1) / (hx * hy * hz * unit * length(d.phi))
            green_kernel!(backend)(d.green, corner, S(scale), image; ndrange=(sc.grid[1], sc.grid[2], image ? 2nz : nz))
            mirror_kernel!(backend)(d.green, image; ndrange=size(d.green))
            _transform!(d.transformed, d.forward, d.input, backend)
            multiply_kernel!(backend)(d.product, d.transformed, length(d.product); ndrange=length(d.product))
            _transform!(d.phi, d.backward, d.product, backend)
            beta = (image ? -1 : 1) * g[NGEOM+b] / gamma
            field_kernel!(backend)(d.eb, d.phi, S(-0.5 * s.coulomb * gamma / g[4]), S(-0.5 * s.coulomb * gamma / g[5]),
                                   S(-0.5 * s.coulomb / (gamma * g[6])), S(beta); ndrange=sc.grid)
        end
    end
    gather_kernel!(backend)(w.fields, w.X, w.status, d.eb, gd, sc; ndrange=length(w.part))
    return nothing
end

# Wakefields and CSR, one after another, as linefields!. The first column of the arrays of the
# processor is enough.
function _linefields!(d::DeviceLines, w::DeviceWorkspace{T}, sim::Simulation, s::StepInfo) where {T}
    S, P, backend, n = _scalar(T), _coordinate(T), w.backend, length(w.part)
    g, rho, field = d.work.g, d.work.rho, d.work.field
    for effect in _line_effects(sim)
        f = line_frame(effect, sim.plan, s.step)
        frame = LineFrame{P}(f)
        line_census_kernel!(backend, GROUP)(d.census.device, w.X, w.status, frame, _nobody(eltype(d.census.host)); ndrange=n)
        census = _collect!(d.census, backend)
        _set_line!(g, 1, minimum(c -> Float64(c.lo), census), maximum(c -> Float64(c.hi), census), f.cells)
        kernel = line_kernel!(d.work.cache, effect, f, sim.plan, s.step, _line_ends(g, 1, f.cells)...)
        kernel === nothing && continue
        gd = SMatrix{2,1,P}(P(g[1, 1]), P(g[2, 1]))
        across = max(maximum(c -> Float64(c.across), census), 1e-30)
        fill_kernel!(backend)(d.counts, Int32(0); ndrange=length(d.counts))
        line_deposit_kernel!(backend)(LineCounter(d.counts, S(d.scale), S(1 / across)), w.X, w.part, w.status, gd, frame; ndrange=n)
        KA.synchronize(backend)
        copyto!(d.host, d.counts)
        for j in axes(d.host, 2), c in 1:3
            rho[c, j, 1] = d.host[c, j] / d.scale * (c == 1 ? 1.0 : across)
        end
        line_field!(field, rho, g, 1, f.cells, kernel.lag, kernel.longitudinal, kernel.transverse, s.coulomb)
        copyto!(d.field, S.(@view field[:, :, 1:1]))
        line_gather_kernel!(backend)(w.fields, w.X, w.status, d.field, gd, frame; ndrange=n)
    end
    return nothing
end

function _step!(w::DeviceWorkspace{T}, spin, elements, sim::Simulation, b::Bunch, step) where {T}
    dt = sim.plan.dts[step]
    S, P, backend, n = _scalar(T), _coordinate(T), w.backend, length(w.part)
    beta = sim.cathode === nothing ? 0.0 : sim.cathode.beta
    half = C_LIGHT * dt / 2
    reach = sim.cathode === nothing ? -Inf : -2beta * half
    start_kernel!(backend, GROUP)(w.census.device, w.X, w.part, w.status, w.alive, P(reach), S(half), S(beta),
                           _nobody(eltype(w.census.host)); ndrange=n)
    census = _collect!(w.census, backend)
    any(c -> c.left > 0, census) || error("all particles were lost by t = $(b.t) s")
    flying = sum(c -> Int(c.flying), census)
    lo = ntuple(j -> minimum(c -> Float64(c.lo[j]), census), 3)
    hi = ntuple(j -> maximum(c -> Float64(c.hi[j]), census), 3)
    s = _step_info(sim, n, flying, sum(c -> Float64(c.z), census) / max(flying, 1), b.charge, b.species, b.t, step)
    if s.selffield
        _geometry!(w.grid, w, census, lo, hi)
        _selffield!(w.grid, w, s)
    else
        fill_kernel!(backend)(w.fields, zero(S); ndrange=length(w.fields))
    end
    s.lines && _linefields!(w.lines, w, sim, s)
    margin = 1e-6 * (abs(lo[3]) + abs(hi[3]))
    for el in elements
        z1, z2 = zrange(el.host)
        (z1 <= hi[3] + margin && z2 >= lo[3] - margin) || continue
        cs = phasor(el.host, s.t + dt / 2)
        external_kernel!(backend)(w.fields, w.X, w.status, el.element, S(z1), S(z2), S(cs[1]), S(cs[2]); ndrange=n)
    end
    spin === nothing || precess_kernel!(backend)(spin, w.X, w.fields, w.part, w.status, S(s.h), S(s.anomaly); ndrange=n)
    finish_kernel!(backend)(w.X, w.alive, w.fields, w.part, w.status, S(s.h), S(half), S(beta), S(sim.line.aperture^2),
                            sim.cathode !== nothing; ndrange=n)
    return nothing
end

# ── driver ───────────────────────────────────────────────────────────────────

_store!(to, x::AbstractArray{T}) where {T} = eltype(to) === T ? copyto!(to, x) : copyto!(to, map(eltype(to), x))
function _load!(to::Array, x, backend)
    KA.synchronize(backend)
    eltype(x) === eltype(to) ? copyto!(to, x) : map!(eltype(to), to, copyto!(Array{eltype(x)}(undef, size(x)), x))
end
function _load!(b::Bunch, w::DeviceWorkspace, spin)
    _load!(b.X, w.X, w.backend)
    spin === nothing || _load!(b.spin, spin, w.backend)
    _load!(b.alive, w.alive, w.backend)
    any(b.alive) || error("all particles were lost by t = $(b.t) s")
    return b
end

function TimePad._propagate!(b::Bunch, sim::Simulation, w::DeviceWorkspace{T}, every, screens) where {T}
    size(w.X, 1) == length(b) || throw(DimensionMismatch("the workspace is for $(size(w.X, 1)) particles, not $(length(b))"))
    S, P, backend, n = _scalar(T), _coordinate(T), w.backend, length(b)
    elements = [_device_element(S, w, el) for group in sim.line.groups for el in group]
    stats = typeof(beam_stats(b))[]
    every > 0 && push!(stats, beam_stats(b))
    _store!(w.X, b.X)
    _store!(w.alive, b.alive)
    spins() = b.spin === nothing ? nothing : KA.allocate(backend, P, (n, 3))
    spin, spin_before = spins(), isempty(screens) ? nothing : spins()
    spin === nothing || _store!(spin, b.spin)
    records = map(screens) do screen
        data, step = KA.allocate(backend, P, (n, 6)), KA.allocate(backend, Int32, (n,))
        fill_kernel!(backend)(data, P(NaN); ndrange=length(data))
        fill_kernel!(backend)(step, Int32(0); ndrange=n)
        spin_data = spins()
        spin_data === nothing || fill_kernel!(backend)(spin_data, P(NaN); ndrange=length(spin_data))
        return (; screen, data, step, spin=spin_data)
    end
    times = Float64[]
    for (i, dt) in enumerate(sim.plan.dts)
        isempty(records) || copy_kernel!(backend)(w.before, w.X; ndrange=length(w.X))
        spin_before === nothing || copy_kernel!(backend)(spin_before, spin; ndrange=length(spin))
        _step!(w, spin, elements, sim, b, i)
        for r in records
            record_kernel!(backend)(r.data, r.step, w.before, w.X, w.alive, P(r.screen.z), Int32(i); ndrange=n)
            r.spin === nothing || record_spin_kernel!(backend)(r.spin, r.step, w.before, w.X, spin_before, spin, P(r.screen.z), Int32(i); ndrange=n)
        end
        push!(times, b.t)
        b.t += dt
        every > 0 && i < length(sim.plan) && i % every == 0 && push!(stats, beam_stats(_load!(b, w, spin)))
    end
    _load!(b, w, spin)
    every > 0 && push!(stats, beam_stats(b))
    for r in records
        data, step = _load!(zeros(n, 6), r.data, backend), _load!(zeros(Int32, n), r.step, backend)
        for i in 1:n
            step[i] > 0 && (data[i, 5] = times[step[i]] + data[i, 5] * sim.plan.dts[step[i]])
        end
        r.screen.data = data
        r.screen.spin = r.spin === nothing ? nothing : _load!(zeros(n, 3), r.spin, backend)
    end
    return stats
end

end # module TimePadGPUExt
