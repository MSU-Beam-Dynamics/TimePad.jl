# Forces that depend on the line density of the bunch: wakefields of the surroundings, and
# coherent synchrotron radiation (CSR).
#
# Both are E(ζ) = Σ_m w_m λ(ζ - lag_m) along an axis that moves with the bunch. The sum is a
# quadrature whose nodes depend on the step and on the length of the bunch rounded up to a
# power of two, but not on the particles. So a step stays a smooth function of them, and only
# the small functions over plain arrays at the end of this file have adjoints. The steps of
# the calculation are those of the space charge: geometry, deposit, field, gather.

# ── wake functions ───────────────────────────────────────────────────────────

const Z0_C = 1 / EPS0       # Z0·c [V·m/C]

"""
    Wakefield(longitudinal, transverse=nothing; zedge, length, fringe=2e-3,
              origin=(0,0,0), pitch=0, yaw=0, cells=64)

Short-range wakefield of a structure from `zedge` over `length`. For [`Simulation`](@ref).

`longitudinal(s)` in V/(C·m) and `transverse(s)` in V/(C·m²) are the wakes per metre of
structure at the distance `s >= 0` behind a point charge: positive values take energy from the
particles behind, and deflect them towards the side on which the charge passed. See
[`structure_wake`](@ref), [`resistive_wall_wake`](@ref) and [`WakeTable`](@ref); any other
function will do. Give `nothing` for a wake that is not wanted.

The transverse wake is that of the dipole, in proportion to the distance of the charge from the
axis. `fringe` rounds both ends with a tanh of that length, so that the kick does not depend on
where the steps fall. The axis is moved and turned as by [`Placed`](@ref). `cells` is the
number of cells for the line density of the bunch.

Such wakes assume a bunch at nearly the speed of light, and one that is short compared with the
structure.
"""
struct Wakefield{L,T}
    longitudinal::L
    transverse::T
    zedge::Float64
    length::Float64
    fringe::Float64
    origin::SVector{3,Float64}
    pitch::Float64
    yaw::Float64
    cells::Int
end
function Wakefield(longitudinal, transverse=nothing; zedge::Real, length::Real, fringe::Real=2e-3, origin=(0.0, 0.0, 0.0),
                   pitch::Real=0.0, yaw::Real=0.0, cells::Integer=64)
    longitudinal === transverse === nothing && throw(ArgumentError("a Wakefield needs a wake function"))
    length > 0 || throw(ArgumentError("the length of the structure must be positive"))
    fringe >= 0 || throw(ArgumentError("fringe must not be negative"))
    _check_cells(cells)
    return Wakefield(longitudinal, transverse, Float64(zedge), Float64(length), Float64(fringe), SVector{3,Float64}(origin),
                     Float64(pitch), Float64(yaw), Int(cells))
end
_check_cells(cells) = cells >= 16 || throw(ArgumentError("the line density needs at least 16 cells"))
Base.show(io::IO, w::Wakefield) = print(io, "Wakefield(", w.zedge, " … ", w.zedge + w.length, " m",
    w.longitudinal === nothing ? "" : ", longitudinal", w.transverse === nothing ? "" : ", transverse", ")")

"""
    CSR(; cells=64)

Coherent synchrotron radiation: the force along its path that a bunch exerts on itself when the
path is curved. For [`Simulation`](@ref).

The bunch is a line charge that keeps its shape and follows the path of the reference particle
in the [`StepPlan`](@ref), which [`plan_steps`](@ref) records. Its field is that of Liénard and
Wiechert, so the entrance and the exit of bends, drifts behind them and any energy are
included. The Coulomb field of the same charge on a straight line is subtracted, because the
space charge has it already (D. Sagan et al., PRST-AB 12, 040703 (2009)).

Not included are the size of the bunch across the path, transverse forces, the shielding by the
vacuum chamber, changes of the energy or of the shape while the radiation catches up, and
incoherent radiation. The path stays that of the plan when settings vary; plan again after a
large change.

`cells` is the number of cells for the line density. More cells resolve more structure in the
bunch, and more noise.
"""
struct CSR
    cells::Int
    CSR(; cells::Integer=64) = (_check_cells(cells); new(cells))
end

"""
    structure_wake(; iris, gap, period) -> (longitudinal, transverse)

Wakes of a periodic accelerating structure with iris radius `iris`, `gap` between irises and
`period` [m], from the fits by K. Bane (SLAC-PUB-7862 and 9663). They were made for
0.34 ≤ iris/period ≤ 0.69, 0.54 ≤ gap/period ≤ 0.89 and distances up to 0.15 periods.

    Wakefield(structure_wake(; iris, gap, period)...; zedge, length)
"""
function structure_wake(; iris::Real, gap::Real, period::Real)
    0 < iris && 0 < gap < period || throw(ArgumentError("a structure needs iris > 0 and 0 < gap < period"))
    s1 = 0.41 * iris^1.8 * gap^1.6 / period^2.4
    s2 = 0.169 * iris^1.79 * gap^0.38 / period^1.17
    longitudinal(s) = Z0_C / (pi * iris^2) * exp(-sqrt(s / s1))
    transverse(s) = 4 * Z0_C * s2 / (pi * iris^4) * (1 - (1 + sqrt(s / s2)) * exp(-sqrt(s / s2)))
    return longitudinal, transverse
end

"""
    resistive_wall_wake(; radius, conductivity) -> (longitudinal, transverse)

Short-range wakes of a round pipe of the given `radius` [m] and dc `conductivity` [S/m] (K. Bane
and M. Sands, SLAC-PUB-95-7074), for bunches that are short compared with
`radius²/s0` with `s0 = (2 radius² / (Z0 conductivity))^(1/3)`.

    Wakefield(resistive_wall_wake(; radius=5e-3, conductivity=5.8e7)...; zedge, length)
"""
function resistive_wall_wake(; radius::Real, conductivity::Real)
    radius > 0 && conductivity > 0 || throw(ArgumentError("radius and conductivity must be positive"))
    s0 = cbrt(2 * radius^2 / (Z0_C / C_LIGHT * conductivity))
    # ∫ x² f(x²) / (x⁶ + 8) dx from 0 to ∞. In log x the trapezoidal rule is exact to rounding.
    integral(f) = 0.1 * sum(v -> (x2 = exp(2v); x2 * sqrt(x2) * f(x2) / (x2^3 + 8)), -14:0.1:14)
    k = sqrt(3.0)
    function longitudinal(s)
        t = s / s0
        return 4 * Z0_C / (pi * radius^2) * (exp(-t) * cos(k * t) / 3 - sqrt(2) / pi * integral(x2 -> exp(-x2 * t)))
    end
    # 2/radius² times the integral of the longitudinal wake.
    function transverse(s)
        t = s / s0
        return 8 * Z0_C * s0 / (pi * radius^4) * ((1 + exp(-t) * (k * sin(k * t) - cos(k * t))) / 12 -
                                                  sqrt(2) / pi * integral(x2 -> -expm1(-x2 * t) / x2))
    end
    return longitudinal, transverse
end

"""
    WakeTable(s, values)

A wake function from a table, for [`Wakefield`](@ref), with linear interpolation. `s` starts at
0 and increases. A bunch that is longer than the table is refused.
"""
struct WakeTable
    s::Vector{Float64}
    values::Vector{Float64}
    function WakeTable(s, values)
        length(s) == length(values) >= 2 || throw(DimensionMismatch("a wake table needs as many distances as values, at least 2"))
        s[1] == 0 && issorted(s; lt=<=) || throw(ArgumentError("the distances of a wake table must start at 0 and increase"))
        all(isfinite, s) && all(isfinite, values) || throw(ArgumentError("a wake table must be finite"))
        return new(s, values)
    end
end
function (w::WakeTable)(s)
    s <= w.s[end] || return 0.0
    i = clamp(searchsortedlast(w.s, s), 1, length(w.s) - 1)
    t = (s - w.s[i]) / (w.s[i+1] - w.s[i])
    return (1 - t) * w.values[i] + t * w.values[i+1]
end
_reach(w) = Inf
_reach(w::WakeTable) = w.s[end]

# For the fingerprint of a surrogate: a wake function counts by its values.
_hash_wake(::Nothing, h) = hash(nothing, h)
_hash_wake(w::WakeTable, h) = hash((w.s, w.values), h)
_hash_wake(w, h) = hash([w(s) for s in exp10.(-7:0.05:-1)], h)
_hash_effect(w::Wakefield, h) = hash((w.zedge, w.length, w.fringe, w.origin, w.pitch, w.yaw, w.cells),
                                     _hash_wake(w.transverse, _hash_wake(w.longitudinal, h)))

# ── path of the reference particle ───────────────────────────────────────────

# Position and momentum γβ of the reference particle before every step and after the last. In
# between it is taken to move on an arc.
struct ReferencePath
    r::Vector{SVector{3,Float64}}
    u::Vector{SVector{3,Float64}}
end
steps(p::ReferencePath) = length(p.r) - 1
_tangent(p::ReferencePath, i) = normalize(p.u[i])

# Length of the arc of step i and its curvature; 0 for less than 1e-10 rad.
function _arc(p::ReferencePath, i)
    a, b = _tangent(p, i), _tangent(p, i + 1)
    half = asin(min(1.0, norm(b - a) / 2))
    chord = norm(p.r[i+1] - p.r[i])
    half < 5e-11 && return chord, 0.0
    len = chord * half / sin(half)
    return len, 2half / len
end

# ── quadrature ───────────────────────────────────────────────────────────────

# Nodes for E(ζ) = coulomb · Σ weights · λ(ζ - lag). `coulomb` is q/4πε0 of a particle, and λ
# the number of particles per metre.
struct LineKernel
    lag::Vector{Float64}
    longitudinal::Vector{Float64}
    transverse::Vector{Float64}     # empty, or for the dipole moment of the line density
end

# Gauss-Legendre rule with 4 points on (0, 1).
const GAUSS_X = (1 .+ (-1, -1, 1, 1) .* sqrt.((3 .+ (2, -2, -2, 2) .* sqrt(6 / 5)) ./ 7)) ./ 2
const GAUSS_W = (18 .+ (-1, 1, 1, -1) .* sqrt(30)) ./ 72

const PANELS = 32       # panels over the length of the kernel; near its singular point they are shorter

# `reach` is at least the length of the bunch.
function line_kernel(w::Wakefield, reach)
    lag, along, across = Float64[], Float64[], Float64[]
    a = 0.0
    while a < reach
        b = a + clamp(a, reach * 2.0^-20, reach / PANELS)
        for (x, q) in zip(GAUSS_X, GAUSS_W)
            s = a + (b - a) * x
            # From here, sources are ahead, and the force on equal charges behind is a loss.
            push!(lag, -s)
            push!(along, w.longitudinal === nothing ? 0.0 : -4pi * EPS0 * q * (b - a) * w.longitudinal(s))
            w.transverse === nothing || push!(across, 4pi * EPS0 * q * (b - a) * w.transverse(s))
        end
        a = b
    end
    return LineKernel(lag, along, across)
end

# Kernel of the CSR in the middle of step `i`, for a line charge with the velocity of the
# reference particle there.
function csr_kernel(p::ReferencePath, i, reach)
    kernel = LineKernel(Float64[], Float64[], Float64[])
    ub = (norm(p.u[i]) + norm(p.u[i+1])) / 2
    gamma = sqrt(1 + ub^2)
    beta = ub / gamma
    reach > 0 && beta > 0 || return kernel
    _march!(kernel, p, i, 1, gamma, beta, reach)
    _march!(kernel, p, i, -1, gamma, beta, reach)
    return kernel
end

# The field at the middle of step `i` of charges that were a path length u behind it (side = 1) or
# ahead of it (side = -1) when they emitted it.
function _march!(kernel, p::ReferencePath, i, side, gamma, beta, reach)
    a, b = _tangent(p, i), _tangent(p, i + 1)
    observer = normalize(a + b)
    len, k = _arc(p, i)
    arc = Arc(zero(a), observer, k > 0 ? normalize(b - a) : zero(a), k, len / 2, 0.0, side)
    bent = false                                    # nothing but Coulomb field while the path is straight
    while true
        bent |= arc.k > 0
        done = bent ? _emission!(kernel, arc, observer, gamma, beta, reach) : !isfinite(arc.len) || abs(_lag(arc, arc.len, beta)) > reach
        done && return kernel
        start, u = _place(arc, arc.len)[1], arc.u + arc.len
        i -= side
        if 1 <= i <= steps(p)
            len, k = _arc(p, i)
            a, b = _tangent(p, i), _tangent(p, i + 1)
            normal = k > 0 ? normalize(side > 0 ? b * dot(a, b) - a : b - a * dot(a, b)) : zero(a)
            arc = Arc(start, side > 0 ? b : a, normal, k, len, u, side)
        else                # the path is straight before the first step and after the last
            arc = Arc(start, _tangent(p, side > 0 ? 1 : steps(p) + 1), zero(a), 0.0, Inf, u, side)
        end
    end
end

# An arc of the path, gone through away from the observer.
struct Arc
    start::SVector{3,Float64}       # vector from its beginning to the observer
    tangent::SVector{3,Float64}     # there, in the direction of motion
    normal::SVector{3,Float64}      # towards the centre
    k::Float64                      # curvature
    len::Float64
    u::Float64                      # path length from the observer to its beginning
    side::Int
end
# Vector to the observer, tangent and curvature at the path length v from the beginning.
@inline function _place(c::Arc, v)
    c.k > 0 || return c.start + (c.side * v) * c.tangent, c.tangent, zero(c.normal)
    sn, cs = sincos(c.k * v)
    return c.start + (c.side * sn / c.k) * c.tangent - (2 * sin(c.k * v / 2)^2 / c.k) * c.normal,
           cs * c.tangent - (c.side * sn) * c.normal, c.k * (cs * c.normal + (c.side * sn) * c.tangent)
end
# A charge emits at the path length s(t) + ζ' - β L, where L is the distance to the observer at
# s(t) + ζ. So it is seen from the path length u behind the observer if ζ - ζ' = u - β L.
@inline _lag(c::Arc, v, beta) = c.side * (c.u + v) - beta * norm(_place(c, v)[1])

# Append the nodes on one arc. Returns whether the kernel has reached its end.
function _emission!(kernel, c::Arc, observer, gamma, beta, reach)
    slip = 1 / (gamma^2 * (1 + beta))       # 1 - β
    v, lag = 0.0, _lag(c, 0.0, beta)
    while v < c.len
        abs(lag) < reach || return true
        # Panels double in length away from u = 0, and are short compared with the bunch.
        d = min(c.len - v, c.u + v > 0 ? c.u + v : 0.02 / (c.k * gamma))
        next = _lag(c, v + d, beta)
        while abs(next - lag) > reach / PANELS
            d /= 2
            next = _lag(c, v + d, beta)
        end
        for (x, q) in zip(GAUSS_X, GAUSS_W)
            w = v + d * x
            u = c.u + w
            if c.u == 0 && c.side > 0 && c.k > 0
                # On the arc of the observer, without the cancellation of 1 - β n·t to 1/2γ².
                h = c.k * w / 2
                sn, cs = sincos(h)
                l = 2 * sn / c.k
                j = slip + 2beta * sin(h / 2)^2                     # 1 - β n·t = d lag / du
                s = u * (slip + beta * _sine_defect(h))
                along = slip - 2 * sin(h / 2)^2 + 2beta * sn^2      # (n - β t)·observer
                inward, back = c.k * sn, c.k * sin(2h)              # n·curvature, observer·curvature
            else
                r, t, curvature = _place(c, w)
                l = norm(r)
                n = r / l
                j = 1 - beta * dot(n, t)
                s = c.side * u - beta * l
                along = dot(n, observer) - beta * dot(t, observer)
                inward, back = dot(n, curvature), dot(observer, curvature)
            end
            field = along / (gamma * j * l)^2 + beta^2 * (along * inward / j - back) / (j * l)
            push!(kernel.lag, s)
            push!(kernel.longitudinal, q * d * (field - sign(s) * j / (gamma * s)^2))
        end
        v += d
        lag = next
    end
    return false
end
# 1 - sin(x)/x
@inline _sine_defect(x) = abs(x) > 0.3 ? 1 - sin(x) / x : (y = x * x; y / 6 * (1 - y / 20 * (1 - y / 42 * (1 - y / 72 * (1 - y / 110)))))

# ── axis of an effect in one step ────────────────────────────────────────────

# ζ is the distance from `origin` along `axis`. `P` is the number type of coordinates.
struct LineFrame{P}
    origin::SVector{3,P}
    axis::SVector{3,P}
    turn::SVector{3,P}      # change of the axis per metre of ζ
    e1::SVector{3,P}        # axes across
    e2::SVector{3,P}
    length::P               # of the structure, from ζ = 0; 0 for an effect that acts everywhere
    fringe::P
    cells::Int
    transverse::Bool
end
LineFrame{P}(f::LineFrame) where {P} =
    LineFrame{P}(P.(f.origin), P.(f.axis), P.(f.turn), P.(f.e1), P.(f.e2), P(f.length), P(f.fringe), f.cells, f.transverse)

function line_frame(w::Wakefield, plan, step)
    sp, cp = sincos(w.pitch)
    sy, cy = sincos(w.yaw)
    axis = SVector(sy * cp, -sp, cy * cp)       # as in _placement
    e1, e2 = SVector(cy, 0.0, -sy), SVector(sy * sp, cp, cy * sp)
    return LineFrame{Float64}(w.origin + w.zedge * axis, axis, zero(axis), e1, e2, w.length, w.fringe, w.cells, w.transverse !== nothing)
end
function line_frame(w::CSR, plan, step)
    p, i = plan.path, plan.offset + step
    a, b = _tangent(p, i), _tangent(p, i + 1)
    axis = normalize(a + b)
    k = _arc(p, i)[2]
    turn = k > 0 ? k * normalize(b - a) : zero(a)
    return LineFrame{Float64}((p.r[i] + p.r[i+1]) / 2, axis, turn, zero(a), zero(a), 0.0, 0.0, w.cells, false)
end

# Whether the effect acts on a bunch from ζ = lo to hi, and its kernel.
function line_kernel!(cache, w::Wakefield, f::LineFrame, plan, step, lo, hi)
    margin = 12 * f.fringe
    hi >= -margin && lo <= f.length + margin || return nothing
    for wake in (w.longitudinal, w.transverse)
        hi - lo <= _reach(wake) || throw(ArgumentError("the bunch is $(hi - lo) m long, but the wake table ends at $(_reach(wake)) m"))
    end
    reach = _power_of_two(hi - lo)
    return get!(() -> line_kernel(w, reach), cache, (w, reach))
end
function line_kernel!(cache, w::CSR, f::LineFrame, plan, step, lo, hi)
    kernel = csr_kernel(plan.path, plan.offset + step, _power_of_two(hi - lo))
    return isempty(kernel.lag) ? nothing : kernel
end
_power_of_two(x) = exp2(ceil(log2(max(x, LINE_FLOOR))))

# ── particles <-> line ───────────────────────────────────────────────────────
# `g[:, k]` is the position of the first node of effect k and the distance of its nodes.

const LINE_PAD = 3          # empty cells at either end, so that λ is zero at the ends
const LINE_FLOOR = 1e-9     # shortest bunch [m]

@inline function _along(X, i, f::LineFrame)
    @inbounds return (X[i, 1] - f.origin[1]) * f.axis[1] + (X[i, 3] - f.origin[2]) * f.axis[2] + (X[i, 5] - f.origin[3]) * f.axis[3]
end
@inline function _across(X, i, f::LineFrame)
    @inbounds x, y, z = _short(X[i, 1] - f.origin[1]), _short(X[i, 3] - f.origin[2]), _short(X[i, 5] - f.origin[3])
    return x * _short(f.e1[1]) + y * _short(f.e1[2]) + z * _short(f.e1[3]), x * _short(f.e2[1]) + y * _short(f.e2[2]) + z * _short(f.e2[3])
end

function line_geometry!(g, k, X, status, f::LineFrame)
    lo, hi = Inf, -Inf
    @inbounds for i in axes(X, 1)
        status[i] > 0 || continue
        s = _along(X, i, f)
        s < lo && (lo = s)
        s > hi && (hi = s)
    end
    _set_line!(g, k, lo, hi, f.cells)
    return nothing
end
@inline function _set_line!(g, k, lo, hi, cells)
    h = max(hi - lo, LINE_FLOOR) / (cells - 1 - 2LINE_PAD)
    @inbounds g[1, k] = lo - LINE_PAD * h
    @inbounds g[2, k] = h
    return nothing
end
# Ends of the bunch, back from the geometry.
_line_ends(g, k, cells) = (g[1, k] + LINE_PAD * g[2, k], g[1, k] + (cells - 1 - LINE_PAD) * g[2, k])

# Number of particles, and its products with both coordinates across, per node.
function line_deposit!(rho, X, part, status, g, k, f::LineFrame, range)
    @inbounds for i in range
        status[i] > 0 || continue
        j, w1, w2, w3 = _stencil(_short(_along(X, i, f) - g[1, k]) / _short(g[2, k]), 2)
        q = part[i]
        _deposit!(rho, q * w1, 1, j + 1)
        _deposit!(rho, q * w2, 1, j + 2)
        _deposit!(rho, q * w3, 1, j + 3)
        f.transverse || continue
        x1, x2 = _across(X, i, f)
        _deposit!(rho, q * x1 * w1, 2, j + 1)
        _deposit!(rho, q * x1 * w2, 2, j + 2)
        _deposit!(rho, q * x1 * w3, 2, j + 3)
        _deposit!(rho, q * x2 * w1, 3, j + 1)
        _deposit!(rho, q * x2 * w2, 3, j + 2)
        _deposit!(rho, q * x2 * w3, 3, j + 3)
    end
    return nothing
end

# Field on the nodes: along the axis, and along e1 and e2.
function line_field!(field, rho, g, k, cells, lag, longitudinal, transverse, coulomb)
    inverse = 1 / g[2, k]
    scale = coulomb * inverse
    across = !isempty(transverse)
    @inbounds for j in 1:cells
        e, e1, e2 = 0.0, 0.0, 0.0
        for m in eachindex(lag)
            s = (j - 1) - lag[m] * inverse
            0.5 <= s < cells - 1.5 || continue
            i, w1, w2, w3 = _stencil(s, 2)
            e += longitudinal[m] * (w1 * rho[1, i+1, k] + w2 * rho[1, i+2, k] + w3 * rho[1, i+3, k])
            across || continue
            e1 += transverse[m] * (w1 * rho[2, i+1, k] + w2 * rho[2, i+2, k] + w3 * rho[2, i+3, k])
            e2 += transverse[m] * (w1 * rho[3, i+1, k] + w2 * rho[3, i+2, k] + w3 * rho[3, i+3, k])
        end
        field[1, j, k] = scale * e
        field[2, j, k] = scale * e1
        field[3, j, k] = scale * e2
    end
    return nothing
end

# Add the field of effect k at the particles to F.
function line_gather!(F, X, status, field, g, k, f::LineFrame, range)
    first_ = first(range)
    @inbounds for i in range
        status[i] > 0 || continue
        s = _along(X, i, f)
        j, w1, w2, w3 = _stencil(_short(s - g[1, k]) / _short(g[2, k]), 2)
        s = _short(s)
        w = one(s)
        if f.length > 0
            len, fringe = _short(f.length), _short(f.fringe)
            w = iszero(fringe) ? ifelse(0 <= s <= len, w, zero(w)) : _edge_profile(s, zero(s), len, fringe)[1]
        end
        w1, w2, w3 = w * w1, w * w2, w * w3
        e = w1 * field[1, j+1, k] + w2 * field[1, j+2, k] + w3 * field[1, j+3, k]
        n = i - first_ + 1
        F[n, 1] += e * (_short(f.axis[1]) + s * _short(f.turn[1]))
        F[n, 2] += e * (_short(f.axis[2]) + s * _short(f.turn[2]))
        F[n, 3] += e * (_short(f.axis[3]) + s * _short(f.turn[3]))
        f.transverse || continue
        e1 = w1 * field[2, j+1, k] + w2 * field[2, j+2, k] + w3 * field[2, j+3, k]
        e2 = w1 * field[3, j+1, k] + w2 * field[3, j+2, k] + w3 * field[3, j+3, k]
        F[n, 1] += e1 * _short(f.e1[1]) + e2 * _short(f.e2[1])
        F[n, 2] += e1 * _short(f.e1[2]) + e2 * _short(f.e2[2])
        F[n, 3] += e1 * _short(f.e1[3]) + e2 * _short(f.e2[3])
    end
    return nothing
end

# ── driver ───────────────────────────────────────────────────────────────────

struct LineWork
    frames::Vector{LineFrame{Float64}}  # of the effects that act in this step
    kernels::Vector{LineKernel}
    g::Matrix{Float64}
    rho::Array{Float64,3}
    field::Array{Float64,3}
    blocks::Vector{Matrix{Float64}}
    cache::Dict{Any,LineKernel}
end
function LineWork(effects)
    n, cells = length(effects), maximum(e -> e.cells, effects)
    return LineWork(LineFrame{Float64}[], LineKernel[], zeros(2, n), zeros(3, cells, n), zeros(3, cells, n),
                    [zeros(3, cells) for _ in 1:DEPOSIT_BLOCKS], Dict{Any,LineKernel}())
end

# Fields of all effects on their nodes, from the particles in flight.
function linefields!(w::LineWork, effects, plan, step, X, part, status, coulomb, threaded)
    empty!(w.frames)
    empty!(w.kernels)
    n = size(X, 1)
    for effect in effects
        k = length(w.frames) + 1
        f = line_frame(effect, plan, step)
        line_geometry!(w.g, k, X, status, f)
        kernel = line_kernel!(w.cache, effect, f, plan, step, _line_ends(w.g, k, f.cells)...)
        kernel === nothing && continue
        push!(w.frames, f)
        push!(w.kernels, kernel)
        _pfor(DEPOSIT_BLOCKS, threaded) do b
            fill!(w.blocks[b], 0.0)
            line_deposit!(w.blocks[b], X, part, status, w.g, k, f, _block(n, DEPOSIT_BLOCKS, b))
        end
        @views w.rho[:, :, k] .= w.blocks[1]
        for b in 2:DEPOSIT_BLOCKS
            @views w.rho[:, :, k] .+= w.blocks[b]
        end
        line_field!(w.field, w.rho, w.g, k, f.cells, kernel.lag, kernel.longitudinal, kernel.transverse, coulomb)
    end
    return nothing
end
