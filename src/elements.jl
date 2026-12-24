# External fields. Every element gives (Ex, Ey, Ez, Bx, By, Bz) in V/m and T at a
# point of the laboratory frame; overlapping elements simply add.
#
# `emfield(el, x, y, z, c, s)` receives `(c, s) = phasor(el, t)`, which is common to
# all particles of a step. The coordinates may be Float64, PolySeries CTPS or, on a device
# without Float64, Single.

"""
Supertype of everything a [`Beamline`](@ref) can hold.

An element of your own is a `struct` with a method of `TimePad.emfield(el, x, y, z, c, s)`,
which returns `SVector(Ex, Ey, Ez, Bx, By, Bz)`, and one of `TimePad.zrange(el)`, the range of
`z` outside which its field is zero; `TimePad.phasor(el, t)` gives `(c, s)` if it depends on
time. For tracking in single precision, which is all that Apple GPUs do, its fields need the
types of parameters, as in `struct MyField{T} <: FieldElement; b::T; end`, not `Float64`.
"""
abstract type FieldElement end

# The same element (or map) with other values, which may be of other types.
_rebuild(el, values) = Base.typename(typeof(el)).wrapper(values...)
_fields(el) = ntuple(i -> getfield(el, i), fieldcount(typeof(el)))

"Time factors `(cos, sin)` of an element at time `t`; `(1, 0)` for static fields."
@inline phasor(::FieldElement, t) = (1.0, 0.0)

"""
    RFField(map; scale, freq, phase=0, zedge=0, length=nothing)

Standing-wave cavity, or DC gap with `freq = 0`, from its on-axis `Ez` profile:
`Ez(0,0,z,t) = scale · map(z - zedge) · cos(2π freq t + phase)`, `phase` in radians.
Off axis the field is expanded to third order in `r`, as in IMPACT-T's `SolRF`.

The field acts for `0 <= z - zedge <= length` inside the map; `length = nothing`
means the whole map. A travelling wave is the sum of two standing waves.
"""
struct RFField{T<:Real,M<:AxisMap} <: FieldElement
    map::M
    scale::T
    freq::T
    phase::T
    zedge::T
    zmin::T
    zmax::T
end
function RFField(map::AxisMap; scale::Real, freq::Real, phase::Real=0.0, zedge::Real=0.0, length=nothing)
    lo, hi = _window(map, length)
    return RFField(map, Float64.((scale, freq, phase, zedge, zedge + lo, zedge + hi))...)
end
# Where a map acts, relative to its zedge.
function _window(map::AxisMap, len)
    lo, hi = axis_range(map)
    return len === nothing ? (lo, hi) : (max(lo, 0.0), min(hi, Float64(len)))
end
@inline zrange(el::RFField) = (el.zmin, el.zmax)
@inline function phasor(el::RFField, t)
    s, c = sincos(2pi * el.freq * t + el.phase)
    return (c, s)
end
@inline function emfield(el::RFField, x, y, z, c, s)
    f, f1, f2, f3 = axis_eval(el.map, z - el.zedge)
    k = 2pi * el.freq / C_LIGHT
    r2 = x * x + y * y
    g = -0.25 * (f2 + k^2 * f)
    g1 = -0.25 * (f3 + k^2 * f1)
    er = -(el.scale * c) * (0.5 * f1 + 0.25 * (g1 * r2))
    bt = (el.scale * s * k / C_LIGHT) * (0.5 * f + 0.25 * (g * r2))
    return SVector(x * er, y * er, (el.scale * c) * (f + g * r2), y * bt, -1.0 * (x * bt), zero(x))
end

"""
    SolenoidField(map; scale, zedge=0, length=nothing)
    SolenoidField(; b0, length, radius, center)

Solenoid from its on-axis `Bz` profile, `Bz(0,0,z) = scale · map(z - zedge)`,
expanded to third order in `r`. `length` limits the field as for [`RFField`](@ref).
The second form is a thin current sheet of the
given coil `length` and `radius` with peak field `b0`. Its tails fade to zero at 10 radii
from the coil.

A map that ends where the field is still finite leaves out the edge kick `q·Bz·r/2` there.
"""
struct SolenoidField{T<:Real,M<:AxisMap} <: FieldElement
    map::M
    scale::T
    zedge::T
    zmin::T
    zmax::T
end
function SolenoidField(map::AxisMap; scale::Real, zedge::Real=0.0, length=nothing)
    lo, hi = _window(map, length)
    return SolenoidField(map, Float64.((scale, zedge, zedge + lo, zedge + hi))...)
end
function SolenoidField(; b0::Real, length::Real, radius::Real, center::Real)
    h = length / 2
    peak = 2h / sqrt(h^2 + radius^2)
    edge(u) = u / sqrt(u * u + radius^2)
    reach = h + 10radius
    # 1 - s^8 to the fourth: flat over the coil, smooth to third order at the end.
    fade(s2) = (s8 = s2 * s2 * s2 * s2; f = (1.0 - s8) * (1.0 - s8); f * f)
    profile(z) = (edge(z + h) - edge(z - h)) / peak * fade(z * z / reach^2)
    return SolenoidField(AxisMap(profile, -reach, reach); scale=b0, zedge=center)
end
@inline zrange(el::SolenoidField) = (el.zmin, el.zmax)
@inline function emfield(el::SolenoidField, x, y, z, c, s)
    f, f1, f2, f3 = axis_eval(el.map, z - el.zedge)
    r2 = x * x + y * y
    br = el.scale * (0.0625 * (f3 * r2) - 0.5 * f1)
    o = zero(x)
    return SVector(o, o, o, x * br, y * br, el.scale * (f - 0.25 * (f2 * r2)))
end

# PolySeries has no tanh.
@inline _tanh(x::Real) = tanh(x)
_tanh(x::CTPS) = abs(cst(x)) > 20 ? zero(x) + sign(cst(x)) : 1.0 - 2.0 / (1.0 + exp(2.0 * x))

# Edge profile shared by the quadrupole and the dipole: g, g', g''. With
# `fringe = 0` the field is hard-edged.
@inline function _edge_profile(z, zedge, len, fringe)
    iszero(fringe) && return (one(z), zero(z), zero(z))
    w = 1.0 / fringe
    a = _tanh(w * (z - zedge))
    b = _tanh(w * (z - (zedge + len)))
    da = 1.0 - a * a
    db = 1.0 - b * b
    return (0.5 * (a - b), (0.5 * w) * (da - db), (w * w) * (b * db - a * da))
end
@inline function _edge_range(zedge, len, fringe)
    reach = 12 * fringe
    return (zedge - reach, zedge + len + reach)
end

"""
    QuadrupoleField(; gradient, zedge, length, fringe=0)

`By = gradient·x`, `Bx = gradient·y` [T/m]. For a reference particle of momentum
`P0` and charge `q`, `k1 = q·gradient/P0`: a positive gradient focuses *positive*
particles in x. `fringe > 0` rounds both ends with a tanh of that length and adds
the matching fringe field.
"""
struct QuadrupoleField{T<:Real} <: FieldElement
    gradient::T
    zedge::T
    length::T
    fringe::T
end
QuadrupoleField(; gradient::Real, zedge::Real, length::Real, fringe::Real=0.0) =
    QuadrupoleField(Float64.((gradient, zedge, length, fringe))...)
@inline zrange(el::QuadrupoleField) = _edge_range(el.zedge, el.length, el.fringe)
@inline function emfield(el::QuadrupoleField, x, y, z, c, s)
    g, g1, g2 = _edge_profile(z, el.zedge, el.length, el.fringe)
    x2 = x * x
    y2 = y * y
    q = (1.0 / 12.0) * g2
    o = zero(x)
    return SVector(o, o, o, el.gradient * (y * (g - q * (3.0 * x2 + y2))),
                   el.gradient * (x * (g - q * (x2 + 3.0 * y2))), el.gradient * (g1 * (x * y)))
end

"""
    DipoleField(; bx=0, by=0, zedge, length, fringe=0)

Straight dipole or steering magnet with midplane field `(bx, by)` in tesla. Wrap it
in [`Placed`](@ref) to rotate it, or use [`SectorField`](@ref) for a bend. Vertical edge focusing comes from the
fringe field, so a bend needs `fringe > 0`.
"""
struct DipoleField{T<:Real} <: FieldElement
    bx::T
    by::T
    zedge::T
    length::T
    fringe::T
end
DipoleField(; bx::Real=0.0, by::Real=0.0, zedge::Real, length::Real, fringe::Real=0.0) =
    DipoleField(Float64.((bx, by, zedge, length, fringe))...)
@inline zrange(el::DipoleField) = _edge_range(el.zedge, el.length, el.fringe)
@inline function emfield(el::DipoleField, x, y, z, c, s)
    g, g1, g2 = _edge_profile(z, el.zedge, el.length, el.fringe)
    o = zero(x)
    return SVector(o, o, o, el.bx * (g - 0.5 * (g2 * (x * x))), el.by * (g - 0.5 * (g2 * (y * y))),
                   g1 * (el.bx * x + el.by * y))
end

"""
    SectorField(; by, zedge, length, angle, e1=0, e2=0, fringe=0)

Sector magnet with midplane field `by` [T] between two pole faces in the x–z plane. The
reference path enters along z at `x = 0, z = zedge`, follows an arc of the given `length`
and leaves at `angle` [rad] to z, towards +x for a positive angle, as with the `yaw` of
[`Placed`](@ref).

`e1` and `e2` tilt the entrance and exit face from the normal to the path. With the sign of
`angle` they focus in y and defocus in x: `e1 = e2 = angle/2` is a rectangular magnet.

The geometry does not set the field. A particle of signed charge `q` [e] and momentum
`p = γβ·m` [eV] follows the arc if `by = -p·angle/(q·c·length)`. Its paths before and after
the magnet cross at `z = zedge + length/angle·tan(angle/2)`; whatever stands at a distance
`s` behind that point is `Placed(el; origin=(s·sin(angle), 0, z + s·cos(angle)), yaw=angle)`.

`fringe` is the length of the tanh profile across each face, with the matching fringe field to
second order in y, so it should not be shorter than the beam is high. Without it there is no
focusing in y, and the steps have to be short for the sharp edges.
"""
struct SectorField{T<:Real} <: FieldElement
    by::T
    zedge::T
    length::T
    angle::T
    e1::T
    e2::T
    fringe::T
end
function SectorField(; by::Real, zedge::Real, length::Real, angle::Real, e1::Real=0.0, e2::Real=0.0, fringe::Real=0.0)
    length > 0 || throw(ArgumentError("the length of a sector magnet must be positive"))
    abs(angle) < pi || throw(ArgumentError("a sector magnet must bend by less than 180°; use several"))
    max(abs(e1), abs(e2)) < pi / 2 || throw(ArgumentError("pole-face angles must be below 90°"))
    fringe >= 0 || throw(ArgumentError("fringe must not be negative"))
    return SectorField(Float64.((by, zedge, length, angle, e1, e2, fringe))...)
end
# The faces are oblique, so no range in z holds for every x.
@inline zrange(::SectorField) = (-Inf, Inf)
@inline function emfield(el::SectorField, x, y, z, c, s)
    h = 0.5 * el.angle
    sh, ch = sincos(h)
    chord = el.length * (abs(h) < 1e-4 ? 1.0 - h * h / 6.0 : sh / h)
    s1, c1 = sincos(el.e1)
    s2, c2 = sincos(el.angle - el.e2)
    # Distances behind the entrance and the exit face.
    d1 = x * s1 + (z - el.zedge) * c1
    d2 = (x - chord * sh) * s2 + (z - el.zedge - chord * ch) * c2
    o = zero(x)
    reach = 12 * el.fringe
    (_val(d1) >= -reach && _val(d2) <= reach) || return SVector(o, o, o, o, o, o)
    iszero(el.fringe) && return SVector(o, o, o, o, el.by * one(x), o)
    # Midplane field f = g1·g2; then By = f - y²/2·∇²f and (Bx, Bz) = y·∇f.
    w = 1.0 / el.fringe
    a = _tanh(w * d1)
    b = _tanh(w * d2)
    da = 1.0 - a * a
    db = 1.0 - b * b
    g1, g2 = 0.5 * (1.0 + a), 0.5 * (1.0 - b)
    p1, p2 = (0.5 * w) * (da * g2), (-0.5 * w) * (g1 * db)
    lap = (w * w) * (g1 * (b * db) - (a * da) * g2 - (0.5 * (s1 * s2 + c1 * c2)) * (da * db))
    return SVector(o, o, o, el.by * (y * (p1 * s1 + p2 * s2)), el.by * (g1 * g2 - 0.5 * (lap * (y * y))),
                   el.by * (y * (p1 * c1 + p2 * c2)))
end

"""
    UniformField(; e=(0,0,0), b=(0,0,0), zmin=-Inf, zmax=Inf)

Constant fields [V/m, T] between two planes.
"""
struct UniformField{T<:Real} <: FieldElement
    e::SVector{3,T}
    b::SVector{3,T}
    zmin::T
    zmax::T
end
UniformField(; e=(0.0, 0.0, 0.0), b=(0.0, 0.0, 0.0), zmin::Real=-Inf, zmax::Real=Inf) =
    UniformField(SVector{3,Float64}(e), SVector{3,Float64}(b), Float64(zmin), Float64(zmax))
@inline zrange(el::UniformField) = (el.zmin, el.zmax)
@inline function emfield(el::UniformField, x, y, z, c, s)
    o = one(x)
    return SVector(el.e[1] * o, el.e[2] * o, el.e[3] * o, el.b[1] * o, el.b[2] * o, el.b[3] * o)
end

# ── field maps ───────────────────────────────────────────────────────────────

# Map data. A type of its own, so that TimePadEnzymeExt can declare it constant:
# gradients are taken with respect to settings, not with respect to field maps.
struct FieldTable{A<:AbstractArray}
    data::A
end
Base.size(t::FieldTable, d...) = size(t.data, d...)
Base.@propagate_inbounds Base.getindex(t::FieldTable, i...) = t.data[i...]

# Cubic convolution (Catmull-Rom) weights for offset t in [0, 1): C1 in t.
@inline function _cubic_weights(t)
    t2 = t * t
    t3 = t2 * t
    return (0.5 * (2.0 * t2 - t3 - t), 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
            0.5 * (4.0 * t2 - 3.0 * t3 + t), 0.5 * (t3 - t2))
end

"""
    FieldMap2D(r, z; ez, er, bphi=0, br=0, bz=0, scale=1, freq=0, phase=0, zedge=0)

Cylindrically symmetric field map on uniform grids `r` (starting at 0) and `z`;
each component is a `length(r)×length(z)` matrix. Electric components vary as
`cos(2π freq t + phase)`. With `freq > 0` magnetic components vary as `sin`, i.e.
the map holds `B = -curl(E)/ω`; with `freq = 0` they are static.

Internally `Er/r`, `Bphi/r`, `Br/r`, `Ez` and `Bz` are resampled in `r²` and
interpolated with cubic convolution. They are smooth functions of `r²`, so the
field and its derivatives are regular on the axis.
"""
struct FieldMap2D{T<:Real,F<:FieldTable} <: FieldElement
    table::F                                    # (Er/r, Ez, Bphi/r, Br/r, Bz) on (r², z)
    dr2::T
    z0::T
    dz::T
    scale::T
    freq::T
    phase::T
    zedge::T
end
function FieldMap2D(r::AbstractVector, z::AbstractVector; ez=nothing, er=nothing, bphi=nothing, br=nothing,
                    bz=nothing, scale::Real=1.0, freq::Real=0.0, phase::Real=0.0, zedge::Real=0.0)
    nr, nz = length(r), length(z)
    _check_uniform(r, "r")
    _check_uniform(z, "z")
    iszero(r[1]) || throw(ArgumentError("the r grid must start on the axis"))
    components = map((er, ez, bphi, br, bz)) do f
        f === nothing && return zeros(nr, nz)
        size(f) == (nr, nz) || throw(DimensionMismatch("field component is $(size(f)), grid is $((nr, nz))"))
        return Matrix{Float64}(f)
    end
    dr = (r[end] - r[1]) / (nr - 1)
    over_r = (true, false, true, true, false)
    n2 = 4nr
    dr2 = r[end]^2 / (n2 - 1)
    table = Array{SVector{5,Float64},2}(undef, n2, nz)
    for k in 1:nz, i in 1:n2
        rho = sqrt(dr2 * (i - 1))
        table[i, k] = SVector(ntuple(5) do c
            f = @view components[c][:, k]
            if !over_r[c]
                _sample_radial(f, rho / dr, 1)
            elseif i == 1
                (8f[2] - f[3]) / (6dr)      # f'(0) of an odd function
            else
                _sample_radial(f, rho / dr, -1) / rho
            end
        end)
    end
    return FieldMap2D(FieldTable(table), Float64.((dr2, z[1], (z[end] - z[1]) / (nz - 1), scale, freq, phase, zedge))...)
end
function _check_uniform(v, what)
    length(v) >= 4 || throw(ArgumentError("the $what grid needs at least 4 points"))
    d = (v[end] - v[1]) / (length(v) - 1)
    d > 0 && all(i -> abs(v[i+1] - v[i] - d) <= 1e-5 * d, 1:length(v)-1) ||
        throw(ArgumentError("the $what grid must be uniform and increasing"))
end
# Four-point Lagrange interpolation, continued across the axis with `parity`.
function _sample_radial(f, s, parity)
    n = length(f)
    i = clamp(floor(Int, s), 0, n - 3)
    t = s - i
    at(j) = j < 0 ? parity * f[1-j] : f[j+1]
    return -t * (t - 1) * (t - 2) / 6 * at(i - 1) + (t + 1) * (t - 1) * (t - 2) / 2 * at(i) -
           (t + 1) * t * (t - 2) / 2 * at(i + 1) + (t + 1) * t * (t - 1) / 6 * at(i + 2)
end
@inline zrange(el::FieldMap2D) = (el.zedge + el.z0, el.zedge + el.z0 + el.dz * (size(el.table, 2) - 1))
@inline function phasor(el::FieldMap2D, t)
    iszero(el.freq) && return (cos(el.phase), 1.0)
    s, c = sincos(2pi * el.freq * t + el.phase)
    return (c, s)
end
@inline function emfield(el::FieldMap2D, x, y, z, c, s)
    n2, nz = size(el.table)
    u = (x * x + y * y) * (1.0 / el.dr2)
    w = (z - el.zedge - el.z0) * (1.0 / el.dz)
    _val(u) <= n2 - 1 || return zero(SVector(x, x, x, x, x, x))
    i = clamp(unsafe_trunc(Int, _val(u)), 0, n2 - 2)
    k = clamp(unsafe_trunc(Int, _val(w)), 0, nz - 2)
    wu = _cubic_weights(u - _index(u, i))
    wz = _cubic_weights(w - _index(w, k))
    o = zero(x)
    a1, a2, a3, a4, a5 = o, o, o, o, o
    @inbounds for kk in 1:4
        ik = clamp(k + kk - 1, 1, nz)
        for ii in 1:4
            v = el.table[clamp(i + ii - 1, 1, n2), ik]
            p = wu[ii] * wz[kk]
            a1 += p * v[1]
            a2 += p * v[2]
            a3 += p * v[3]
            a4 += p * v[4]
            a5 += p * v[5]
        end
    end
    e = el.scale * c
    b = el.scale * s
    return SVector(e * (x * a1), e * (y * a1), e * a2, b * (x * a4 - y * a3), b * (y * a4 + x * a3), b * a5)
end

"""
    FieldMap3D(x, y, z; e, b, scale=1, freq=0, phase=0, zedge=0)

Field map on a uniform Cartesian grid, interpolated with cubic convolution. `e` and
`b` are `3×nx×ny×nz` arrays (either may be omitted), with the time dependence
of [`FieldMap2D`](@ref).
"""
struct FieldMap3D{T<:Real,F<:FieldTable} <: FieldElement
    table::F
    origin::SVector{3,T}
    step::SVector{3,T}
    scale::T
    freq::T
    phase::T
    zedge::T
end
function FieldMap3D(x::AbstractVector, y::AbstractVector, z::AbstractVector; e=nothing, b=nothing,
                    scale::Real=1.0, freq::Real=0.0, phase::Real=0.0, zedge::Real=0.0)
    dims = (length(x), length(y), length(z))
    foreach(_check_uniform, (x, y, z), ("x", "y", "z"))
    for f in (e, b)
        f === nothing || size(f) == (3, dims...) ||
            throw(DimensionMismatch("field is $(size(f)), expected $((3, dims...))"))
    end
    at(f, c, I) = f === nothing ? 0.0 : Float64(f[c, I])
    table = [SVector(ntuple(c -> c <= 3 ? at(e, c, I) : at(b, c - 3, I), 6)) for I in CartesianIndices(dims)]
    step = SVector{3,Float64}(ntuple(d -> ((x, y, z)[d][end] - (x, y, z)[d][1]) / (dims[d] - 1), 3))
    return FieldMap3D(FieldTable(table), SVector{3,Float64}(x[1], y[1], z[1]), step, Float64.((scale, freq, phase, zedge))...)
end
@inline zrange(el::FieldMap3D) = (el.zedge + el.origin[3], el.zedge + el.origin[3] + el.step[3] * (size(el.table, 3) - 1))
@inline function phasor(el::FieldMap3D, t)
    iszero(el.freq) && return (cos(el.phase), 1.0)
    s, c = sincos(2pi * el.freq * t + el.phase)
    return (c, s)
end
@inline function emfield(el::FieldMap3D, x, y, z, c, s)
    nx, ny, nz = size(el.table)
    u = (x - el.origin[1]) * (1.0 / el.step[1])
    v = (y - el.origin[2]) * (1.0 / el.step[2])
    w = (z - el.zedge - el.origin[3]) * (1.0 / el.step[3])
    o = zero(x)
    (0 <= _val(u) <= nx - 1 && 0 <= _val(v) <= ny - 1) || return SVector(o, o, o, o, o, o)
    i = clamp(unsafe_trunc(Int, _val(u)), 0, nx - 2)
    j = clamp(unsafe_trunc(Int, _val(v)), 0, ny - 2)
    k = clamp(unsafe_trunc(Int, _val(w)), 0, nz - 2)
    wx = _cubic_weights(u - _index(u, i))
    wy = _cubic_weights(v - _index(v, j))
    wz = _cubic_weights(w - _index(w, k))
    a1, a2, a3, a4, a5, a6 = o, o, o, o, o, o
    @inbounds for kk in 1:4, jj in 1:4
        ik = clamp(k + kk - 1, 1, nz)
        ij = clamp(j + jj - 1, 1, ny)
        wyz = wy[jj] * wz[kk]
        for ii in 1:4
            f = el.table[clamp(i + ii - 1, 1, nx), ij, ik]
            p = wx[ii] * wyz
            a1 += p * f[1]
            a2 += p * f[2]
            a3 += p * f[3]
            a4 += p * f[4]
            a5 += p * f[5]
            a6 += p * f[6]
        end
    end
    e = el.scale * c
    b = el.scale * s
    return SVector(e * a1, e * a2, e * a3, b * a4, b * a5, b * a6)
end

"""
    Placed(element; origin=(0,0,0), pitch=0, yaw=0, roll=0, rmax=1.0)

`element` moved and rotated as a rigid body: its local frame sits at `origin` and is
rotated by `yaw` about y, then `pitch` about x, then `roll` about z (radians). Use
it for misalignments, bends and beamlines that change direction. The field is cut
off at the local radius `rmax`.
"""
struct Placed{T<:Real,E<:FieldElement} <: FieldElement
    element::E
    origin::SVector{3,T}
    pitch::T
    yaw::T
    roll::T
    rmax::T
end
Placed(el::FieldElement; origin=(0.0, 0.0, 0.0), pitch::Real=0.0, yaw::Real=0.0, roll::Real=0.0, rmax::Real=1.0) =
    Placed(el, SVector{3,Float64}(origin), Float64(pitch), Float64(yaw), Float64(roll), Float64(rmax))
@inline zrange(::Placed) = (-Inf, Inf)
@inline phasor(el::Placed, t) = phasor(el.element, t)
@inline function _placement(el::Placed)
    sp, cp = sincos(el.pitch)
    sy, cy = sincos(el.yaw)
    sr, cr = sincos(el.roll)
    ry = SMatrix{3,3}(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy)
    rx = SMatrix{3,3}(1.0, 0.0, 0.0, 0.0, cp, sp, 0.0, -sp, cp)
    rz = SMatrix{3,3}(cr, sr, 0.0, -sr, cr, 0.0, 0.0, 0.0, 1.0)
    return ry * rx * rz
end
@inline _rotate(R, a, b, c) = (R[1, 1] * a + R[1, 2] * b + R[1, 3] * c,
                               R[2, 1] * a + R[2, 2] * b + R[2, 3] * c,
                               R[3, 1] * a + R[3, 2] * b + R[3, 3] * c)
@inline function emfield(el::Placed, x, y, z, c, s)
    R = _placement(el)
    xl, yl, zl = _rotate(R', x - el.origin[1], y - el.origin[2], z - el.origin[3])
    lo, hi = zrange(el.element)
    o = zero(x)
    (lo <= _val(zl) <= hi && _val(xl)^2 + _val(yl)^2 <= el.rmax^2) || return SVector(o, o, o, o, o, o)
    f = emfield(el.element, xl, yl, zl, c, s)
    e1, e2, e3 = _rotate(R, f[1], f[2], f[3])
    b1, b2, b3 = _rotate(R, f[4], f[5], f[6])
    return SVector(e1, e2, e3, b1, b2, b3)
end

# ── beamline ─────────────────────────────────────────────────────────────────

"""
    Beamline(:name => element, …; aperture=Inf)

Named external fields in one laboratory frame. Elements may overlap and their order
does not matter. Particles beyond the radius `aperture` [m] are lost.

`line[:name]` returns an element, and [`with_knobs`](@ref) a copy with new settings.
"""
struct Beamline{G<:Tuple}
    groups::G                       # one Vector per element type, so loops are type stable
    names::Vector{Symbol}
    where_::Vector{Tuple{Int,Int}}  # (group, index) of each name
    aperture::Float64
end
function Beamline(pairs::Pair{Symbol,<:FieldElement}...; aperture::Real=Inf)
    names = Symbol[first(p) for p in pairs]
    allunique(names) || throw(ArgumentError("element names must be unique, got $names"))
    types = unique(typeof(last(p)) for p in pairs)
    groups = Tuple(T[last(p) for p in pairs if last(p) isa T] for T in types)
    count = zeros(Int, length(types))
    position = map(pairs) do p
        g = findfirst(==(typeof(last(p))), types)
        return (g, count[g] += 1)
    end
    return Beamline(groups, names, Tuple{Int,Int}[position...], Float64(aperture))
end
Beamline(pairs::AbstractVector{<:Pair}; kw...) = Beamline(pairs...; kw...)

function _locate(line::Beamline, name::Symbol)
    i = findfirst(==(name), line.names)
    i === nothing && throw(KeyError(name))
    return line.where_[i]
end
function Base.getindex(line::Beamline, name::Symbol)
    g, i = _locate(line, name)
    return line.groups[g][i]
end
Base.keys(line::Beamline) = line.names
Base.length(line::Beamline) = length(line.names)
Base.copy(line::Beamline) = Beamline(map(copy, line.groups), line.names, line.where_, line.aperture)
Base.show(io::IO, line::Beamline) = print(io, "Beamline(", join(line.names, ", "), ")")

"""
    Knob(element, field)

A scalar setting of a named element, e.g. `Knob(:gun, :phase)` or `:gun => :phase`.
"""
const Knob = Pair{Symbol,Symbol}

"Current values of `knobs` in `line`."
knob_values(line::Beamline, knobs) = Float64[getfield(line[k.first], k.second) for k in knobs]

"""
    with_knobs(line, knobs, values) -> Beamline

Copy of `line` with each `knobs[i] = :element => :field` set to `values[i]`.
Moving an `RFField` or `SolenoidField` along z is not a knob, since its window would not
follow; use [`Placed`](@ref) for that.
"""
function with_knobs(line::Beamline, knobs, values)
    length(knobs) == length(values) || throw(DimensionMismatch("$(length(knobs)) knobs, $(length(values)) values"))
    new = copy(line)
    for (knob, v) in zip(knobs, values)
        g, i = _locate(new, knob.first)
        _set_field!(new.groups[g], i, knob.second, Float64(v))
    end
    return new
end
function _set_field!(group::Vector{E}, i, field::Symbol, v) where {E}
    hasfield(E, field) && fieldtype(E, field) === Float64 ||
        throw(ArgumentError("$E has no scalar setting `$field`"))
    E <: Union{RFField,SolenoidField} && field in (:zedge, :zmin, :zmax) &&
        throw(ArgumentError("rebuild the element or wrap it in Placed to move it"))
    old = group[i]
    group[i] = E((f === field ? v : getfield(old, f) for f in fieldnames(E))...)
    return nothing
end

# Sum of all fields at one point, generic in the coordinate type.
@inline field_at(line::Beamline, x, y, z, t) = _field_groups(line.groups, x, y, z, t, SVector(ntuple(_ -> zero(x), Val(6))))
@inline _field_groups(::Tuple{}, x, y, z, t, f) = f
@inline _field_groups(g::Tuple, x, y, z, t, f) = _field_groups(Base.tail(g), x, y, z, t, _field_group(g[1], x, y, z, t, f))
function _field_group(group::Vector, x, y, z, t, f)
    for el in group
        lo, hi = zrange(el)
        lo <= _val(z) <= hi || continue
        c, s = phasor(el, t)
        f = f + emfield(el, x, y, z, c, s)
    end
    return f
end
