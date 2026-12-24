# On-axis field profiles: a uniform table of f and its first four derivatives.

# The number behind a coordinate, for branches and table lookups.
@inline _val(x::Real) = x
@inline _val(x::CTPS) = cst(x)
# An index as such a number, to subtract it from a coordinate.
@inline _index(x, i::Integer) = oftype(_val(x), i)

"""
    AxisMap

An on-axis profile `f(z)` on `[z0, z1]`, tabulated with its first four
derivatives and evaluated by cubic Hermite interpolation. The off-axis expansion
of a cylindrical field needs `f` to `f'''`, so all four are interpolated from
exact nodal derivatives instead of being differenced from samples.

    AxisMap(f, z0, z1; n=2001)          # any function PolySeries can evaluate
    AxisMap(z, values; harmonics=40)    # measured or computed samples
    fourier_axis_map(coeffs, z0, z1; period, center, n)   # IMPACT-T rfdata

The sampled form fits a cosine series, i.e. it extends the data evenly about both
ends. That suits a profile that has died out at its ends and also a gun field that
starts at a conducting cathode. Check the fit with [`axis_value`](@ref).
"""
struct AxisMap{T<:Real,V<:AbstractVector}
    z0::T
    dz::T
    n::Int
    table::V
end

axis_range(m::AxisMap) = (m.z0, m.z0 + m.dz * (m.n - 1))
Base.show(io::IO, m::AxisMap) = print(io, "AxisMap(", axis_range(m), ", ", m.n, " nodes)")

function _tabulate(node, z0, z1, n)
    z1 > z0 || throw(ArgumentError("AxisMap needs z1 > z0"))
    n >= 2 || throw(ArgumentError("AxisMap needs at least 2 nodes"))
    dz = (z1 - z0) / (n - 1)
    return AxisMap(z0, dz, n, [node(z0 + dz * (i - 1)) for i in 1:n])
end

function AxisMap(f, z0::Real, z1::Real; n::Integer=2001)
    desc = PSDesc(1, 4)
    node(z) = _derivatives(f(CTPS(Float64(z), 1, desc)))
    return _tabulate(node, Float64(z0), Float64(z1), Int(n))
end
_derivatives(y::CTPS) = SVector(ntuple(k -> factorial(k - 1) * element(y, [k - 1]), 5))
_derivatives(y::Real) = SVector(Float64(y), 0.0, 0.0, 0.0, 0.0)

"""
    fourier_axis_map(coeffs, z0, z1; period=z1-z0, center=(z0+z1)/2, n=2001)

Profile `a0/2 + Σ aₖ cos(kθ) + bₖ sin(kθ)`, `θ = 2π(z-center)/period`, from
`coeffs = [a0, a1, b1, a2, b2, …]`, which is the layout of an IMPACT-T `rfdata` file.
"""
function fourier_axis_map(coeffs::AbstractVector, z0::Real, z1::Real; period::Real=z1 - z0,
                          center::Real=(z0 + z1) / 2, n::Integer=2001)
    isodd(length(coeffs)) || throw(ArgumentError("a Fourier profile needs an odd number of coefficients"))
    function node(z)
        d = SVector(coeffs[1] / 2, 0.0, 0.0, 0.0, 0.0)
        for k in 1:(length(coeffs) - 1) ÷ 2
            w = 2pi * k / period
            s, c = sincos(w * (z - center))
            a, b = coeffs[2k], coeffs[2k+1]
            even, odd = a * c + b * s, b * c - a * s
            d += SVector(even, w * odd, -w^2 * even, -w^3 * odd, w^4 * even)
        end
        return d
    end
    return _tabulate(node, Float64(z0), Float64(z1), Int(n))
end

function AxisMap(z::AbstractVector{<:Real}, values::AbstractVector{<:Real};
                 harmonics::Integer=min(40, length(z) ÷ 3), n::Integer=2001)
    length(z) == length(values) || throw(DimensionMismatch("z and values differ in length"))
    issorted(z; lt=<=) || throw(ArgumentError("z must be strictly increasing"))
    len = z[end] - z[1]
    basis = [cospi(k * (zi - z[1]) / len) for zi in z, k in 0:harmonics]
    a = basis \ collect(Float64, values)
    coeffs = zeros(2harmonics + 1)
    coeffs[1] = 2a[1]
    coeffs[2:2:end] .= @view a[2:end]
    return fourier_axis_map(coeffs, z[1], z[end]; period=2len, center=z[1], n)
end

@inline function _hermite(t, h, f0, d0, f1, d1)
    a = h * d0
    b = h * d1
    df = f1 - f0
    return f0 + t * (a + t * ((3.0 * df - 2.0 * a - b) + t * (a + b - 2.0 * df)))
end

"`(f, f', f'', f''')` at `z`, which must lie inside the map."
@inline function axis_eval(m::AxisMap, z)
    s = (z - m.z0) * (1.0 / m.dz)
    i = clamp(unsafe_trunc(Int, _val(s)), 0, m.n - 2)
    t = s - _index(s, i)
    @inbounds a = m.table[i+1]
    @inbounds b = m.table[i+2]
    h = m.dz
    return (_hermite(t, h, a[1], a[2], b[1], b[2]), _hermite(t, h, a[2], a[3], b[2], b[3]),
            _hermite(t, h, a[3], a[4], b[3], b[4]), _hermite(t, h, a[4], a[5], b[4], b[5]))
end

"Profile value at `z`, zero outside the map."
function axis_value(m::AxisMap, z::Real)
    lo, hi = axis_range(m)
    return lo <= z <= hi ? axis_eval(m, z)[1] : 0.0
end
