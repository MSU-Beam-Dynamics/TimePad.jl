# Number types for devices without Float64, i.e. Apple GPUs, and for tracking in single
# precision. The kernels and the elements are written with Float64 literals, which would turn
# plain Float32 into Float64. These types absorb them, so the same source runs on both.

"""
    Single(x)

A `Float32` that stays one when it meets a `Float64`, an integer or an irrational number:
the type of settings, fields and momenta in single-precision tracking.
"""
struct Single <: AbstractFloat
    value::Float32
    Single(x::Float32) = new(x)
end

"""
    Twofold(x)

The unevaluated sum `hi + lo` of two `Float32`, about 14 digits. Coordinates are kept in it
in single-precision tracking: a bunch of 0.1 mm at `z = 5 m` leaves only two digits of a
`Float32`, and a kick or a drift may be smaller than its rounding error in every step.
Mixed with a [`Single`](@ref) or a `Float64` it stays `Twofold`.
"""
struct Twofold <: AbstractFloat
    hi::Float32
    lo::Float32
    Twofold(hi::Float32, lo::Float32) = new(hi, lo)
end

# The number itself where one word is enough, e.g. for a distance or a momentum.
@inline _short(x::Number) = x
@inline _short(x::Twofold) = Single(x.hi)

@inline Single(x::Union{Float64,Int32,Int64,UInt32,UInt64,Bool}) = Single(Float32(x))
@inline Single(x::AbstractIrrational) = Single(Float32(x))
@inline Single(x::Twofold) = Single(x.hi)
@inline Single(x::Single) = x
@inline Twofold(x::Float32) = Twofold(x, 0.0f0)
@inline Twofold(x::Single) = Twofold(x.value, 0.0f0)
@inline Twofold(x::Twofold) = x
@inline function Twofold(x::Float64)
    hi = Float32(x)
    return Twofold(hi, isfinite(hi) ? Float32(x - Float64(hi)) : 0.0f0)
end
@inline Twofold(x::Union{Int32,Int64,Bool}) = Twofold(Float32(x), 0.0f0)     # exact up to 2^24
@inline Twofold(x::AbstractIrrational) = Twofold(Float64(x))

@inline Base.Float32(x::Single) = x.value
@inline Base.Float64(x::Single) = Float64(x.value)
@inline Base.Float32(x::Twofold) = x.hi
@inline Base.Float64(x::Twofold) = Float64(x.hi) + Float64(x.lo)

for T in (:Float32, :Float64, :Integer, :AbstractIrrational)
    @eval Base.promote_rule(::Type{Single}, ::Type{<:$T}) = Single
    @eval Base.promote_rule(::Type{Twofold}, ::Type{<:$T}) = Twofold
end
Base.promote_rule(::Type{Twofold}, ::Type{Single}) = Twofold

for T in (:Single, :Twofold)
    @eval begin
        @inline Base.zero(::Type{$T}) = $T(0.0f0)
        @inline Base.one(::Type{$T}) = $T(1.0f0)
        @inline Base.literal_pow(::typeof(^), x::$T, ::Val{2}) = x * x
        @inline Base.literal_pow(::typeof(^), x::$T, ::Val{3}) = x * x * x
        @inline Base.literal_pow(::typeof(^), x::$T, ::Val{4}) = (y = x * x; y * y)
        Base.show(io::IO, x::$T) = print(io, $T, "(", Float64(x), ")")
    end
end

# ── Single ───────────────────────────────────────────────────────────────────

for f in (:+, :-, :*, :/)
    @eval @inline Base.$f(a::Single, b::Single) = Single($f(a.value, b.value))
end
for f in (:-, :abs, :sqrt, :exp, :log, :sin, :cos, :tan, :atan, :sinh, :cosh, :tanh, :sign, :floor)
    @eval @inline Base.$f(a::Single) = Single($f(a.value))
end
for f in (:<, :<=, :(==))
    @eval @inline Base.$f(a::Single, b::Single) = $f(a.value, b.value)
end
for f in (:isfinite, :isnan, :isinf, :signbit)
    @eval @inline Base.$f(a::Single) = $f(a.value)
end
@inline Base.atan(a::Single, b::Single) = Single(atan(a.value, b.value))
@inline Base.min(a::Single, b::Single) = ifelse(b < a, b, a)
@inline Base.max(a::Single, b::Single) = ifelse(a < b, b, a)
@inline function Base.sincos(a::Single)
    s, c = sincos(a.value)
    return Single(s), Single(c)
end
@inline Base.unsafe_trunc(::Type{T}, a::Single) where {T<:Integer} = unsafe_trunc(T, a.value)

# ── Twofold ──────────────────────────────────────────────────────────────────
# Sums and products of two words with their rounding errors (Dekker, Knuth).

@inline function _two_sum(a::Float32, b::Float32)
    s = a + b
    c = s - a
    return s, (a - (s - c)) + (b - c)
end
@inline function _renormalize(a::Float32, b::Float32)
    s = a + b
    return Twofold(s, b - (s - a))
end
@inline function _two_product(a::Float32, b::Float32)
    p = a * b
    return p, fma(a, b, -p)
end

@inline Base.:-(a::Twofold) = Twofold(-a.hi, -a.lo)
@inline function Base.:+(a::Twofold, b::Twofold)
    s, e = _two_sum(a.hi, b.hi)
    t, f = _two_sum(a.lo, b.lo)
    x = _renormalize(s, e + t)
    return _renormalize(x.hi, x.lo + f)
end
@inline Base.:-(a::Twofold, b::Twofold) = a + (-b)
@inline function Base.:+(a::Twofold, b::Single)
    s, e = _two_sum(a.hi, b.value)
    return _renormalize(s, e + a.lo)
end
@inline Base.:+(a::Single, b::Twofold) = b + a
@inline function Base.:*(a::Twofold, b::Twofold)
    p, e = _two_product(a.hi, b.hi)
    return _renormalize(p, e + (a.hi * b.lo + a.lo * b.hi))
end
@inline function Base.:/(a::Twofold, b::Twofold)
    q = a.hi / b.hi
    isfinite(q) || return Twofold(q, 0.0f0)
    r = a - b * Twofold(q, 0.0f0)
    q2 = r.hi / b.hi
    r = r - b * Twofold(q2, 0.0f0)
    x = _renormalize(q, q2)
    return x + Single(r.hi / b.hi)
end
@inline function Base.sqrt(a::Twofold)
    a.hi > 0 || return Twofold(sqrt(a.hi), 0.0f0)
    y = 1.0f0 / sqrt(a.hi)
    x = a.hi * y
    p, e = _two_product(x, x)
    return _renormalize(x, (a - Twofold(p, e)).hi * (0.5f0 * y))
end
@inline Base.abs(a::Twofold) = ifelse(a.hi < 0, -a, a)
@inline Base.:<(a::Twofold, b::Twofold) = a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo)
@inline Base.:<=(a::Twofold, b::Twofold) = a.hi < b.hi || (a.hi == b.hi && a.lo <= b.lo)
@inline Base.:(==)(a::Twofold, b::Twofold) = a.hi == b.hi && a.lo == b.lo
@inline Base.min(a::Twofold, b::Twofold) = ifelse(b < a, b, a)
@inline Base.max(a::Twofold, b::Twofold) = ifelse(a < b, b, a)
@inline Base.isfinite(a::Twofold) = isfinite(a.hi)
@inline Base.isnan(a::Twofold) = isnan(a.hi)

# x·(c1 + x²·(c2 + x²·(…))). Only the leading coefficients need the second word.
@inline function _odd_series(x::Twofold, coefficients::Tuple)
    x2 = x * x
    s = coefficients[end]
    for k in length(coefficients)-1:-1:1
        s = s * x2 + coefficients[k]
    end
    return x * s
end
const _LOG_SERIES = ntuple(k -> Twofold(2 / (2k - 1)), 10)
const _ATAN_SERIES = ntuple(k -> Twofold((-1)^(k + 1) / (2k - 1)), 7)
const _ATAN_NODES = ntuple(k -> Twofold(atan((k - 1) / 8)), 9)
const _LOG2 = Twofold(log(2.0))
const _HALF_PI = Twofold(pi / 2)

# log(2^e·m) = e·log 2 + 2·artanh((m - 1)/(m + 1)) with m between 1/√2 and √2; normal numbers only.
@inline function Base.log(a::Twofold)
    a.hi > 0 && isfinite(a.hi) || return Twofold(log(a.hi), 0.0f0)
    e = ((reinterpret(UInt32, a.hi) + 0x004afb0d) >> 23) % Int32 - Int32(127)
    scale = reinterpret(Float32, ((Int32(127) - e) % UInt32) << 23)      # 2^-e
    m = Twofold(a.hi * scale, a.lo * scale)
    return _LOG2 * Twofold(Float32(e), 0.0f0) + _odd_series((m - one(m)) / (m + one(m)), _LOG_SERIES)
end

# atan(x) = atan(c) + atan((x - c)/(1 + x·c)) with c the nearest multiple of 1/8.
@inline function Base.atan(a::Twofold)
    x = abs(a)
    inverted = x.hi > 1
    inverted && (x = one(x) / x)
    k = unsafe_trunc(Int32, 8.0f0 * x.hi + 0.5f0)
    c = Twofold(0.125f0 * Float32(k), 0.0f0)
    y = _node(_ATAN_NODES, k + Int32(1)) + _odd_series((x - c) / (one(x) + x * c), _ATAN_SERIES)
    inverted && (y = _HALF_PI - y)
    return ifelse(a.hi < 0, -y, y)
end
@inline _node(t::NTuple{9,Twofold}, k) = @inbounds t[k]
