# Readers for the field maps of GPT (GDF) and Superfish/PARMELA (T7).

const _GDF_ID = 0x059f4c75      # the first four bytes of the file

"""
    read_gdf(path) -> Dict{String,Vector{Float64}}

All arrays of a GDF file, the binary format of GPT, by name. Single values and texts are left
out, and an array that does not hold 64-bit floating-point numbers is refused. A file that holds several arrays of one name, such as the output of a GPT run with its
groups, is refused.
"""
function read_gdf(path::AbstractString)
    data = read(path)
    bad(why) = throw(ArgumentError("$path: $why"))
    u32(p) = ltoh(only(reinterpret(UInt32, data[p+1:p+4])))
    length(data) >= 48 && u32(0) == _GDF_ID || bad("not a GDF file")
    arrays = Dict{String,Vector{Float64}}()
    p = 48
    while p < length(data)
        p + 24 <= length(data) || bad("truncated")
        name = String(first(split(String(data[p+1:p+16]), '\0')))
        type, size = u32(p + 16), Int(u32(p + 20))
        p += 24
        p + size <= length(data) || bad("truncated in `$name`")
        if type & 0x800 != 0
            type & 0xff == 0x03 && size % 8 == 0 || bad("array `$name` does not hold 64-bit numbers")
            haskey(arrays, name) && bad("holds several arrays called `$name`")
            arrays[name] = ltoh.(reinterpret(Float64, data[p+1:p+size]))
        end
        p += size
    end
    return arrays
end

"""
    read_t7(path) -> (; r, z, ez, er, bphi, freq)

Field map in the T7 format that Superfish writes for PARMELA, in SI units, as `length(r)×length(z)`
matrices. Two kinds are told apart by the header:

- electrostatic, `Er Ez` in V/cm: `freq = 0` and `bphi = nothing`;
- RF, `Ez Er |E| Hφ` in MV/m and A/m, with the frequency in MHz in the second line. `bphi`
  has the sign of [`FieldMap2D`](@ref): the field is `Ez·cos`, `bphi·sin`.

A magnetostatic file looks like an electrostatic one, and is not supported.
"""
function read_t7(path::AbstractString)
    bad(why) = throw(ArgumentError("$path: $why"))
    rows = open(path) do io
        [[something(tryparse(Float64, s), NaN) for s in split(l)] for l in eachline(io) if !isempty(strip(l))]
    end
    length(rows) > 3 && length(rows[1]) == 3 || bad("not a T7 file")
    rf = length(rows[2]) == 1
    header, columns = rf ? (3, 4) : (2, 2)
    length(rows[header]) == 3 && all(r -> length(r) == columns, @view rows[header+1:end]) || bad("not a T7 file of a known kind")
    axis(h) = range(h[1] / 100, h[2] / 100; length=Int(h[3]) + 1)
    first_, second = axis(rows[1]), axis(rows[header])      # the first runs fastest
    length(rows) - header == length(first_) * length(second) ||
        bad("$(length(rows) - header) points for a grid of $(length(first_))×$(length(second))")
    all(r -> all(isfinite, r), rows) || bad("holds something that is not a number")
    column(c) = reshape([rows[i][c] for i in header+1:length(rows)], length(first_), length(second))
    rf || return (; r=first_, z=second, ez=100 .* column(2), er=100 .* column(1), bphi=nothing, freq=0.0)
    turned(c, unit) = permutedims(unit .* column(c))
    return (; r=second, z=first_, ez=turned(1, 1e6), er=turned(2, 1e6), bphi=turned(4, -4e-7pi), freq=1e6 * rows[2][1])
end

"""
    FieldMap2D(path; scale=1, freq=nothing, phase=0, zedge=0)

Field map from a file, a GDF file of GPT or a T7 file (see [`read_t7`](@ref)). `zedge` is added
to the z of the file.

A GDF map has the columns `R`, `Z` and any of `Er`, `Ez`, `Bphi`, `Br`, `Bz` in SI units, in any
order of the points, and is static. For other names, or an RF map, whose phase convention the
file does not tell, take the arrays from [`read_gdf`](@ref). The frequency of an RF map comes
from its T7 file unless `freq` is given.
"""
function FieldMap2D(path::AbstractString; freq=nothing, kw...)
    if _is_gdf(path)
        _refuse_freq(path, freq)
        (r, z), f = _gdf_grid(path, ("r", "z"), ("er", "ez", "bphi", "br", "bz"))
        return FieldMap2D(r, z; (Symbol(k) => v for (k, v) in f)..., kw...)
    end
    m = read_t7(path)
    m.freq == 0 && _refuse_freq(path, freq)
    return FieldMap2D(m.r, m.z; m.ez, m.er, m.bphi, freq=something(freq, m.freq), kw...)
end

"""
    FieldMap3D(path; scale=1, zedge=0)

Static field map from a GDF file of GPT with the columns `X`, `Y`, `Z` and `Ex`, `Ey`, `Ez`
or `Bx`, `By`, `Bz` or all six; otherwise as [`FieldMap2D`](@ref) from a file.
"""
function FieldMap3D(path::AbstractString; freq=nothing, kw...)
    _is_gdf(path) || throw(ArgumentError("$path: not a GDF file"))
    _refuse_freq(path, freq)
    (x, y, z), f = _gdf_grid(path, ("x", "y", "z"), ("ex", "ey", "ez", "bx", "by", "bz"))
    function vector(names)
        any(n -> haskey(f, n), names) || return nothing
        all(n -> haskey(f, n), names) || throw(ArgumentError("$path: needs all of $(join(names, ", "))"))
        return [f[n][i, j, k] for n in names, i in eachindex(x), j in eachindex(y), k in eachindex(z)]
    end
    return FieldMap3D(x, y, z; e=vector(("ex", "ey", "ez")), b=vector(("bx", "by", "bz")), kw...)
end

_is_gdf(path) = open(io -> read(io, 4) == reinterpret(UInt8, [htol(_GDF_ID)]), path)
_refuse_freq(path, freq) = freq === nothing || iszero(freq) ||
    throw(ArgumentError("$path is a static map; build an RF map from its arrays"))

# The columns of a GDF map as arrays on the grid spanned by its coordinates.
function _gdf_grid(path, coordinates, components)
    bad(why) = throw(ArgumentError("$path: $why"))
    data = Dict(lowercase(k) => v for (k, v) in read_gdf(path))
    all(c -> haskey(data, c), coordinates) || bad("no columns $(join(coordinates, ", ")); it has $(join(sort!(collect(keys(data))), ", "))")
    unknown = setdiff(keys(data), coordinates, components)
    isempty(unknown) || bad("columns that would be ignored: $(join(sort!(collect(unknown)), ", "))")
    length(data) > length(coordinates) || bad("no field")
    n = length(data[coordinates[1]])
    all(v -> length(v) == n && all(isfinite, v), values(data)) || bad("columns of different length, or with NaN")
    axes_ = map(c -> _grid_axis(data[c], c, bad), coordinates)
    n == prod(length, axes_) || bad("$n points for a grid of $(join(map(length, axes_), "×"))")
    place = map(1:n) do i
        CartesianIndex(map((c, a) -> round(Int, (data[c][i] - first(a)) / step(a)) + 1, coordinates, axes_))
    end
    allunique(place) || bad("a grid point occurs twice")
    fields = Dict{String,Array{Float64,length(axes_)}}()
    for c in setdiff(keys(data), coordinates)
        a = fields[c] = zeros(map(length, axes_))
        a[place] = data[c]
    end
    return axes_, fields
end
function _grid_axis(v, name, bad)
    s = sort(v)
    nodes = [s[1]]
    for x in s      # printed coordinates of one node may differ by rounding
        x - nodes[end] > 1e-6 * (s[end] - s[1]) && push!(nodes, x)
    end
    length(nodes) >= 4 || bad("the $name grid needs at least 4 points")
    axis = range(s[1], s[end]; length=length(nodes))
    all(i -> abs(nodes[i] - axis[i]) <= 1e-2 * step(axis), eachindex(nodes)) || bad("the $name grid is not uniform")
    return axis
end
