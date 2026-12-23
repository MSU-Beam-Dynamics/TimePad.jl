# Reader for IMPACT-T input decks.

"""
    read_impactt(path) -> NamedTuple

Read an `ImpactT.in` deck and the `rfdataN` files next to it. Returns
`(; line, dt, nsteps, grid, charge, ek, species, cathode, emission_time,
emission_steps, zimage, distribution)`.

Supported elements: drift (0), hard-edge quadrupole (1), `DTL`/`CCDTL`/`CCL`/`SC`
(101–104) and `SolRF` (105), without alignment errors. A drift's radius becomes the
beamline aperture. Anything else, including the negative control types, raises an
error: a deck is never translated partially. The particle distribution is not generated
either; use [`read_impactt_particles`](@ref) for a `partcl.data` or `fort.40` file.
"""
function read_impactt(path::AbstractString)
    rows = String[]
    for l in eachline(path)
        s = strip(l)
        isempty(s) || startswith(s, "!") || push!(rows, s)
    end
    length(rows) >= 9 || throw(ArgumentError("$path is not an IMPACT-T deck"))
    nums(s) = [_fortran_number(x) for x in split(strip(first(split(s, '/'))))]
    time, flags, mesh, dist, beam = nums(rows[2]), nums(rows[3]), nums(rows[4]), nums(rows[5]), nums(rows[9])
    current, ek, mass, q, freq = beam[1:5]
    pairs = Pair{Symbol,FieldElement}[]
    radii = Float64[]
    for (n, row) in enumerate(rows[10:end])
        v = nums(row)
        len, type, p = v[1], Int(v[4]), v[5:end]
        get_(i) = i <= length(p) ? p[i] : 0.0
        name(kind) = Symbol(kind, n)
        fail(why) = throw(ArgumentError("element $n (type $type) of $path: $why"))
        if type == 0
            push!(radii, get_(2))
        elseif type == 1
            get_(3) == 0 || fail("only hard-edge quadrupoles are supported")
            any(!iszero, p[5:min(end, 9)]) && fail("alignment errors are not supported")
            push!(pairs, name(:quad) => QuadrupoleField(; gradient=get_(2), zedge=get_(1), length=len))
        elseif 101 <= type <= 104
            type == 104 && any(!iszero, p[7:min(end, 11)]) && fail("alignment errors are not supported")
            type == 101 && any(!iszero, p[7:min(end, 25)]) && fail("DTL quadrupoles and errors are not supported")
            map_ = fourier_axis_map(_read_column(_rfdata(path, get_(5))), 0.0, len)
            push!(pairs, name(:cavity) => RFField(map_; scale=get_(2), freq=get_(3), phase=deg2rad(get_(4)), zedge=get_(1)))
        elseif type == 105
            any(!iszero, p[7:min(end, 11)]) && fail("alignment errors are not supported")
            get_(5) > 0 || fail("tabulated field data (negative file number) are not supported")
            emap, bmap = _read_solrf(_rfdata(path, get_(5)))
            zedge = get_(1)
            emap === nothing || push!(pairs, name(:rf) => RFField(emap; scale=get_(2), freq=get_(3),
                                                                  phase=deg2rad(get_(4)), zedge, length=len))
            bmap === nothing || iszero(get_(12)) ||
                push!(pairs, name(:solenoid) => SolenoidField(bmap; scale=get_(12), zedge, length=len))
        else
            fail("not supported")
        end
    end
    species = Species(mass, q)
    nemit = Int(dist[4])
    cathode = nemit > 0 ? Cathode(cathode_beta(ek, species); image=flags[6] == 1, zimage=flags[7]) : nothing
    return (; line=Beamline(pairs; aperture=isempty(radii) ? Inf : maximum(radii)), dt=time[1], nsteps=Int(time[2]),
            grid=Tuple(Int.(mesh[1:3])), charge=current / freq, ek, species, cathode,
            emission_time=dist[5], emission_steps=max(nemit, 0), zimage=flags[7], distribution=Int(dist[1]))
end

_fortran_number(s) = parse(Float64, replace(lowercase(s), 'd' => 'e'))
_rfdata(path, id) = joinpath(dirname(abspath(path)), "rfdata$(Int(id))")
function _read_column(file)
    isfile(file) || throw(ArgumentError("missing field data file $file"))
    return [_fortran_number(first(split(l, r"[\s/]+"; keepempty=false))) for l in eachline(file) if !isempty(strip(l))]
end

# rfdata for SolRF: count, zstart, zend, period, coefficients; first E, then B.
function _read_solrf(file)
    v = _read_column(file)
    position = 1
    maps = map(1:2) do _
        position > length(v) && return nothing
        n = Int(v[position])
        z0, z1, period = v[position+1:position+3]
        coeffs = v[position+4:position+3+n]
        position += 4 + n
        return z1 > z0 && any(!iszero, coeffs) ? fourier_axis_map(coeffs, z0, z1; period, center=z0 + period / 2) : nothing
    end
    return maps[1], maps[2]
end

"""
    read_impactt_particles(path; charge, species=ELECTRON, t=0) -> Bunch

Read a particle file in the layout `x ux y uy z uz …` in metres and `γβ`. A leading line
with only the particle count, as in `partcl.data`, is skipped.
"""
function read_impactt_particles(path::AbstractString; charge::Real, species::Species=ELECTRON, t::Real=0.0)
    rows = [split(l) for l in eachline(path) if !isempty(strip(l))]
    length(rows[1]) == 1 && popfirst!(rows)
    X = [_fortran_number(row[j]) for row in rows, j in 1:6]
    return Bunch(X; charge, species, t)
end
