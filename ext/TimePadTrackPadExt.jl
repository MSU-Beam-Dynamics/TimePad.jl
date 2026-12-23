# TrackPad lattices as TimePad beamlines.
module TimePadTrackPadExt

using TimePad
using TimePad: C_LIGHT, _tanh
import TrackPad

TimePad.Species(beam::TrackPad.Beam) = Species(beam.mass, beam.charge)

"""
    Beamline(lattice::TrackPad.Lattice, beam::TrackPad.Beam; fringe, fields=Dict(), zstart=0, aperture=Inf)

The magnets of a TrackPad `lattice` as fields along z, with its entrance at `z = zstart`.
Strengths are converted with the momentum and the charge of `beam`, the *reference* particle
of the lattice.

TrackPad's elements are hard-edged, fields in space are not: `fringe` [m] is the length of
the tanh edge given to quadrupoles, solenoids and correctors. It should be short compared
with the magnets and is best several time steps long.

`fields[name]` replaces the element `name`: a function that takes the position of the
entrance and returns a [`FieldElement`](@ref), e.g.
`Dict(:BUNCHER => z -> RFField(map; scale, freq, phase, zedge=z + 0.1))`. Every RF cavity
needs one, since a voltage does not say what the field looks like. Elements without a
counterpart, and errors, apertures or multipoles set on an element, throw.

Elements that share a name become `name`, `name_2`, `name_3`, …
"""
function TimePad.Beamline(lattice::TrackPad.Lattice, beam::TrackPad.Beam; fringe::Real, fields=Dict{Symbol,Any}(),
                          zstart::Real=0.0, aperture::Real=Inf)
    fringe > 0 || throw(ArgumentError("fringe must be positive"))
    brho = TrackPad.p0c(beam) / (C_LIGHT * beam.charge)     # signed [T m]
    pairs = Pair{Symbol,FieldElement}[]
    count = Dict{Symbol,Int}()
    unused = Set(Symbol.(keys(fields)))
    z = Float64(zstart)
    for el in lattice.elements
        L = hasproperty(el, :L) ? Float64(el.L) : 0.0
        name = Symbol(el.name)
        field = if haskey(fields, name)
            delete!(unused, name)
            fields[name](z)
        else
            convert_element(el, z, brho, Float64(fringe))
        end
        if field !== nothing
            k = count[name] = get(count, name, 0) + 1
            push!(pairs, (k == 1 ? name : Symbol(name, :_, k)) => field)
        end
        z += L
    end
    isempty(unused) || throw(ArgumentError("`fields` names elements that are not in the lattice: $(join(unused, ", "))"))
    return Beamline(pairs; aperture)
end

# Anything set on `el` beyond the strengths in `plain` would be lost without notice.
function check_plain(el, plain)
    for f in fieldnames(typeof(el))
        f in (:max_order, :num_int_steps) && continue
        isequal(getfield(el, f), getfield(plain, f)) ||
            throw(ArgumentError("$(nameof(typeof(el))) $(el.name): `$f` has no counterpart in TimePad; pass a field for it in `fields`"))
    end
end

convert_element(el, z, brho, fringe) = throw(ArgumentError(
    "$(nameof(typeof(el))) $(el.name) cannot be converted; pass a field for it in `fields`"))
convert_element(::TrackPad.Marker, z, brho, fringe) = nothing
function convert_element(el::TrackPad.Drift, z, brho, fringe)
    check_plain(el, TrackPad.Drift(el.L; name=el.name))
    return nothing
end
function convert_element(el::TrackPad.Quadrupole, z, brho, fringe)
    check_plain(el, TrackPad.Quadrupole(el.L, el.k1; name=el.name))
    return QuadrupoleField(; gradient=el.k1 * brho, zedge=z, length=el.L, fringe)
end
function convert_element(el::TrackPad.Corrector, z, brho, fringe)
    check_plain(el, TrackPad.Corrector(el.L, el.xkick, el.ykick; name=el.name))
    el.L > 0 || throw(ArgumentError("Corrector $(el.name) has no length, so its field would be infinite"))
    return DipoleField(; bx=el.ykick * brho / el.L, by=-el.xkick * brho / el.L, zedge=z, length=el.L, fringe)
end
function convert_element(el::TrackPad.Solenoid, z, brho, fringe)
    check_plain(el, TrackPad.Solenoid(el.L, el.ks; name=el.name))
    L, reach = Float64(el.L), 12fringe
    profile(u) = 0.5 * (_tanh(u * (1 / fringe)) - _tanh((u - L) * (1 / fringe)))
    map = AxisMap(profile, -reach, L + reach; n=ceil(Int, (L + 2reach) / (fringe / 10)))
    return SolenoidField(map; scale=el.ks * brho, zedge=z)
end

end # module TimePadTrackPadExt
