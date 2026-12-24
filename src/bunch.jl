# Species, macroparticle bunches and their moments.

"Speed of light [m/s]."
const C_LIGHT = 2.99792458e8
"Elementary charge [C]."
const E_CHARGE = 1.602176634e-19
"Vacuum permittivity [F/m]."
const EPS0 = 8.8541878128e-12

"""
    Species(mass, charge, anomaly)
    Species(mass, charge)

Rest-mass energy `mass` in eV, signed `charge` in units of `e`, and the `anomaly`
`G = (g - 2)/2` of the magnetic moment, which only spin tracking needs. Without it, that of
the electron or the proton is taken if mass and charge are theirs, for either sign of the
charge, and otherwise `NaN`, with which spins cannot be tracked.
[`ELECTRON`](@ref) and [`PROTON`](@ref) are predefined.
"""
struct Species
    mass::Float64
    charge::Float64
    anomaly::Float64
end
const ELECTRON = Species(0.51099895e6, -1.0, 1.15965218046e-3)
const PROTON = Species(938.27208816e6, 1.0, 1.79284734463)
function Species(mass::Real, charge::Real)
    for s in (ELECTRON, PROTON)
        abs(charge) == 1 && isapprox(mass, s.mass; rtol=1e-6) && return Species(mass, charge, s.anomaly)
    end
    return Species(mass, charge, NaN)
end

"""
    Bunch(X; charge, species=ELECTRON, t=0.0)

`N` macroparticles of equal weight, all at the *same time* `t` [s].

`X` is `N×6` with columns `(x, ux, y, uy, z, uz)`: positions in metres and
`u = γβ = p/(mc)`, dimensionless. `charge` is the total bunch charge in coulomb;
only its magnitude is used, the sign comes from `species`.

`alive[i]` turns `false` when particle `i` is lost, and its coordinates then stay
where the loss happened. With a [`Cathode`](@ref), particles at `z <= 0` have not
been emitted yet.

`spin` is `nothing`, or an `N×3` matrix with the spin vector `(sx, sy, sz)` of every particle
in its rest frame, along the axes of the laboratory. See [`polarize!`](@ref).
"""
mutable struct Bunch
    X::Matrix{Float64}
    alive::Vector{Bool}
    charge::Float64
    species::Species
    t::Float64
    spin::Union{Nothing,Matrix{Float64}}
end
Bunch(X, alive, charge, species, t) = Bunch(X, alive, charge, species, t, nothing)

function Bunch(X::AbstractMatrix; charge::Real, species::Species=ELECTRON, t::Real=0.0)
    size(X, 2) == 6 || throw(DimensionMismatch("coordinates must be N×6, got $(size(X))"))
    all(isfinite, X) || throw(ArgumentError("coordinates must be finite"))
    return Bunch(Matrix{Float64}(X), fill(true, size(X, 1)), abs(Float64(charge)), species, Float64(t))
end

_copy(::Nothing) = nothing
_copy(x) = copy(x)
Base.copy(b::Bunch) = Bunch(copy(b.X), copy(b.alive), b.charge, b.species, b.t, _copy(b.spin))
Base.length(b::Bunch) = size(b.X, 1)
Base.show(io::IO, b::Bunch) = print(io, "Bunch(", count(b.alive), "/", length(b),
    " particles, ", b.charge * 1e12, " pC, t = ", b.t, b.spin === nothing ? " s)" : " s, with spin)")

"""
    polarize!(bunch, spin) -> bunch

Track the spins of `bunch` from now on. `spin` is one vector for all particles, such as
`(0, 0, 0.9)` for a polarisation of 90% along z, or an `N×3` matrix; `nothing` ends it. A
macroparticle stands for many particles, so the length of its vector may be anything up to 1.
"""
function polarize!(b::Bunch, spin)
    s = spin isa AbstractMatrix ? Matrix{Float64}(spin) : repeat(Float64[v for v in spin]', length(b))
    size(s) == (length(b), 3) || throw(DimensionMismatch("spins must be one vector of 3 or $(length(b))×3, got $(size(s))"))
    all(r -> sum(abs2, r) <= 1 + 1e-9, eachrow(s)) || throw(ArgumentError("spins must be finite and not longer than 1"))
    b.spin = s
    return b
end
polarize!(b::Bunch, ::Nothing) = (b.spin = nothing; b)

"`γβ` of a particle of kinetic energy `ek` [eV]."
gamma_beta(ek::Real, s::Species=ELECTRON) = sqrt((ek / s.mass) * (ek / s.mass + 2))

"""
    gaussian_bunch(rng, n; charge, ek, sigma_x, sigma_y=sigma_x, sigma_z,
                   emit_x, emit_y=emit_x, sigma_ek=0, chirp=0, z=0, cutoff=4,
                   species=ELECTRON, t=0)

Gaussian bunch at a waist. `emit_*` are normalised rms emittances [m·rad],
`sigma_ek` the uncorrelated energy spread [eV] and `chirp` the correlated one
`dEk/dz` [eV/m]. Every coordinate is truncated at `cutoff` sigma.
"""
function gaussian_bunch(rng::AbstractRNG, n::Integer; charge, ek, sigma_x, sigma_y=sigma_x, sigma_z,
                        emit_x, emit_y=emit_x, sigma_ek=0.0, chirp=0.0, z=0.0, cutoff=4.0,
                        species::Species=ELECTRON, t=0.0)
    function draw()
        while true
            v = randn(rng)
            abs(v) <= cutoff && return v
        end
    end
    X = zeros(n, 6)
    for i in 1:n
        X[i, 1] = sigma_x * draw()
        X[i, 2] = emit_x / sigma_x * draw()
        X[i, 3] = sigma_y * draw()
        X[i, 4] = emit_y / sigma_y * draw()
        dz = sigma_z * draw()
        X[i, 5] = z + dz
        utot = gamma_beta(ek + chirp * dz + sigma_ek * draw(), species)
        X[i, 6] = sqrt(utot^2 - X[i, 2]^2 - X[i, 4]^2)
    end
    return Bunch(X; charge, species, t)
end

"""
    cathode_bunch(rng, n; charge, radius, duration, mte=0.1, ek=mte,
                  profile=:flattop, species=ELECTRON)

Particles waiting behind a cathode at `z = 0`, to be tracked with
`Cathode(cathode_beta(ek))`. The transverse profile is uniform inside `radius`;
the emission time profile is `:flattop` of full length `duration`, or `:gaussian`
of rms `duration` cut at ±3 rms. `mte` is the mean transverse energy [eV] and `ek`
the kinetic energy at which particles leave the surface.
"""
function cathode_bunch(rng::AbstractRNG, n::Integer; charge, radius, duration, mte=0.1, ek=mte,
                       profile::Symbol=:flattop, species::Species=ELECTRON)
    X = zeros(n, 6)
    sigma_u = sqrt(mte / species.mass)
    beta = cathode_beta(ek, species)
    uz = gamma_beta(ek, species)
    for i in 1:n
        r = radius * sqrt(rand(rng))
        s, c = sincospi(2 * rand(rng))
        X[i, 1] = r * c
        X[i, 3] = r * s
        X[i, 2] = sigma_u * clamp(randn(rng), -4, 4)
        X[i, 4] = sigma_u * clamp(randn(rng), -4, 4)
        delay = if profile === :flattop
            duration * rand(rng)
        elseif profile === :gaussian
            duration * (3 + clamp(randn(rng), -3, 3))
        else
            throw(ArgumentError("profile must be :flattop or :gaussian, got :$profile"))
        end
        X[i, 5] = -beta * C_LIGHT * delay
        X[i, 6] = uz
    end
    return Bunch(X; charge, species)
end

"`β` of a particle of kinetic energy `ek` [eV]."
function cathode_beta(ek::Real, s::Species=ELECTRON)
    u = gamma_beta(ek, s)
    return u / sqrt(1 + u^2)
end

# ── moments ──────────────────────────────────────────────────────────────────
# Plain loops: these are also differentiated by Enzyme as loss functions.

"Mean of coordinate column `j` over live particles."
function mean_coordinate(X::AbstractMatrix, alive, j::Int)
    s = 0.0
    n = 0
    @inbounds for i in axes(X, 1)
        alive[i] || continue
        s += X[i, j]
        n += 1
    end
    return s / n
end

"Central second moment of columns `j` and `k` over live particles."
function central_moment(X::AbstractMatrix, alive, j::Int, k::Int)
    mj = mean_coordinate(X, alive, j)
    mk = mean_coordinate(X, alive, k)
    s = 0.0
    n = 0
    @inbounds for i in axes(X, 1)
        alive[i] || continue
        s += (X[i, j] - mj) * (X[i, k] - mk)
        n += 1
    end
    return s / n
end

"Rms of coordinate column `j` over live particles."
rms_size(X::AbstractMatrix, alive, j::Int) = sqrt(central_moment(X, alive, j, j))
rms_size(b::Bunch, j::Int) = rms_size(b.X, b.alive, j)

"""
    rms_emittance(X, alive, plane)
    rms_emittance(bunch, plane)

Normalised rms emittance `sqrt(<q²><u²> - <q u>²)` in m·rad; `plane` is 1, 2 or 3
for x, y or z.
"""
function rms_emittance(X::AbstractMatrix, alive, plane::Int)
    j = 2plane - 1
    a = central_moment(X, alive, j, j)
    b = central_moment(X, alive, j + 1, j + 1)
    c = central_moment(X, alive, j, j + 1)
    return sqrt(max(a * b - c * c, 0.0))
end
rms_emittance(b::Bunch, plane::Int) = rms_emittance(b.X, b.alive, plane)

"Mean kinetic energy [eV] of live particles."
function mean_kinetic_energy(X::AbstractMatrix, alive, mass::Real)
    s = 0.0
    n = 0
    @inbounds for i in axes(X, 1)
        alive[i] || continue
        s += sqrt(1 + X[i, 2]^2 + X[i, 4]^2 + X[i, 6]^2) - 1
        n += 1
    end
    return mass * s / n
end
mean_kinetic_energy(b::Bunch) = mean_kinetic_energy(b.X, b.alive, b.species.mass)

"""
    polarization(bunch)
    polarization(spin, alive)

Mean spin vector of the live particles.
"""
function polarization(spin::AbstractMatrix, alive)
    x, y, z = 0.0, 0.0, 0.0
    n = 0
    @inbounds for i in axes(spin, 1)
        alive[i] || continue
        x += spin[i, 1]
        y += spin[i, 2]
        z += spin[i, 3]
        n += 1
    end
    return SVector(x / n, y / n, z / n)
end
polarization(b::Bunch) = b.spin === nothing ? throw(ArgumentError("the bunch has no spins: see polarize!")) :
                         polarization(b.spin, b.alive)

"""
    beam_stats(bunch) -> NamedTuple

`t, n, z, ek, sigma_{x,y,z}, emit_{x,y,z}, sigma_ek` of the live particles, and the
[`polarization`](@ref) `spin_{x,y,z}` of a bunch with spin.
Not-yet-emitted particles are included, as in IMPACT-T's output.
"""
function beam_stats(b::Bunch)
    X, a = b.X, b.alive
    ek = mean_kinetic_energy(b)
    s = 0.0
    n = 0
    @inbounds for i in axes(X, 1)
        a[i] || continue
        s += (b.species.mass * (sqrt(1 + X[i, 2]^2 + X[i, 4]^2 + X[i, 6]^2) - 1) - ek)^2
        n += 1
    end
    stats = (; t=b.t, n, z=mean_coordinate(X, a, 5), ek,
            sigma_x=rms_size(X, a, 1), sigma_y=rms_size(X, a, 3), sigma_z=rms_size(X, a, 5),
            emit_x=rms_emittance(X, a, 1), emit_y=rms_emittance(X, a, 2), emit_z=rms_emittance(X, a, 3),
            sigma_ek=sqrt(s / n))
    b.spin === nothing && return stats
    p = polarization(b)
    return (; stats..., spin_x=p[1], spin_y=p[2], spin_z=p[3])
end

# ── fixed-z coordinates ──────────────────────────────────────────────────────

"""
    to_plane(bunch, zplane; gamma0, tref) -> N×6 matrix

Coordinates at the plane `z = zplane` in TrackPad's canonical convention
`(x, px/P0, y, py/P0, -c(t - tref), (E - E0)/(P0 c))`, reached by a field-free
drift of every particle. Use it to hand a bunch to a code with `s` as the
independent variable, in a drift where space charge no longer matters.
[`from_plane`](@ref) is the inverse. Spins do not change in a drift: take `bunch.spin`.
"""
function to_plane(b::Bunch, zplane::Real; gamma0::Real, tref::Real)
    u0 = sqrt(gamma0^2 - 1)
    Y = similar(b.X)
    for i in axes(Y, 1)
        x, ux, y, uy, z, uz = @view b.X[i, :]
        uz > 0 || !b.alive[i] || throw(ArgumentError("particle $i moves backwards; it never reaches the plane"))
        g = sqrt(1 + ux^2 + uy^2 + uz^2)
        d = zplane - z
        Y[i, 1] = x + ux / uz * d
        Y[i, 2] = ux / u0
        Y[i, 3] = y + uy / uz * d
        Y[i, 4] = uy / u0
        Y[i, 5] = -C_LIGHT * (b.t - tref) - d * g / uz
        Y[i, 6] = (g - gamma0) / u0
        b.alive[i] || (Y[i, :] .= NaN)      # TrackPad's loss convention
    end
    return Y
end

"""
    from_plane(Y, zplane; gamma0, tref, t=tref, charge, species=ELECTRON) -> Bunch

Inverse of [`to_plane`](@ref): the bunch at the common time `t`.
"""
function from_plane(Y::AbstractMatrix, zplane::Real; gamma0::Real, tref::Real, t::Real=tref,
                    charge::Real, species::Species=ELECTRON)
    u0 = sqrt(gamma0^2 - 1)
    X = zeros(size(Y, 1), 6)
    alive = fill(true, size(Y, 1))
    for i in axes(Y, 1)
        if any(isnan, @view Y[i, :])
            alive[i] = false
            continue
        end
        g = gamma0 + u0 * Y[i, 6]
        ux, uy = u0 * Y[i, 2], u0 * Y[i, 4]
        uz = sqrt(g^2 - 1 - ux^2 - uy^2)
        d = (C_LIGHT * (t - tref) + Y[i, 5]) * uz / g
        X[i, :] .= (Y[i, 1] + ux / uz * d, ux, Y[i, 3] + uy / uz * d, uy, zplane + d, uz)
    end
    return Bunch(X, alive, abs(Float64(charge)), species, Float64(t))
end
