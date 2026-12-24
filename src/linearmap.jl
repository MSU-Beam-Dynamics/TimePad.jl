# Linear map of a section for a given bunch, self-field included.

# Carlson's integral R_D(x, y, z) by duplication. A fixed number of steps keeps it
# differentiable; 9 give full precision for the aspect ratios of any real bunch.
@inline function _carlson_rd(x, y, z)
    s = 0.0
    f = 1.0
    for _ in 1:9
        rx, ry, rz = sqrt(x), sqrt(y), sqrt(z)
        l = rx * ry + rx * rz + ry * rz
        s += f / (rz * (z + l))
        f *= 0.25
        x, y, z = 0.25 * (x + l), 0.25 * (y + l), 0.25 * (z + l)
    end
    a = (x + y + 3 * z) / 5
    dx, dy = (a - x) / a, (a - y) / a
    dz = -(dx + dy) / 3
    e2 = dx * dy - 6 * dz * dz
    e3 = (3 * dx * dy - 8 * dz * dz) * dz
    e4 = 3 * (dx * dy - dz * dz) * dz * dz
    e5 = dx * dy * dz^3
    return 3 * s + f * (1 - 3 * e2 / 14 + e3 / 6 + 9 * e2 * e2 / 88 - 3 * e4 / 22 - 9 * e2 * e3 / 52 + 3 * e5 / 26) / (a * sqrt(a))
end

const PROBES = 13       # the reference particle and a pair displaced along each coordinate
const PROBE_STEP = 1e-3 # displacement in units of the rms size …
const PROBE_FLOOR = 1e-7 # … but at least this much, in m or γβ, for beams without spread

# Second moment <q²> of coordinate j now, from the initial covariance and the probes.
@inline function _probe_moment(P, j, sigma, delta)
    s = 0.0
    @inbounds for a in 1:6, b in 1:6
        s += (P[j, 2a] - P[j, 2a+1]) * sigma[a, b] * (P[j, 2b] - P[j, 2b+1]) / (4 * delta[a] * delta[b])
    end
    return s
end

# Track the probes `P` (6×13) through all steps. `q4pe` is the signed bunch charge / 4πε0
# and `kappa` is q/mc. The self-field is that of the uniform ellipsoid with the rms sizes of
# the bunch: linear inside, and a good approximation to the linear part of any bunch's field.
function track_probes!(P, sigma, delta, groups, dts, t, kappa, q4pe)
    @inbounds for dt in dts
        half = C_LIGHT * dt / 2
        for p in 1:PROBES
            _drift_probe!(P, p, half)
        end
        kx, ky, kz = 0.0, 0.0, 0.0
        gamma = sqrt(1 + P[2, 1]^2 + P[4, 1]^2 + P[6, 1]^2)
        bx, by, bz = P[2, 1] / gamma, P[4, 1] / gamma, P[6, 1] / gamma
        stretch = gamma^2 / (gamma + 1)     # (γ - 1) / β²
        if q4pe != 0
            a2 = 5 * _probe_moment(P, 1, sigma, delta)
            b2 = 5 * _probe_moment(P, 3, sigma, delta)
            c2 = 5 * gamma^2 * _probe_moment(P, 5, sigma, delta)
            kx = q4pe * _carlson_rd(b2, c2, a2)
            ky = q4pe * _carlson_rd(c2, a2, b2)
            kz = q4pe * _carlson_rd(a2, b2, c2)
        end
        x0, y0, z0 = P[1, 1], P[3, 1], P[5, 1]
        for p in 1:PROBES
            x, y, z = P[1, p], P[3, p], P[5, p]
            f = _field_groups(groups, x, y, z, t + dt / 2, zero(SVector{6,Float64}))
            # Offset boosted to the rest frame of the bunch, field there, and boosted back.
            # The full velocity of the centroid is needed to keep the force matrix symmetric.
            dx, dy, dz = x - x0, y - y0, z - z0
            along = stretch * (bx * dx + by * dy + bz * dz)
            ex, ey, ez = kx * (dx + along * bx), ky * (dy + along * by), kz * (dz + along * bz)
            along = stretch * (bx * ex + by * ey + bz * ez)
            ex, ey, ez = gamma * ex - along * bx, gamma * ey - along * by, gamma * ez - along * bz
            ux, uy, uz = boris(P[2, p], P[4, p], P[6, p], f[1] + ex, f[2] + ey, f[3] + ez,
                               f[4] + (by * ez - bz * ey) / C_LIGHT, f[5] + (bz * ex - bx * ez) / C_LIGHT,
                               f[6] + (bx * ey - by * ex) / C_LIGHT, kappa * dt / 2)
            P[2, p] = ux
            P[4, p] = uy
            P[6, p] = uz
            _drift_probe!(P, p, half)
        end
        t += dt
    end
    return nothing
end
@inline function _drift_probe!(P, p, half)
    @inbounds begin
        ux, uy, uz = P[2, p], P[4, p], P[6, p]
        d = half / sqrt(1 + ux * ux + uy * uy + uz * uz)
        P[1, p] += ux * d
        P[3, p] += uy * d
        P[5, p] += uz * d
    end
    return nothing
end

function start_probes!(P, center, sigma, delta)
    @inbounds for j in 1:6
        delta[j] = max(PROBE_STEP * sqrt(sigma[j, j] + 1e-30), PROBE_FLOOR)
        for p in 1:PROBES
            P[j, p] = center[j]
        end
    end
    @inbounds for j in 1:6
        P[j, 2j] += delta[j]
        P[j, 2j+1] -= delta[j]
    end
    return nothing
end
function finish_probes!(center, M, P, delta)
    @inbounds for j in 1:6
        center[j] = P[j, 1]
        for k in 1:6
            M[j, k] = (P[j, 2k] - P[j, 2k+1]) / (2 * delta[k])
        end
    end
    return nothing
end

function bunch_moments!(center, sigma, X, alive)
    @inbounds for j in 1:6
        center[j] = mean_coordinate(X, alive, j)
        for k in 1:j
            sigma[j, k] = central_moment(X, alive, j, k)
            sigma[k, j] = sigma[j, k]
        end
    end
    return nothing
end

"""
    linear_map(sim, bunch) -> (; center, matrix)

Centroid of `bunch` after `sim` and the 6×6 matrix that maps deviations from the centroid,
including the linear self-field of the uniform ellipsoid with the same rms sizes. This is
an rms-envelope model of the section: `matrix * Σ * matrix'` is the final covariance matrix. It
takes a small fraction of a second and has no emittance growth. Wakefields and CSR are left out.

The bunch must have left the cathode, whose image charge is not included, and travel along z.
"""
function linear_map(sim::Simulation, b::Bunch)
    center, sigma, delta, P, M = zeros(6), zeros(6, 6), zeros(6), zeros(6, PROBES), zeros(6, 6)
    bunch_moments!(center, sigma, b.X, b.alive)
    sim.cathode === nothing || all(i -> !b.alive[i] || b.X[i, 5] > 0, 1:length(b)) ||
        throw(ArgumentError("some particles are still behind the cathode"))
    start_probes!(P, center, sigma, delta)
    track_probes!(P, sigma, delta, sim.line.groups, sim.plan.dts, sim.plan.t0, _kappa(b.species), _q4pe(sim, b))
    finish_probes!(center, M, P, delta)
    return (; center=SVector{6}(center), matrix=SMatrix{6,6}(M))
end
_kappa(s::Species) = s.charge * C_LIGHT / s.mass
_q4pe(sim::Simulation, b::Bunch) = sim.spacecharge === nothing ? 0.0 : sign(b.species.charge) * b.charge / (4pi * EPS0)
