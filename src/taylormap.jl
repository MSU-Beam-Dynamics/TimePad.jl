# Taylor maps of the external fields, by pushing PolySeries polynomials.

"""
    TaylorMap

Truncated Taylor map of one particle's six coordinates about a reference orbit. Call it
with a deviation from `ref_in` to get the deviation from `ref_out`. Coefficient
`coef[j, k]` belongs to output `j` and the monomial with exponents `exponents[:, k]`.
"""
struct TaylorMap
    order::Int
    ref_in::SVector{6,Float64}
    ref_out::SVector{6,Float64}
    exponents::Matrix{Int}
    coef::Matrix{Float64}
    parent::Vector{Tuple{Int,Int}}      # monomial k = monomial p × variable v
end

"""
    taylor_map(sim, reference; order=1, species=ELECTRON) -> TaylorMap

Map of `sim`'s external fields about the particle that starts at `reference =
(x, ux, y, uy, z, uz)`, to the given `order`. **Self-fields are not included**; this is
the single-particle optics of the section. The reference must already have left the
cathode.
"""
function taylor_map(sim::Simulation, reference; order::Integer=1, species::Species=ELECTRON)
    r0 = SVector{6,Float64}(reference)
    order >= 1 || throw(ArgumentError("order must be at least 1"))
    sim.cathode === nothing || r0[5] > 0 || throw(ArgumentError("the reference is still behind the cathode"))
    desc = PSDesc(6, order)
    x, ux, y, uy, z, uz = ntuple(j -> CTPS(r0[j], j, desc), 6)
    kappa = species.charge * C_LIGHT / species.mass
    t = sim.plan.t0
    for dt in sim.plan.dts
        half = C_LIGHT * dt / 2
        d = half / sqrt(1.0 + ux * ux + uy * uy + uz * uz)
        x, y, z = x + ux * d, y + uy * d, z + uz * d
        f = field_at(sim.line, x, y, z, t + dt / 2)
        ux, uy, uz = boris(ux, uy, uz, f[1], f[2], f[3], f[4], f[5], f[6], kappa * dt / 2)
        d = half / sqrt(1.0 + ux * ux + uy * uy + uz * uz)
        x, y, z = x + ux * d, y + uy * d, z + uz * d
        t += dt
    end
    return TaylorMap(Int(order), r0, (x, ux, y, uy, z, uz))
end

function TaylorMap(order::Int, r0, out::NTuple{6,CTPS{Float64}})
    n = binomial(6 + order, 6)
    exponents = zeros(Int, 6, n)
    coef = zeros(6, n)
    index = Dict{Vector{Int},Int}()
    parent = fill((0, 0), n)
    for k in 1:n
        e = PolySeries.decomposite(k - 1, 6)[2:end]
        exponents[:, k] .= e
        index[e] = k
        for j in 1:6
            coef[j, k] = element(out[j], e)
        end
        if k > 1
            v = findfirst(>(0), e)
            p = copy(e)
            p[v] -= 1
            parent[k] = (index[p], v)
        end
    end
    ref_out = SVector{6}(coef[:, 1])
    coef[:, 1] .= 0.0
    return TaylorMap(order, r0, ref_out, exponents, coef, parent)
end

function (m::TaylorMap)(v::SVector{6,T}) where {T}
    mono = Vector{T}(undef, length(m.parent))
    return _evaluate!(mono, m, v)
end
function _evaluate!(mono, m::TaylorMap, v::SVector{6,T}) where {T}
    mono[1] = one(T)
    out = zero(SVector{6,T})
    @inbounds for k in 2:length(m.parent)
        p, i = m.parent[k]
        mono[k] = mono[p] * v[i]
        out += SVector(ntuple(j -> m.coef[j, k], Val(6))) * mono[k]
    end
    return out
end

"Linear part of the map as a 6×6 matrix."
function linear_part(m::TaylorMap)
    M = zeros(6, 6)
    for k in axes(m.exponents, 2)
        sum(@view m.exponents[:, k]) == 1 && (M[:, findfirst(==(1), @view m.exponents[:, k])] .= @view m.coef[:, k])
    end
    return SMatrix{6,6}(M)
end

const SYMPLECTIC_FORM = let J = zeros(6, 6)
    for p in 1:3
        J[2p-1, 2p] = 1
        J[2p, 2p-1] = -1
    end
    SMatrix{6,6}(J)
end

"""
    symplectic_defect(M, sizes)

Largest element of `MᵀJM - J` with every coordinate measured in units of `sizes` (six
numbers, e.g. the rms sizes of the bunch), relative to the phase-space areas
`sizes[q] * sizes[u]` of the two planes involved. It is zero for a symplectic matrix.

`(x, ux)`, … are canonical pairs only where the vector potential vanishes: a section that
starts or ends inside a solenoid's fringe has a finite defect for that reason alone.
"""
function symplectic_defect(M, sizes)
    D = M' * SYMPLECTIC_FORM * M - SYMPLECTIC_FORM
    area(j) = sizes[j] * sizes[isodd(j) ? j + 1 : j - 1]
    return maximum(abs(D[a, b]) * sizes[a] * sizes[b] / sqrt(area(a) * area(b)) for a in 1:6, b in 1:6)
end
