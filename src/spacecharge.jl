# Three-dimensional quasi-static space charge.
#
# The bunch (or each energy bin) is taken to its mean rest frame, where Poisson's
# equation is solved with open boundaries by convolving the charge with the
# integrated Green function on a doubled grid. The method, including the shifted
# Green function for the cathode image, is that of IMPACT-T:
#   J. Qiang, S. Lidia, R. D. Ryne, C. Limborg-Deprey, PRST-AB 9, 044204 (2006).
#
# Everything is split into small functions over plain arrays, because each of them
# is differentiated separately by TimePadEnzymeExt. TimePadGPUExt runs the same functions on
# a device, one particle or node at a time and with the number types of numbers.jl.

"""
    SpaceCharge(; grid=(32,32,32), shape=:tsc, bins=1, align=false)

- `grid`: cells of the box that follows the bunch.
- `shape`: `:cic` (linear, as IMPACT-T) or `:tsc` (quadratic). Self-fields are
  smoother with `:tsc`, and so are gradients.
- `bins`: energy bins, each solved in its own rest frame. Needed while the energy
  spread is comparable to the energy, i.e. close to a cathode.
- `align`: solve in axes that follow the mean momentum. Needed when the beam does
  not travel along z; not available together with a cathode image.
"""
struct SpaceCharge
    grid::NTuple{3,Int}
    shape::Int
    bins::Int
    align::Bool
end
function SpaceCharge(; grid=(32, 32, 32), shape::Symbol=:tsc, bins::Integer=1, align::Bool=false)
    order = shape === :cic ? 1 : shape === :tsc ? 2 : throw(ArgumentError("shape must be :cic or :tsc, got :$shape"))
    all(>=(8), grid) || throw(ArgumentError("the space-charge grid needs at least 8 points per side"))
    bins >= 1 || throw(ArgumentError("bins must be positive"))
    return SpaceCharge(NTuple{3,Int}(grid), order, bins, align)
end

const PAD = 1.0             # empty cells kept around the bunch on every side
const DEPOSIT_BLOCKS = 8    # fixed, so results do not depend on the thread count

# Layout of the geometry vector g: box corner (1:3), cell size (4:6), direction of
# the mean momentum (7:9), then the mean γβ of each bin, NaN if it is empty.
const NGEOM = 9

# Real transforms of three dimensions. FFTW transforms the first two; the last one goes through
# buffers, because its stride is a multiple of a power of two, which makes the lines evict each
# other from the cache. The plans are estimated: a measured plan depends on the timing and on the
# number of threads, and with it the last bits of the field.
struct ConvolutionPlan{F,B,L,M}
    forward::F
    backward::B
    last_forward::L
    last_backward::M
    buffers::Vector{Matrix{ComplexF64}}     # one for each thread
    ahat::Array{ComplexF64,3}
    bhat::Array{ComplexF64,3}
end
function ConvolutionPlan(n::NTuple{3,Int}, threads::Int)
    a = zeros(n)
    ahat = zeros(ComplexF64, n[1] ÷ 2 + 1, n[2], n[3])
    buffers = [zeros(ComplexF64, n[3], size(ahat, 1)) for _ in 1:threads]
    flags = FFTW.ESTIMATE
    return ConvolutionPlan(plan_rfft(a, (1, 2); flags, num_threads=threads), plan_brfft(ahat, n[1], (1, 2); flags, num_threads=threads),
        plan_fft!(buffers[1], 1; flags, num_threads=1), plan_bfft!(buffers[1], 1; flags, num_threads=1), buffers, ahat, similar(ahat))
end

function _transform!(out::Array{ComplexF64,3}, a::Array{Float64,3}, p::ConvolutionPlan)
    mul!(out, p.forward, a)
    _transform_last!(out, p.last_forward, p.buffers)
    return out
end
# Not normalised. `a` is overwritten.
function _inverse!(out::Array{Float64,3}, a::Array{ComplexF64,3}, p::ConvolutionPlan)
    _transform_last!(a, p.last_backward, p.buffers)
    mul!(out, p.backward, a)
    return out
end
function _transform_last!(a, plan, buffers)
    nx, ny, nz = size(a)
    _pfor(length(buffers), length(buffers) > 1) do t
        w = buffers[t]
        @inbounds for j in _block(ny, length(buffers), t)
            for first in 1:8:nz, i in 1:nx, k in first:min(first + 7, nz)
                w[k, i] = a[i, j, k]
            end
            plan * w
            for first in 1:8:nx, k in 1:nz, i in first:min(first + 7, nx)
                a[i, j, k] = w[k, i]
            end
        end
    end
    return nothing
end

"""
    convolve!(out, a, b, plan)

Circular convolution of two real arrays. TimePadEnzymeExt has a hand-written adjoint
for this one operation; everything around it is plain Julia.
"""
function convolve!(out::Array{Float64,3}, a::Array{Float64,3}, b::Array{Float64,3}, p::ConvolutionPlan)
    _transform!(p.ahat, a, p)
    _transform!(p.bhat, b, p)
    p.ahat .*= p.bhat .* (1 / length(out))
    _inverse!(out, p.ahat, p)
    return nothing
end

struct SpaceChargeWork{P}
    sc::SpaceCharge
    g::Vector{Float64}
    blocks::Vector{Array{Float64,3}}
    rho::Array{Float64,3}
    corner::Array{Float64,3}        # antiderivative of 1/r at cell corners
    corner_image::Array{Float64,3}
    padded::Array{Float64,3}
    green::Array{Float64,3}
    phi::Array{Float64,3}
    eb::Array{Float64,4}            # (Ex, Ey, Ez, cBx, cBy) on the nodes
    plan::P
end
function SpaceChargeWork(sc::SpaceCharge; threads::Int=1)
    nx, ny, nz = sc.grid
    double = (2nx, 2ny, 2nz)
    return SpaceChargeWork(sc, zeros(NGEOM + sc.bins),
        [zeros(nx, ny, nz) for _ in 1:DEPOSIT_BLOCKS], zeros(nx, ny, nz),
        zeros(nx + 1, ny + 1, nz + 1), zeros(nx + 1, ny + 1, 2nz),
        zeros(double), zeros(double), zeros(double), zeros(5, nx, ny, nz), ConvolutionPlan(double, threads))
end

# ── geometry ─────────────────────────────────────────────────────────────────

const LOST = Int32(0)
const WAITING = Int32(-1)       # still behind the cathode

# Sort particles into LOST, WAITING or an energy bin >= 1 (equal widths in uz). Those
# beyond `reach` <= 0 are in flight or will leave the cathode in this step.
# Returns the number of these particles and their mean z.
function assign_bins!(bin, X, alive, reach, nbins)
    lo, hi = Inf, -Inf
    flying = 0
    zsum = 0.0
    @inbounds for i in eachindex(bin)
        if !alive[i]
            bin[i] = LOST
        elseif X[i, 5] <= reach
            bin[i] = WAITING
        else
            bin[i] = Int32(1)
            flying += 1
            zsum += reach == -Inf ? X[i, 5] : max(X[i, 5], 0.0)
            lo = min(lo, X[i, 6])
            hi = max(hi, X[i, 6])
        end
    end
    if nbins > 1 && hi > lo
        w = nbins / (hi - lo)
        @inbounds for i in eachindex(bin)
            bin[i] > 0 || continue
            bin[i] = clamp(unsafe_trunc(Int32, (X[i, 6] - lo) * w) + Int32(1), Int32(1), Int32(nbins))
        end
    end
    return flying, zsum / max(flying, 1)
end

# Rotation taking the unit vector n to z, applied to (a, b, c).
@inline function _to_axis(n1, n2, n3, a, b, c)
    k = (n1 * a + n2 * b) / (1 + n3)
    return (a - n1 * (k + c), b - n2 * (k + c), n1 * a + n2 * b + n3 * c)
end
@inline function _from_axis(n1, n2, n3, a, b, c)
    k = (n1 * a + n2 * b) / (1 + n3)
    return (a - n1 * (k - c), b - n2 * (k - c), n3 * c - n1 * a - n2 * b)
end

# The box around particles between x0 and x1, y0 and y1, z0 and z1.
@inline function _set_box!(g, sc::SpaceCharge, x0, x1, y0, y1, z0, z1, n1, n2, n3)
    # A bunch that is flat in one direction still needs cells of finite size.
    floor_ = 1e-5 * max(x1 - x0, y1 - y0, z1 - z0) + 1e-12
    hx = max(x1 - x0, floor_) / (sc.grid[1] - 1 - 2PAD)
    hy = max(y1 - y0, floor_) / (sc.grid[2] - 1 - 2PAD)
    hz = max(z1 - z0, floor_) / (sc.grid[3] - 1 - 2PAD)
    @inbounds begin
        g[1] = x0 - PAD * hx
        g[2] = y0 - PAD * hy
        g[3] = z0 - PAD * hz
        g[4] = hx
        g[5] = hy
        g[6] = hz
        g[7] = n1
        g[8] = n2
        g[9] = n3
    end
    return nothing
end

function geometry!(g, X, part, bin, sc::SpaceCharge)
    nb = sc.bins
    sx = 0.0
    sy = 0.0
    sz = 0.0
    if sc.align
        @inbounds for i in axes(X, 1)
            bin[i] > 0 || continue
            sx += part[i] * X[i, 2]
            sy += part[i] * X[i, 4]
            sz += part[i] * X[i, 6]
        end
    end
    norm = sqrt(sx * sx + sy * sy + sz * sz)
    n1, n2, n3 = sc.align && norm > 0 ? (sx / norm, sy / norm, sz / norm) : (0.0, 0.0, 1.0)
    x0, x1, y0, y1, z0, z1 = Inf, -Inf, Inf, -Inf, Inf, -Inf
    @inbounds for i in axes(X, 1)
        bin[i] > 0 || continue
        x, y, z = X[i, 1], X[i, 3], X[i, 5]
        if sc.align
            x, y, z = _to_axis(n1, n2, n3, x, y, z)
        end
        x < x0 && (x0 = x)
        x > x1 && (x1 = x)
        y < y0 && (y0 = y)
        y > y1 && (y1 = y)
        z < z0 && (z0 = z)
        z > z1 && (z1 = z)
    end
    _set_box!(g, sc, x0, x1, y0, y1, z0, z1, n1, n2, n3)
    @inbounds for b in 1:nb
        s = 0.0
        n = 0.0
        for i in axes(X, 1)
            bin[i] == b || continue
            s += part[i] * (sc.align ? n1 * X[i, 2] + n2 * X[i, 4] + n3 * X[i, 6] : X[i, 6])
            n += part[i]
        end
        g[NGEOM+b] = n > 0 ? s / n : NaN
    end
    return nothing
end

# ── particles <-> grid ───────────────────────────────────────────────────────

# First node and weights of the assignment function. The third weight is 0 for CIC.
@inline function _stencil(s, shape)
    if shape == 1
        i = unsafe_trunc(Int, s)
        t = s - i
        return i, 1.0 - t, t, zero(t)
    else
        i = unsafe_trunc(Int, s + 0.5)
        t = s - i
        return i - 1, 0.5 * (0.5 - t)^2, 0.75 - t * t, 0.5 * (0.5 + t)^2
    end
end

@inline function _grid_position(X, i, g, align)
    @inbounds begin
        x, y, z = X[i, 1], X[i, 3], X[i, 5]
        if align
            x, y, z = _to_axis(g[7], g[8], g[9], x, y, z)
        end
        return _short(x - g[1]) / _short(g[4]), _short(y - g[2]) / _short(g[5]), _short(z - g[3]) / _short(g[6])
    end
end

# On a device many particles add to a node at the same time, see TimePadGPUExt.
Base.@propagate_inbounds _deposit!(rho, q, i, j, k) = (rho[i, j, k] += q; nothing)
Base.@propagate_inbounds _deposit!(rho, q, i, j) = (rho[i, j] += q; nothing)

function deposit!(rho, X, part, bin, b, g, sc::SpaceCharge, range)
    n = sc.shape + 1
    @inbounds for i in range
        bin[i] == b || continue
        u, v, w = _grid_position(X, i, g, sc.align)
        iu, u1, u2, u3 = _stencil(u, sc.shape)
        iv, v1, v2, v3 = _stencil(v, sc.shape)
        iw, w1, w2, w3 = _stencil(w, sc.shape)
        for c in 1:n
            wc = part[i] * (c == 1 ? w1 : c == 2 ? w2 : w3)
            for bb in 1:n
                wb = (bb == 1 ? v1 : bb == 2 ? v2 : v3) * wc
                _deposit!(rho, u1 * wb, iu + 1, iv + bb, iw + c)
                _deposit!(rho, u2 * wb, iu + 2, iv + bb, iw + c)
                n == 3 && _deposit!(rho, u3 * wb, iu + 3, iv + bb, iw + c)
            end
        end
    end
    return nothing
end

# Self-field at the particles, written into the six columns of F.
function gather!(F, X, bin, eb, g, sc::SpaceCharge, range)
    n = sc.shape + 1
    first_ = first(range)
    @inbounds for i in range
        bin[i] > 0 || continue
        u, v, w = _grid_position(X, i, g, sc.align)
        iu, u1, u2, u3 = _stencil(u, sc.shape)
        iv, v1, v2, v3 = _stencil(v, sc.shape)
        iw, w1, w2, w3 = _stencil(w, sc.shape)
        o = zero(u1)
        e1, e2, e3, b1, b2 = o, o, o, o, o
        for c in 1:n
            wc = c == 1 ? w1 : c == 2 ? w2 : w3
            for bb in 1:n
                wb = (bb == 1 ? v1 : bb == 2 ? v2 : v3) * wc
                for a in 1:n
                    p = (a == 1 ? u1 : a == 2 ? u2 : u3) * wb
                    e1 += p * eb[1, iu+a, iv+bb, iw+c]
                    e2 += p * eb[2, iu+a, iv+bb, iw+c]
                    e3 += p * eb[3, iu+a, iv+bb, iw+c]
                    b1 += p * eb[4, iu+a, iv+bb, iw+c]
                    b2 += p * eb[5, iu+a, iv+bb, iw+c]
                end
            end
        end
        b3 = o
        if sc.align
            n1, n2, n3 = _short(g[7]), _short(g[8]), _short(g[9])
            e1, e2, e3 = _from_axis(n1, n2, n3, e1, e2, e3)
            b1, b2, b3 = _from_axis(n1, n2, n3, b1, b2, b3)
        end
        j = i - first_ + 1
        F[j, 1] = e1
        F[j, 2] = e2
        F[j, 3] = e3
        F[j, 4] = b1 * (1 / C_LIGHT)
        F[j, 5] = b2 * (1 / C_LIGHT)
        F[j, 6] = b3 * (1 / C_LIGHT)
    end
    return nothing
end

# ── Green function ───────────────────────────────────────────────────────────

# log(u + r) with r² = u² + rest, free of cancellation for u < 0.
@inline _log_sum(u, r, rest) = u >= 0 ? log(u + r) : log(rest / (r - u))

# Triple antiderivative of 1/sqrt(x² + y² + z²). y may not vanish together with
# another coordinate; cell corners never do that.
@inline function _antiderivative(x, y, z)
    x2, y2, z2 = x * x, y * y, z * z
    r = sqrt(x2 + y2 + z2)
    return y * z * _log_sum(x, r, y2 + z2) + x * z * _log_sum(y, r, x2 + z2) + x * y * _log_sum(z, r, x2 + y2) -
           0.5 * (x2 * atan(y * z / (x * r)) + y2 * atan(x * z / (y * r)) + z2 * atan(x * y / (z * r)))
end

@inline _bin_gamma(g, b) = sqrt(1 + g[NGEOM+b]^2)

# Corner values for source-observer offsets 0:n in x, y and z.
function green_corners!(corner, g, b, planes)
    hx, hy, hz = g[4], g[5], g[6] * _bin_gamma(g, b)
    @inbounds for k in planes, j in axes(corner, 2)
        for i in axes(corner, 1)
            corner[i, j, k] = _antiderivative((i - 1.5) * hx, (j - 1.5) * hy, (k - 1.5) * hz)
        end
    end
    return nothing
end

# The image of a charge at z' sits at -z'. With the source order reversed along z,
# the distance z + z' is again a function of the index difference.
function image_corners!(corner, g, b, planes)
    gamma = _bin_gamma(g, b)
    hx, hy, hz = g[4], g[5], g[6] * gamma
    nz = size(corner, 3) ÷ 2
    shift = gamma * 2 * g[3] + (nz - 1) * hz
    @inbounds for k in planes, j in axes(corner, 2)
        for i in axes(corner, 1)
            corner[i, j, k] = _antiderivative((i - 1.5) * hx, (j - 1.5) * hy, shift + (k - nz - 0.5) * hz)
        end
    end
    return nothing
end

@inline function _cell_difference(c, i, j, k)
    @inbounds return ((c[i+1, j+1, k+1] - c[i, j+1, k+1]) - (c[i+1, j, k+1] - c[i, j, k+1])) -
                     ((c[i+1, j+1, k] - c[i, j+1, k]) - (c[i+1, j, k] - c[i, j, k]))
end

# Mean of 1/r over a cell, laid out for circular convolution on the doubled grid.
function fill_green!(green, corner, g, b)
    nx, ny, nz = size(green) .÷ 2
    scale = 1 / (g[4] * g[5] * g[6] * _bin_gamma(g, b))
    fill!(green, 0.0)
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        v = scale * _cell_difference(corner, i, j, k)
        ii = i == 1 ? 1 : 2nx + 2 - i
        jj = j == 1 ? 1 : 2ny + 2 - j
        kk = k == 1 ? 1 : 2nz + 2 - k
        green[i, j, k] = v
        i > 1 && (green[ii, j, k] = v)
        j > 1 && (green[i, jj, k] = v)
        k > 1 && (green[i, j, kk] = v)
        i > 1 && j > 1 && (green[ii, jj, k] = v)
        i > 1 && k > 1 && (green[ii, j, kk] = v)
        j > 1 && k > 1 && (green[i, jj, kk] = v)
        i > 1 && j > 1 && k > 1 && (green[ii, jj, kk] = v)
    end
    return nothing
end

function fill_green_image!(green, corner, g, b)
    nx, ny, nz = size(green) .÷ 2
    scale = -1 / (g[4] * g[5] * g[6] * _bin_gamma(g, b))        # the image has opposite charge
    fill!(green, 0.0)
    @inbounds for k in 1:2nz-1, j in 1:ny, i in 1:nx
        v = scale * _cell_difference(corner, i, j, k)
        m = k - nz                                                # index difference
        kk = m >= 0 ? m + 1 : 2nz + m + 1
        ii = i == 1 ? 1 : 2nx + 2 - i
        jj = j == 1 ? 1 : 2ny + 2 - j
        green[i, j, kk] = v
        i > 1 && (green[ii, j, kk] = v)
        j > 1 && (green[i, jj, kk] = v)
        i > 1 && j > 1 && (green[ii, jj, kk] = v)
    end
    return nothing
end

function fill_charge!(padded, rho, reversed)
    nx, ny, nz = size(rho)
    fill!(padded, 0.0)
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        padded[i, j, reversed ? nz + 1 - k : k] = rho[i, j, k]
    end
    return nothing
end

# Difference of the potential over two cells, one-sided at the faces of the box.
Base.@propagate_inbounds function _potential_difference(phi, i, j, k, nx, ny, nz)
    dx = i == 1 ? 4phi[2, j, k] - 3phi[1, j, k] - phi[3, j, k] :
         i == nx ? 3phi[nx, j, k] - 4phi[nx-1, j, k] + phi[nx-2, j, k] : phi[i+1, j, k] - phi[i-1, j, k]
    dy = j == 1 ? 4phi[i, 2, k] - 3phi[i, 1, k] - phi[i, 3, k] :
         j == ny ? 3phi[i, ny, k] - 4phi[i, ny-1, k] + phi[i, ny-2, k] : phi[i, j+1, k] - phi[i, j-1, k]
    dz = k == 1 ? 4phi[i, j, 2] - 3phi[i, j, 1] - phi[i, j, 3] :
         k == nz ? 3phi[i, j, nz] - 4phi[i, j, nz-1] + phi[i, j, nz-2] : phi[i, j, k+1] - phi[i, j, k-1]
    return dx, dy, dz
end

# Add the laboratory field of one bin. `direction` is +1 for the bunch and -1 for
# its image, which moves the other way and so has the opposite magnetic field.
function add_field!(eb, phi, g, b, coulomb, direction)
    _, nx, ny, nz = size(eb)
    gamma = _bin_gamma(g, b)
    beta = direction * g[NGEOM+b] / gamma
    ax = -0.5 * coulomb * gamma / g[4]
    ay = -0.5 * coulomb * gamma / g[5]
    az = -0.5 * coulomb / (gamma * g[6])
    @inbounds for k in 1:nz, j in 1:ny, i in 1:nx
        dx, dy, dz = _potential_difference(phi, i, j, k, nx, ny, nz)
        ex = ax * dx
        ey = ay * dy
        eb[1, i, j, k] += ex
        eb[2, i, j, k] += ey
        eb[3, i, j, k] += az * dz
        eb[4, i, j, k] -= beta * ey
        eb[5, i, j, k] += beta * ex
    end
    return nothing
end

# ── solver driver ────────────────────────────────────────────────────────────

# Run f(1), …, f(n), on threads if asked to.
@inline function _pfor(f::F, n::Int, threaded::Bool) where {F}
    if threaded && n > 1 && Threads.nthreads() > 1
        Threads.@threads for i in 1:n
            f(i)
        end
    else
        for i in 1:n
            f(i)
        end
    end
    return nothing
end

_block(n::Int, blocks::Int, i::Int) = (div((i - 1) * n, blocks) + 1):div(i * n, blocks)

function charge!(w::SpaceChargeWork, X, part, bin, b, threaded)
    _pfor(DEPOSIT_BLOCKS, threaded) do k
        fill!(w.blocks[k], 0.0)
        deposit!(w.blocks[k], X, part, bin, b, w.g, w.sc, _block(size(X, 1), DEPOSIT_BLOCKS, k))
    end
    _pfor(size(w.rho, 3), threaded) do k
        @inbounds for j in axes(w.rho, 2), i in axes(w.rho, 1)
            s = 0.0
            for block in w.blocks
                s += block[i, j, k]
            end
            w.rho[i, j, k] = s
        end
    end
    return nothing
end

# Self-field of all bins on the grid, from the particles in flight.
function selffield!(w::SpaceChargeWork, X, part, bin, coulomb, image::Bool, threaded::Bool)
    geometry!(w.g, X, part, bin, w.sc)
    fill!(w.eb, 0.0)
    for b in 1:w.sc.bins
        isnan(w.g[NGEOM+b]) && continue         # empty bin
        charge!(w, X, part, bin, b, threaded)
        _pfor(k -> green_corners!(w.corner, w.g, b, k:k), size(w.corner, 3), threaded)
        fill_green!(w.green, w.corner, w.g, b)
        fill_charge!(w.padded, w.rho, false)
        convolve!(w.phi, w.padded, w.green, w.plan)
        add_field!(w.eb, w.phi, w.g, b, coulomb, 1.0)
        image || continue
        _pfor(k -> image_corners!(w.corner_image, w.g, b, k:k), size(w.corner_image, 3), threaded)
        fill_green_image!(w.green, w.corner_image, w.g, b)
        fill_charge!(w.padded, w.rho, true)
        convolve!(w.phi, w.padded, w.green, w.plan)
        add_field!(w.eb, w.phi, w.g, b, coulomb, -1.0)
    end
    return nothing
end
