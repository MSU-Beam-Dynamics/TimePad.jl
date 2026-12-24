# Wakefields against sums over pairs of particles and an impedance, and CSR against the exact
# radiated power and the analytic transients of the relativistic limit.
include("helpers.jl")
using Test
using TimePad: Z0_C, GAUSS_X, GAUSS_W, ReferencePath, csr_kernel, _power_of_two

# Particles on the axis along z, free of the noise of random numbers.
function pencil(z, ek; charge, x=zero(z), y=zero(z))
    X = zeros(length(z), 6)
    X[:, 1], X[:, 3], X[:, 5] = x, y, z
    X[:, 6] .= gamma_beta(ek)
    return Bunch(X; charge)
end
# Quantiles of a Gaussian.
function gaussian_points(n, sigma)
    z = range(-6, 6, 200_001)
    F = cumsum(exp.(-z .^ 2 ./ 2))
    return [sigma * z[searchsortedfirst(F, (i - 0.5) / n * F[end])] for i in 1:n]
end
ELECTRON_GAIN = C_LIGHT / ELECTRON.mass * ELECTRON.charge      # γβ per V/m and s

@testset "wake functions" begin
    # SLAC-PUB-7862 and 9663: the wakes start with Z0c/πa² and with the slope 2Z0c/πa⁴.
    for (l, t, a) in ((structure_wake(; iris=5e-3, gap=8e-3, period=1e-2)..., 5e-3), (resistive_wall_wake(; radius=2e-3, conductivity=5.8e7)..., 2e-3))
        @test l(0.0) ≈ Z0_C / (pi * a^2) rtol = 1e-9
        @test t(1e-12) / 1e-12 ≈ 2Z0_C / (pi * a^4) rtol = 1e-2
        @test l(1e-4) < l(0.0) && t(1e-4) > 0
    end
    # The wake is the transform of the impedance Z(κ) = 2s0/ca² / ((1+i)/√κ - iκ/2)
    # (K. Bane, SLAC-PUB-16203, eq. 3, in Gaussian units, 1 → Z0c/4π), and
    # W(s) = 2/π ∫ c Re Z(k) cos(ks) dk over the positive k.
    a, sigma = 2e-3, 5.8e7
    s0 = cbrt(2a^2 * C_LIGHT / (Z0_C * sigma))
    l, t = resistive_wall_wake(; radius=a, conductivity=sigma)
    re(k) = real(1 / ((1 + im) / sqrt(k) - im * k / 2))
    # κ = v² removes the root at 0; the tail beyond falls like κ^-2.5.
    transform(s) = (h = 1e-3; sum(v -> 2v * re(v^2) * cos(v^2 * s / s0), h/2:h:60) * h)
    for s in (0.3, 1.0, 3.0, 8.0) .* s0
        @test l(s) ≈ Z0_C / (4pi) * 2 / pi * 2 / a^2 * transform(s) atol = 2e-4 * l(0.0)
        h = s / 400
        @test t(s) ≈ 2 / a^2 * sum(l((i - 0.5) * h) for i in 1:400) * h rtol = 1e-4
    end
    w = WakeTable([0.0, 1.0, 3.0], [4.0, 2.0, 0.0])
    @test w.((0.0, 0.5, 2.0, 3.0, 9.0)) == (4.0, 3.0, 1.0, 0.0, 0.0)
    @test_throws ArgumentError WakeTable([0.1, 1.0], [1.0, 1.0])
    @test_throws DimensionMismatch WakeTable([0.0, 1.0], [1.0])
end

@testset "wakes against sums over all pairs" begin
    n, q, len = 4000, 1e-9, 0.1
    z = sort!(2e-4 .* randn(Xoshiro(1), n))
    x, y = 1e-3 .+ 2.0 .* z, fill(-5e-4, n)
    b = pencil(z .- 0.05, 1e9; charge=q, x, y)
    longitudinal, transverse = structure_wake(; iris=5e-3, gap=8e-3, period=1e-2)
    w = Wakefield(longitudinal, transverse; zedge=0.0, length=len, cells=256)
    line = Beamline()
    sim = Simulation(line, plan_steps(line, b; zstop=0.15, dz=2e-3); wakes=[w])
    o, _ = propagate(b, sim)
    # What every particle feels from those ahead, and from itself half of w(0).
    pairs(f, m) = [(sum(j -> m[j] * f(z[j] - z[i]), i+1:n; init=0.0) + m[i] * f(0.0) / 2) * q / n * len for i in 1:n]
    scale = 1 / ELECTRON.mass                       # γβ per volt, for β = 1
    for (j, exact) in ((6, -scale .* pairs(longitudinal, ones(n))), (2, scale .* pairs(transverse, x)), (4, scale .* pairs(transverse, y)))
        got = o.X[:, j] .- b.X[:, j]
        @test sum(got) ≈ sum(exact) rtol = 2e-3
        @test maximum(abs.(got .- exact)) < 0.02 * maximum(abs.(exact))
    end
    @test propagate(b, Simulation(line, sim.plan; wakes=[w], threaded=false))[1].X == o.X
    c = b
    for piece in cut(sim, 0.02, 0.07)
        c = propagate(c, piece)[1]
    end
    @test c.X == o.X

    # A structure behind a bend: everything turned by the same rotation.
    placed = Placed(UniformField(); yaw=0.4, pitch=-0.2)
    R = TimePad._placement(placed)
    origin = SVector(0.3, -0.1, 0.2)
    X = copy(b.X)
    for i in 1:n
        X[i, [1, 3, 5]] = R * b.X[i, [1, 3, 5]] + origin
        X[i, [2, 4, 6]] = R * b.X[i, [2, 4, 6]]
    end
    turned = Wakefield(longitudinal, transverse; zedge=0.0, length=len, cells=256, origin, yaw=0.4, pitch=-0.2)
    r, _ = propagate(Bunch(X; charge=q), Simulation(line, StepPlan(0.0, sim.plan.dts, sim.plan.zref); wakes=[turned]))
    @test maximum(norm(R' * r.X[i, [2, 4, 6]] - o.X[i, [2, 4, 6]]) for i in 1:n) < 1e-9 * maximum(abs.(o.X[:, 6] .- b.X[:, 6])) + 1e-11

    # Two halves of a structure, and a wake from a table.
    halves = [Wakefield(longitudinal, transverse; zedge, length=len / 2, cells=256) for zedge in (0.0, len / 2)]
    @test propagate(b, Simulation(line, sim.plan; wakes=halves))[1].X ≈ o.X rtol = 1e-12
    s = range(0, 3e-3, 3001)
    table = Wakefield(WakeTable(s, longitudinal.(s)); zedge=0.0, length=len)
    @test propagate(b, Simulation(line, sim.plan; wakes=[table]))[1].X[:, 6] ≈
          propagate(b, Simulation(line, sim.plan; wakes=[Wakefield(longitudinal; zedge=0.0, length=len)]))[1].X[:, 6] rtol = 1e-6
    short = Wakefield(WakeTable([0.0, 1e-4], [1.0, 1.0]); zedge=0.0, length=len)
    @test_throws ArgumentError propagate(b, Simulation(line, sim.plan; wakes=[short]))
    @test_throws ArgumentError Wakefield(nothing; zedge=0.0, length=1.0)
end

# A path that is straight, then an arc of radius 1 m, then straight again.
function arc_path(gamma, ds, before, bend, after=0)
    u = sqrt(gamma^2 - 1)
    r, p, angle = [SVector(0.0, 0.0, 0.0)], [SVector(0.0, 0.0, u)], 0.0
    for i in 1:before+bend+after
        t0 = angle
        before < i <= before + bend && (angle += ds)
        push!(r, r[end] + (angle == t0 ? ds * SVector(sin(angle), 0.0, cos(angle)) : SVector(cos(t0) - cos(angle), 0.0, sin(angle) - sin(t0))))
        push!(p, u * SVector(sin(angle), 0.0, cos(angle)))
    end
    return ReferencePath(r, p)
end
gauss(z, sigma) = exp(-z^2 / 2sigma^2) / (sqrt(2pi) * sigma)
# Field of a Gaussian line charge in V/m times 4πε0/q, and the energy that it loses per metre.
wake(k, sigma, z) = sum(k.longitudinal[m] * gauss(z - k.lag[m], sigma) for m in eachindex(k.lag); init=0.0)
function energy_loss(k, sigma)
    h = sigma / 20
    return -h * sum(z -> gauss(z, sigma) * wake(k, sigma, z), -8sigma:h:8sigma)
end

# Schott's formula for the power that a charge on a circle of 1 m radiates into the harmonic n
# (Landau and Lifshitz II, §74), summed with the form factor of a Gaussian bunch: the energy
# lost per metre times 4πε0/q². It is exact for any velocity.
function radiated(gamma, sigma)
    beta = sqrt(1 - 1 / gamma^2)
    J(n, x) = (M = 4n + 100; sum(t -> cos(n * t - x * sin(t)), pi .* ((1:M) .- 0.5) ./ M) / M)
    total = 0.0
    for n in 1:ceil(Int, 5 / sigma)
        integral = beta / 40 * sum(w * J(2n, 2n * beta * (p - 1 + x) / 40) for p in 1:40, (x, w) in zip(GAUSS_X, GAUSS_W))
        total += exp(-(n * sigma)^2) * 2 * (n * beta^2 * (J(2n - 1, 2n * beta) - J(2n + 1, 2n * beta)) / 2 - n^2 * (1 - beta^2) * integral)
    end
    return total
end

@testset "CSR loses the energy that is radiated" begin
    for (gamma, sigma) in ((1.05, 0.05), (1.6, 0.03), (3.0, 0.03), (10.0, 0.03))
        k = csr_kernel(arc_path(gamma, 0.01, 0, 2000), 1000, _power_of_two(16sigma))
        @test energy_loss(k, sigma) ≈ radiated(gamma, sigma) rtol = 1e-7
    end
    # The relativistic limit 3^(1/6) Γ(2/3)² / 2π · σ^(-4/3), up to terms of (σ/R)^(2/3).
    k = csr_kernel(arc_path(1e4, 0.002, 0, 1000), 990, _power_of_two(12e-4))
    @test energy_loss(k, 1e-4) ≈ 0.3504565 * 1e-4^(-4 / 3) rtol = 2e-3
end

@testset "CSR at the entrance and behind a bend" begin
    # E. Saldin et al., NIM A 398, 373 (1997), and G. Stupakov and P. Emma, SLAC-PUB-9242 (2002), as
    # quoted in the manual of IMPACT-T, eqs. 24 and 25, for β = 1. `slope` is dλ/ds.
    gamma, sigma = 3e3, 5e-5
    slope(z) = -z / sigma^2 * gauss(z, sigma)
    peak(k) = maximum(z -> abs(wake(k, sigma, z)), -4sigma:sigma/4:4sigma)
    for bend in (40, 80, 160)
        phi = (bend - 0.5) * 1e-3               # the observer is in the middle of a step
        k = csr_kernel(arc_path(gamma, 1e-3, 100, bend), 100 + bend, _power_of_two(12sigma))
        sl = phi^3 / 24
        for z in (-2:0.5:2) .* sigma
            # With s - s' = v³ the integrand has no singularity.
            h = cbrt(sl) / 400
            integral = sum(v -> 3v * slope(z - v^3), h/2:h:cbrt(sl)) * h
            exact = -2 / cbrt(3) * (integral + (gauss(z - sl, sigma) - gauss(z - 4sl, sigma)) / cbrt(sl))
            @test wake(k, sigma, z) ≈ exact atol = 0.01 * peak(k)
        end
    end
    bend, phi = 100, 0.1
    for after in (20, 100)
        x = (after - 0.5) * 1e-3
        k = csr_kernel(arc_path(gamma, 1e-3, 100, bend, after), 100 + bend + after, _power_of_two(12sigma))
        lag(psi) = psi^3 / 24 * (psi + 4x) / (psi + x)
        for z in (-2:0.5:2) .* sigma
            h = phi / 2000
            integral = sum(p -> slope(z - lag(p)) / (p + 2x) * (lag(p + h / 2) - lag(p - h / 2)), h/2:h:phi)
            exact = -4 * (integral + (gauss(z - lag(phi), sigma) - gauss(z - phi^2 / 6 * (phi + 3x), sigma)) / (phi + 2x))
            @test wake(k, sigma, z) ≈ exact atol = 0.01 * peak(k)
        end
    end
    @test isempty(csr_kernel(arc_path(gamma, 1e-3, 100, 0), 50, 1e-3).lag)
end

# Energy that a Gaussian bunch radiates on an arc of 1 m and angle phi between two straight lines,
# times 4πε0/q²: the spectrum of one charge (Jackson, eq. 14.65) times the form factor of the bunch.
function radiated_on_arc(gamma, phi, sigma)
    beta = sqrt(1 - 1 / gamma^2)
    rule(a, b, n) = [(a + (b - a) * (i - 1 + x) / n, w * (b - a) / n) for i in 1:n for (x, w) in zip(GAUSS_X, GAUSS_W)]
    arc, frequencies, azimuths = rule(0.0, phi, 100), rule(0.0, 6 * beta / sigma, 16), rule(0.0, 1.0pi, 16)
    return sum(rule(-1.0, 1.0, 25)) do (c, wc)
        s = sqrt(1 - c^2)
        sum(azimuths) do (f, wf)
            n = SVector(s * cos(f), s * sin(f), c)
            amplitude = map(arc) do (a, wa)
                b, db = beta * SVector(sin(a), 0.0, cos(a)), beta^2 * SVector(cos(a), 0.0, -sin(a))
                cross(n, cross(n - b, db)) / (1 - dot(n, b))^2 * wa / beta
            end
            phase = [a / beta - dot(n, SVector(1 - cos(a), 0.0, sin(a))) for (a, _) in arc]
            wc * wf * sum(((w, ww),) -> ww * exp(-(w * sigma / beta)^2) * sum(abs2, sum(amplitude .* cis.(w .* phase))), frequencies)
        end
    end / (2pi^2)
end

@testset "CSR conserves energy at any velocity" begin
    # What the bunch loses before, in and behind the bend is all that it radiates.
    for (gamma, phi) in ((1.6, 0.5), (3.0, 1.0))
        sigma, u, t = 0.05, sqrt(gamma^2 - 1), SVector(sin(phi), 0.0, cos(phi))
        steps = [fill(0.005, 80); fill(phi / 100, 100); 0.005 .* 1.03 .^ (1:220)]
        r, p = [SVector(0.0, 0.0, -0.4)], [SVector(0.0, 0.0, u)]
        for (i, d) in enumerate(steps)
            a = phi / 100 * clamp(i - 80, 0, 100)
            push!(r, i <= 80 ? r[end] + SVector(0.0, 0.0, d) : i <= 180 ? SVector(1 - cos(a), 0.0, sin(a)) : r[end] + d * t)
            push!(p, u * SVector(sin(a), 0.0, cos(a)))
        end
        path = ReferencePath(r, p)
        lost = sum(steps[i] * energy_loss(csr_kernel(path, i, _power_of_two(16sigma)), sigma) for i in eachindex(steps))
        @test lost ≈ radiated_on_arc(gamma, phi, sigma) rtol = 3e-4
    end
end

@testset "tracking with CSR" begin
    # 50 MeV on a circle of 1 m: after the entrance the mean energy falls as fast as the bunch radiates.
    ek, sigma, q = 50e6, 5e-4, 1e-11
    # All particles are on the same circle: a straight bunch would stay parallel to itself.
    points = gaussian_points(20_000, sigma)
    b = pencil(points, ek; charge=q)
    for (i, angle) in enumerate(points)
        b.X[i, :] = [1 - cos(angle), sin(angle) * gamma_beta(ek), 0.0, 0.0, sin(angle), cos(angle) * gamma_beta(ek)]
    end
    line = Beamline(:b => UniformField(; b=(0.0, gamma_beta(ek) * ELECTRON.mass / C_LIGHT, 0.0)))
    sim = Simulation(line, plan_steps(line, b; zstop=sin(1.0), dz=5e-3); csr=CSR(cells=128))
    screens = 0.75:0.05:0.95
    pieces = cut(sim, sin.(screens)...)
    c, energy, path = b, Float64[], Float64[]
    for piece in pieces
        c, _ = propagate(c, piece)
        push!(energy, mean_kinetic_energy(c.X, c.alive, ELECTRON.mass))
        push!(path, C_LIGHT * c.t)
    end
    gamma = 1 + ek / ELECTRON.mass
    rate = (energy[1] - energy[end]) / (path[end] - path[1])
    @test rate ≈ q / (4pi * EPS0) * energy_loss(csr_kernel(arc_path(gamma, 0.002, 0, 1000), 900, _power_of_two(12sigma)), sigma) rtol = 0.01
    o, _ = propagate(b, sim)
    @test c.X == o.X
    @test propagate(b, Simulation(line, sim.plan; csr=CSR(cells=128), threaded=false))[1].X == o.X

    straight = Beamline()
    plan = plan_steps(straight, b; zstop=0.1)
    @test propagate(b, Simulation(straight, plan; csr=CSR()))[1].X == propagate(b, Simulation(straight, plan))[1].X
    @test_throws ArgumentError Simulation(straight, StepPlan(0.0, [1e-12], [0.0, 0.0]); csr=CSR())
end

@testset "what a surrogate depends on" begin
    b = pencil(gaussian_points(100, 1e-3), 1e6; charge=1e-10)
    line = Beamline(:bend => SectorField(; by=2e-2, zedge=0.1, length=0.1, angle=0.2, fringe=0.01))
    plan = plan_steps(line, b; zstop=0.3)
    print(; kw...) = TimePad.fingerprint(Simulation(line, plan; kw...), [], (0.0, 0.3))
    wake(; length=0.1, scale=1.0) = Wakefield(WakeTable([0.0, 1.0], [scale, 0.0]); zedge=0.0, length)
    all_ = [print(), print(wakes=[wake()]), print(wakes=[wake(length=0.2)]), print(wakes=[wake(scale=2.0)]), print(csr=CSR()), print(csr=CSR(cells=32))]
    @test allunique(all_)
    @test print(wakes=[wake()]) == all_[2]
end
