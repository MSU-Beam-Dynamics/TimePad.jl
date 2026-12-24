# Spin precession against the covariant equation of motion, exact angles, and the EIC's use of it.
include("helpers.jl")
using Test

const DEUTERON = Species(1875.61294500e6, 1.0, -0.14298726)
uniform(steps, t) = StepPlan(0.0, fill(t / steps, steps), collect(range(0.0, 1.0, steps + 1)))
one_particle(u, s; species=ELECTRON) = polarize!(Bunch([0 u[1] 0 u[2] 0 u[3]]; charge=0.0, species), s)
spin(b) = SVector{3}(b.spin[1, :])
momentum(b) = SVector{3}(b.X[1, [2, 4, 6]])

# The equation of Bargmann, Michel and Telegdi for the spin four-vector (Jackson, eq. 11.164), by
# the method of Runge and Kutta, in constant fields. The spin at rest comes from it by a boost.
function covariant(u, s, e, b, t, species; n=4000)
    k, G, cb = species.charge / species.mass, species.anomaly, C_LIGHT * b
    add(y, c, k) = map((a, b) -> a + c * b, y, k)
    F(v0, v) = (dot(e, v), v0 * e + cross(v, cb))
    function slope((g, u, a0, a))
        (f0, f), (m0, m) = F(g, u), F(a0, a)
        x = a0 * f0 - dot(a, f)
        return (k * f0, k * f, k * ((1 + G) * m0 + G * g * x), k * ((1 + G) * m + G * u * x)) .* (C_LIGHT / g)
    end
    g = sqrt(1 + dot(u, u))
    y = (g, u, dot(u, s), s + u * dot(u, s) / (g + 1))
    h = t / n
    for _ in 1:n
        k1 = slope(y)
        k2 = slope(add(y, h / 2, k1))
        k3 = slope(add(y, h / 2, k2))
        k4 = slope(add(y, h, k3))
        y = add(add(add(add(y, h / 6, k1), h / 3, k2), h / 3, k3), h / 6, k4)
    end
    g, u, a0, a = y
    return u, a - u * a0 / (g + 1)
end

@testset "any field, against the covariant equation" begin
    s = SVector(0.6, -0.64, 0.48)
    for (species, u, e, b, t) in (
            (ELECTRON, SVector(0.3, -0.5, 1.2), SVector(2e6, -1e6, 3e6), SVector(0.004, 0.006, -0.003), 1.5e-9),
            (ELECTRON, SVector(2.0, 1.0, 20.0), SVector(5e6, 8e6, -4e6), SVector(-0.05, 0.03, 0.06), 3e-9),
            (PROTON, SVector(0.1, 0.2, 0.6), SVector(2e7, -3e7, 1e7), SVector(1.0, 0.5, -0.8), 1e-8),
            (DEUTERON, SVector(0.1, 0.0, 0.9), SVector(-3e7, 1e7, 2e7), SVector(0.7, 1.5, 0.4), 2e-8))
        exact_u, exact = covariant(u, s, e, b, t, species)
        @test norm(exact) ≈ 1 atol = 1e-9
        @test norm(exact - s) > 0.3
        line = Beamline(:f => UniformField(; e, b))
        errors = map((200, 400, 800)) do n
            o = propagate(one_particle(u, s; species), Simulation(line, uniform(n, t)))[1]
            @test norm(spin(o)) ≈ 1 atol = 1e-13
            (norm(spin(o) - exact), norm(momentum(o) - exact_u) / norm(exact_u))
        end
        @test errors[3][1] < 1e-4
        # Second order, as the momentum.
        @test 3.7 < errors[1][1] / errors[2][1] < 4.3 && 3.7 < errors[2][1] / errors[3][1] < 4.3
    end
end

@testset "exact angles" begin
    q = ELECTRON.charge * C_LIGHT^2 / ELECTRON.mass            # q/m
    G = ELECTRON.anomaly
    # Without an anomaly a spin along the momentum stays there in any magnetic field, exactly.
    b = one_particle((0.3, -0.5, 1.2), normalize(SVector(0.3, -0.5, 1.2)); species=Species(ELECTRON.mass, -1.0, 0.0))
    o = propagate(b, Simulation(Beamline(:f => UniformField(; b=(0.01, 0.02, -0.03))), uniform(50, 3e-9)))[1]
    @test norm(spin(o) - normalize(momentum(o))) < 1e-13
    @test norm(spin(o) - spin(b)) > 0.3
    # Across a magnetic field it gains γG times the angle of the orbit on the momentum.
    for (species, ek, by, t) in ((ELECTRON, 50e6, 1.0, 3e-9), (PROTON, 200e6, 2.0, 2e-8))
        u = gamma_beta(ek, species)
        o = propagate(one_particle((0, 0, u), (0, 0, 1); species), Simulation(Beamline(:f => UniformField(; b=(0, by, 0))), uniform(6000, t)))[1]
        gamma = 1 + ek / species.mass
        angle(v) = atan(v[1], v[3])
        turn = -species.charge * C_LIGHT^2 / species.mass * by / gamma * t
        @test rem2pi(angle(momentum(o)) - turn, RoundNearest) ≈ 0 atol = 1e-5
        @test rem2pi(angle(spin(o)) - angle(momentum(o)) - gamma * species.anomaly * turn, RoundNearest) ≈ 0 atol = 1e-5
    end
    # Along a solenoid the spin across it turns by (1 + G)·q∫B dz/p.
    line = Beamline(:s => SolenoidField(; b0=0.05, length=0.1, radius=0.02, center=0.3))
    b = one_particle((0, 0, gamma_beta(320e3)), (1, 0, 0))
    o = propagate(b, Simulation(line, plan_steps(line, b; zstop=0.6, dz=3e-4)))[1]
    field = sum(field_at(line, 0.0, 0.0, z, 0.0)[6] for z in 0.5e-4:1e-4:0.6) * 1e-4
    @test atan(o.spin[1, 2], o.spin[1, 1]) ≈ -(1 + G) * q / C_LIGHT * field / gamma_beta(320e3) rtol = 1e-5
    # A Wien filter leaves the orbit straight and turns the spin by (1 + G)·q∫B dz/(γp).
    gamma, by, t = 1 + 320e3 / ELECTRON.mass, 0.01, 2e-9
    beta = sqrt(1 - 1 / gamma^2)
    wien = Beamline(:w => UniformField(; e=(beta * C_LIGHT * by, 0, 0), b=(0, by, 0)))
    o = propagate(b, Simulation(wien, uniform(400, t)))[1]
    @test norm(momentum(o) - momentum(b)) < 1e-5
    @test atan(o.spin[1, 3], o.spin[1, 1]) ≈ (1 + G) * q * by / gamma^2 * t rtol = 1e-5
end

@testset "self-field" begin
    # One tiny step: the change of the spin follows from the force on the particle, since the
    # self-field is electric in the frame of the bunch, and B = β×E/c.
    n = 5000
    P = ball(Xoshiro(1), n) .* 1e-3
    u = 0.8
    gamma, G, dt = sqrt(1 + u^2), ELECTRON.anomaly, 1e-15
    b = Bunch(hcat(P[:, 1], zeros(n), P[:, 2], zeros(n), P[:, 3], fill(u, n)); charge=1e-9)
    sc = SpaceCharge(; grid=(16, 16, 16))
    f = self_force(b, sc)
    polarize!(b, (0, 0, 1))
    o = propagate(b, Simulation(Beamline(), StepPlan(0.0, [dt], [0.0, 0.0]); spacecharge=sc))[1]
    e = f[:, 1:2] .* gamma^2                    # E - βcB = E/γ² across the motion
    by = u / gamma / C_LIGHT .* e[:, 1]
    # dsx/dt = -(q/m)·[(G + 1/γ)·By - (G + 1/(γ+1))·β·Ex/c]
    rate = (G + 1 / gamma) .* by .- (G + 1 / (gamma + 1)) * u / gamma / C_LIGHT .* e[:, 1]
    expected = -ELECTRON.charge * C_LIGHT^2 / ELECTRON.mass * dt .* rate
    @test o.spin[:, 1] ≈ expected rtol = 1e-4
    @test maximum(abs, expected) > 1e-9
end

@testset "wakefields and CSR" begin
    # A wake along the momentum turns no spin. One across it, as an electric field, turns the spin
    # by (G + 1/(γ+1))·β times the momentum it gives.
    n = 2000
    u = 1.5
    gamma = sqrt(1 + u^2)
    r = Xoshiro(4)
    b = Bunch(hcat(fill(1e-3, n), zeros(n), fill(-5e-4, n), zeros(n), 1e-3 .* randn(r, n), fill(u, n)); charge=1e-9, species=PROTON)
    polarize!(b, (0, 0, 1))
    along(w) = propagate(b, Simulation(Beamline(), uniform(100, 1e-9); wakes=[w]))[1]
    o = along(Wakefield(s -> 1e17 * exp(-s / 1e-3); zedge=0.05, length=0.1))
    @test maximum(abs.(o.X[:, 6] .- u)) > 1e-4 && o.spin == b.spin
    o = along(Wakefield(nothing, s -> 1e20 * s / 1e-3 * exp(-s / 1e-3); zedge=0.05, length=0.1))
    @test 1e-4 < maximum(abs, o.X[:, 2]) < 1e-2
    expected = (PROTON.anomaly + 1 / (gamma + 1)) * u / gamma .* o.X[:, [2, 4]]
    @test o.spin[:, 1:2] ≈ expected rtol = 1e-4

    # In a uniform magnetic field the spin gains the angle G·(q/m)·B·t on the momentum, at any
    # energy. CSR changes the energy, but that angle only in second order: it acts along the
    # path of the reference particle, from which it drives the bunch away.
    species, u, by = Species(ELECTRON.mass, -1.0, PROTON.anomaly), 3.0, 0.02
    radius = u * species.mass / C_LIGHT / by
    phi = 1e-3 / radius .* randn(r, n)
    b = Bunch(hcat(radius .* (1 .- cos.(phi)), u .* sin.(phi), zeros(n, 2), radius .* sin.(phi), u .* cos.(phi)); charge=2e-8, species)
    polarize!(b, b.X[:, [2, 4, 6]] ./ u)
    line = Beamline(:f => UniformField(; b=(0, by, 0)))
    plan = plan_steps(line, b; zstop=0.1, dz=5e-4)
    angle(o) = atan.(o.spin[:, 1], o.spin[:, 3]) .- atan.(o.X[:, 2], o.X[:, 6])
    free = propagate(b, Simulation(line, plan))[1]
    turn = -species.anomaly * species.charge * C_LIGHT^2 / species.mass * by * sum(plan.dts)
    @test turn > 2 && maximum(abs, rem2pi.(angle(free) .- turn, RoundNearest)) < 1e-4
    (change1, error1), (change2, error2) = map((2e-8, 1e-8)) do charge
        b.charge = charge
        o = propagate(b, Simulation(line, plan; csr=CSR()))[1]
        (maximum(abs, hypot.(o.X[:, 2], o.X[:, 6]) ./ u .- 1), maximum(abs, rem2pi.(angle(o) .- angle(free), RoundNearest)))
    end
    @test change1 > 1e-2 && error1 < 1e-4
    @test change1 / change2 ≈ 2 rtol = 0.01
    @test error1 / error2 ≈ 4 rtol = 0.02
end

@testset "bunches with spin" begin
    line = Beamline(:rf => RFField(AxisMap(z -> exp(-(z / 0.03)^2), -0.12, 0.12); scale=1e6, freq=400e6, phase=1.2, zedge=0.15),
                    :s => SolenoidField(; b0=0.05, length=0.05, radius=0.02, center=0.3); aperture=8e-3)
    b = gaussian_bunch(Xoshiro(1), 3000; charge=100e-12, ek=3e5, sigma_x=1e-3, sigma_z=1e-3, emit_x=5e-6)
    plan = plan_steps(line, b; zstop=0.6, dz=4e-3)
    sim = Simulation(line, plan; spacecharge=SpaceCharge(grid=(16, 16, 16)))
    @test b.spin === nothing && !haskey(beam_stats(b), :spin_x)
    @test_throws ArgumentError polarization(b)
    free = propagate(b, sim)[1]
    p = polarize!(copy(b), (0.3, 0.0, 0.8))
    @test b.spin === nothing && polarization(p) ≈ [0.3, 0.0, 0.8]
    screen = Screen(0.45)
    o, stats = propagate(p, sim; every=10, screens=[screen])
    # Spins do not change the orbit.
    @test o.X == free.X && o.alive == free.alive
    @test 0 < count(!, o.alive) < 300
    @test [stats[end].spin_x, stats[end].spin_y, stats[end].spin_z] == polarization(o)
    @test all(i -> norm(o.spin[i, :]) ≈ hypot(0.3, 0.8), 1:length(o))
    # The solenoid turns the spin about z, and off its axis tips it.
    @test abs(stats[end].spin_y) > 0.1 && 0 < 0.8 - abs(stats[end].spin_z) < 0.01
    # Behind the solenoid little turns: there are its tail and the self-field.
    crossed = .!isnan.(screen.spin[:, 1])
    @test crossed == .!isnan.(screen.data[:, 1]) && count(crossed) > 2700
    @test maximum(abs, (screen.spin .- o.spin)[crossed.&o.alive, :]) < 3e-3

    # Twice the vector is twice the result: the equation is linear.
    h = propagate(polarize!(copy(b), (0.15, 0.0, 0.4)), sim)[1]
    @test 2 .* h.spin ≈ o.spin rtol = 1e-13
    # Same bits for any number of threads, and in pieces.
    @test propagate(p, Simulation(line, plan; spacecharge=sim.spacecharge, threaded=false))[1].spin == o.spin
    c = p
    for piece in cut(sim, 0.2, 0.41)
        c = propagate(c, piece)[1]
    end
    @test c.spin == o.spin
    split = Screen(0.45)
    propagate(p, TimePad.Pipeline(cut(sim, 0.2, 0.41)); screens=[split])
    @test isequal(split.spin, screen.spin) && isequal(split.data, screen.data)

    # All this holds with wakefields and CSR, which turn the spins too.
    line = Beamline(:bend => SectorField(; by=0.0105, zedge=0.3, length=0.1, angle=0.5, fringe=0.01), :s => line[:s])
    plan = plan_steps(line, b; zstop=0.6, dz=4e-3)
    wakes = [Wakefield(structure_wake(; iris=2e-3, gap=2e-3, period=4e-3)...; zedge=0.05, length=0.2, origin=(5e-4, 0.0, 0.0))]
    all_ = (; spacecharge=sim.spacecharge, wakes, csr=CSR())
    sim = Simulation(line, plan; all_...)
    o = propagate(p, sim)[1]
    @test o.X == propagate(b, sim)[1].X
    @test maximum(abs, o.spin .- propagate(p, Simulation(line, plan; spacecharge=sim.spacecharge))[1].spin) > 1e-3
    @test all(i -> norm(o.spin[i, :]) ≈ hypot(0.3, 0.8), 1:length(o))
    @test propagate(p, Simulation(line, plan; all_..., threaded=false))[1].spin == o.spin
    @test foldl((c, piece) -> propagate(c, piece)[1], cut(sim, 0.2, 0.41); init=p).spin == o.spin

    # From a cathode: nothing turns before the emission.
    gun = Beamline(:gun => RFField(AxisMap(z -> 1 / (1 + exp((z - 0.05) / 0.004)), 0.0, 0.1); scale=-6e6, freq=0.0), :m => UniformField(; b=(0.0, 0.0, 0.01)))
    a = polarize!(cathode_bunch(Xoshiro(1), 500; charge=0.0, radius=1e-9, duration=200e-12, mte=1e-9, ek=0.3), (1, 0, 0))
    cathode = Cathode(cathode_beta(0.3))
    o = propagate(a, Simulation(gun, plan_steps(gun, a; zstop=0.05, dz=1e-3, cathode); cathode))[1]
    # Spins turn by (1 + G)·(q/m)·B·dt/γ while in flight. The first ones have flown for longer.
    first_, last_ = argmax(o.X[:, 5]), argmin(o.X[:, 5])
    @test o.spin[first_, 2] > o.spin[last_, 2] > 0
end

@testset "what is refused" begin
    b = gaussian_bunch(Xoshiro(1), 100; charge=0.0, ek=3e5, sigma_x=1e-3, sigma_z=1e-3, emit_x=1e-6)
    @test_throws ArgumentError polarize!(b, (1, 1, 0))
    @test_throws ArgumentError polarize!(b, (NaN, 0, 0))
    @test_throws DimensionMismatch polarize!(b, (1, 0))
    @test_throws DimensionMismatch polarize!(b, zeros(99, 3))
    @test polarize!(polarize!(b, (0, 0, 1)), nothing).spin === nothing
    @test Species(ELECTRON.mass, -1.0) == ELECTRON && Species(PROTON.mass, 1.0) == PROTON
    @test Species(ELECTRON.mass, 1.0).anomaly == ELECTRON.anomaly
    @test isnan(Species(1875.6e6, 1.0).anomaly)
    unknown = gaussian_bunch(Xoshiro(1), 100; charge=0.0, ek=3e8, sigma_x=1e-3, sigma_z=1e-3, emit_x=1e-6, species=Species(1875.6e6, 1.0))
    sim = Simulation(Beamline(), plan_steps(Beamline(), unknown; zstop=0.1))
    @test propagate(unknown, sim)[1].spin === nothing
    @test_throws ArgumentError propagate(polarize!(unknown, (0, 0, 1)), sim)
    data = section_data(sim, [polarize!(copy(unknown), nothing) for _ in 1:2])
    section = TimePad.SurrogateSection(Surrogate(data), sim)
    @test_throws ArgumentError propagate(unknown, section)
end
