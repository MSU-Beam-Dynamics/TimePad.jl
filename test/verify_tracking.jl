using Test
include("helpers.jl")

const REF = [1e-3 2e-3 -5e-4 1e-3 0.0 1.2; -2e-3 1e-3 1e-3 -2e-3 1e-3 1.21; 0 0 0 0 -1e-3 1.19]
uniform_plan(t, n) = StepPlan(0.0, fill(t / n, n), collect(range(0, 1; length=n + 1)))
const KAPPA = -C_LIGHT / ELECTRON.mass

@testset "motion with known solutions" begin
    # Uniform E along z, from rest in x and y: u = u0 + κEt, z from the energy gained.
    E, t = -1e7, 1e-9
    b = Bunch([0 0 0 0 0 0.5]; charge=0.0)
    error_z(n) = begin
        o = propagate(b, Simulation(Beamline(:e => UniformField(; e=(0.0, 0.0, E))), uniform_plan(t, n)))[1]
        u = 0.5 + KAPPA * E * t
        @test o.X[1, 6] ≈ u rtol = 1e-12
        abs(o.X[1, 5] - (sqrt(1 + u^2) - sqrt(1.25)) * C_LIGHT / (KAPPA * E))
    end
    @test 3.9 < error_z(50) / error_z(100) < 4.1

    # Uniform B: the energy is conserved exactly, the period is 2πγ/(|κ|cB)
    # and the radius u/(|κ|B).
    B = 0.1
    b = Bunch([0 0.3 0 0 0 0.4]; charge=0.0)
    period = 2pi * sqrt(1.25) / (abs(KAPPA) * C_LIGHT * B)
    o = propagate(b, Simulation(Beamline(:b => UniformField(; b=(0.0, B, 0.0))), uniform_plan(period, 2000)))[1]
    @test o.X[1, 2]^2 + o.X[1, 6]^2 ≈ 0.25 rtol = 1e-13
    @test maximum(abs, o.X[1, [1, 5]]) < 1e-5 * 0.5 / (abs(KAPPA) * B)
    @test o.X[1, [2, 6]] ≈ [0.3, 0.4] rtol = 1e-5

    # Bend angle ∫B dl / (Bρ), also with soft edges. Electrons turn to -x for By > 0.
    u = 1.2
    bend = Beamline(:d => DipoleField(; by=0.005, zedge=0.1, length=0.1, fringe=0.005))
    b = Bunch([0 0 0 0 0 u]; charge=0.0)
    o = propagate(b, Simulation(bend, plan_steps(bend, b; zstop=0.3, dz=5e-4)))[1]
    @test o.X[1, 2] / u ≈ KAPPA * 0.005 * 0.1 / u * -1 rtol = 1e-3
end

@testset "steps into a field that begins ahead of the particle" begin
    # From rest, 1e-17 m before the field, where a step of dz would last for nanoseconds.
    E = -4e6
    b = Bunch([0 0 0 0 0 gamma_beta(0.4)]; charge=0.0)
    line = Beamline(:e => UniformField(; e=(0.0, 0.0, E), zmin=1e-17))
    o = propagate(b, Simulation(line, plan_steps(line, b; zstop=0.05, dz=1e-3)))[1]
    @test mean_kinetic_energy(o) ≈ 0.4 - E * o.X[1, 5] rtol = 1e-3
    @test o.X[1, 5] ≈ 0.05 rtol = 0.05
end

@testset "sector magnet against its transfer matrix" begin
    u, L, D = 1.2, 0.2, 0.1
    # Rays (x, x', y, y', δ) from D before the magnet to D behind it, in the axes of the turned path.
    function through(rays, angle, e1, e2, fringe)
        by = u * angle / (abs(KAPPA) * L)       # electrons: towards +x for By > 0
        line = Beamline(:b => SectorField(; by, zedge=D, length=L, angle, e1, e2, fringe))
        X = zeros(length(rays), 6)
        for (i, (x, xp, y, yp, d)) in enumerate(rays)
            p = u * (1 + d)
            pz = p / sqrt(1 + xp^2 + yp^2)
            X[i, :] = [x, xp * pz, y, yp * pz, 0, pz]
        end
        v = C_LIGHT * u / sqrt(1 + u^2)
        n = ceil(Int, (L + 2D) / (fringe / 12))
        o = propagate(Bunch(X; charge=0.0), Simulation(line, uniform_plan((L + 2D) / v, n)))[1].X
        s, c = sincos(angle)
        x0, z0 = L / angle * (1 - c), D + L / angle * s
        return map(axes(o, 1)) do i
            dx, dz = o[i, 1] - x0, o[i, 5] - z0
            px, pz = c * o[i, 2] - s * o[i, 6], s * o[i, 2] + c * o[i, 6]
            flight = (D - (s * dx + c * dz)) / pz
            [c * dx - s * dz + flight * px, px / pz, o[i, 3] + flight * o[i, 4], o[i, 4] / pz]
        end
    end
    drift(l) = [1 l 0 0 0; 0 1 0 0 0; 0 0 1 l 0; 0 0 0 1 0; 0 0 0 0 1]
    function edge(rho, e, fringe)
        psi = fringe / 2rho * (1 + sin(e)^2) / cos(e)       # ∫ g(1 - g) ds = fringe/2 for a tanh
        return [1 0 0 0 0; tan(e)/rho 1 0 0 0; 0 0 1 0 0; 0 0 -tan(e - psi)/rho 1 0; 0 0 0 0 1]
    end
    h = 1e-4
    for (angle, e1, e2) in ((0.5, 0.0, 0.0), (0.5, 0.25, 0.25), (0.5, 0.3, -0.2))
        rho = L / angle
        s, c = sincos(angle)
        body = [c rho*s 0 0 rho*(1-c); -s/rho c 0 0 s; 0 0 1 L 0; 0 0 0 1 0; 0 0 0 0 1]
        fringe = 2e-3
        exact = drift(D) * edge(rho, e2, fringe) * body * edge(rho, e1, fringe) * drift(D)
        # δ moves the ray away from the centre of the arc, which lies at +x.
        exact[1:2, 5] .*= -1
        rays = [[k == j ? sign * h : 0.0 for k in 1:5] for j in 1:5 for sign in (1, -1)]
        out = through(rays, angle, e1, e2, fringe)
        M = reduce(hcat, [(out[2j-1] .- out[2j]) ./ 2h for j in 1:5])
        @test maximum(abs, M .- exact[1:4, :]) < 1e-4
        # The mirrored magnet does the mirrored thing.
        mirrored = through([[-r[1], -r[2], r[3], r[4], r[5]] for r in rays], -angle, -e1, -e2, fringe)
        @test all(i -> maximum(abs, mirrored[i] .- [-1, -1, 1, 1] .* out[i]) < 1e-12, eachindex(out))
    end
    # The reference path follows the arc; fringes displace it by a length ∝ fringe².
    off(fringe) = abs(through([zeros(5)], 0.5, 0.0, 0.0, fringe)[1][1])
    @test off(4e-3) < 1e-5 && 3.5 < off(8e-3) / off(4e-3) < 4.5
end

@testset "a field map tracks like its element" begin
    sol = SolenoidField(; b0=0.05, length=0.1, radius=0.03, center=0.3)
    z = range(sol.zmin, sol.zmax; length=501)
    r = range(0, 0.012; length=25)
    f = [field_at(Beamline(:s => sol), ri, 0.0, zi, 0.0)[c] for c in (4, 6), ri in r, zi in z]
    map2 = FieldMap2D(r, z; br=f[1, :, :], bz=f[2, :, :])
    b = Bunch(REF; charge=0.0)
    go(el) = (l = Beamline(:s => el); propagate(b, Simulation(l, plan_steps(l, b; zstop=0.7)))[1].X)
    @test maximum(abs, go(sol) .- go(map2)) < 1e-6
end

@testset "maps" begin
    line = Beamline(:sol => SolenoidField(; b0=0.05, length=0.05, radius=0.02, center=0.6),
                    :rf => RFField(AxisMap(z -> exp(-(z / 0.03)^2), -0.15, 0.15); scale=2e6, freq=400e6, phase=1.0, zedge=1.2),
                    :q => QuadrupoleField(; gradient=0.02, zedge=1.6, length=0.1, fringe=0.01))
    r0 = [0, 0, 0, 0, 0, 1.2]
    dir = [1e-3, 1e-3, -1e-3, 5e-4, 1e-3, 1e-2]
    sim = Simulation(line, plan_steps(line, Bunch(r0'; charge=0.0); zstop=2.0, dz=4e-3))
    track1(v) = propagate(Bunch((r0 .+ v)'; charge=0.0), sim)[1].X[1, :]
    for order in 1:3
        m = taylor_map(sim, r0; order)
        @test track1(zeros(6)) ≈ m.ref_out rtol = 1e-12
        err(s) = maximum(abs, track1(s .* dir) .- m.ref_out .- m(SVector{6}(s .* dir)))
        @test err(0.5) / err(0.25) > 0.8 * 2^(order + 1)
    end
    # Symplectic to second order in the step, with and without self-field.
    b = gaussian_bunch(Xoshiro(1), 1000; charge=100e-12, ek=3e5, sigma_x=1e-3, sigma_z=1e-3, emit_x=1e-6)
    sizes = [rms_size(b, j) for j in 1:6]
    defects = map((4e-3, 2e-3)) do dz
        s = Simulation(line, plan_steps(line, b; zstop=2.6, dz); spacecharge=SpaceCharge())
        (symplectic_defect(linear_map(s, b).matrix, sizes), symplectic_defect(linear_part(taylor_map(s, r0)), sizes))
    end
    @test all(3.5 .< defects[1] ./ defects[2] .< 4.5)
    @test all(defects[2] .< 1e-2)
    @test_throws ArgumentError taylor_map(Simulation(line, sim.plan; cathode=Cathode(0.01)), r0)
end

@testset "linear_map is an envelope model" begin
    # A uniform ellipsoid has linear self-fields, so the moments must agree with tracking.
    P = ball(Xoshiro(2), 40000)
    X = hcat(2e-3P[:, 1], zeros(40000), 1.5e-3P[:, 2], zeros(40000), 2e-3P[:, 3], fill(1.2, 40000))
    b = Bunch(X; charge=100e-12)
    line = Beamline(:s => SolenoidField(; b0=0.03, length=0.05, radius=0.02, center=0.3))
    sim = Simulation(line, plan_steps(line, b; zstop=0.5, dz=4e-3); spacecharge=SpaceCharge())
    o = propagate(b, sim)[1]
    m = linear_map(sim, b).matrix
    sigma = [central_moment(b.X, b.alive, i, j) for i in 1:6, j in 1:6]
    out = m * sigma * m'
    @test sqrt(out[1, 1]) ≈ rms_size(o, 1) rtol = 0.02
    @test sqrt(out[3, 3]) ≈ rms_size(o, 3) rtol = 0.02
    @test sqrt(out[5, 5]) ≈ rms_size(o, 5) rtol = 0.02
    @test rms_size(o, 5) > 1.1 * rms_size(b, 5)         # the self-field matters here
end

@testset "driver" begin
    line = Beamline(:s => SolenoidField(; b0=0.05, length=0.05, radius=0.02, center=0.3); aperture=8e-3)
    b = gaussian_bunch(Xoshiro(1), 3000; charge=100e-12, ek=3e5, sigma_x=1e-3, sigma_z=1e-3, emit_x=5e-6)
    plan = plan_steps(line, b; zstop=0.6, dz=4e-3)
    sim = Simulation(line, plan; spacecharge=SpaceCharge(grid=(16, 16, 16)))
    screen = Screen(0.45)
    o, stats = propagate(b, sim; every=10, screens=[screen])
    @test 0 < count(!, o.alive) < 300                   # some are lost …
    @test all(i -> o.alive[i] || hypot(o.X[i, 1], o.X[i, 3]) > 8e-3, 1:length(o))
    @test stats[1].n == 3000 && stats[end].n == count(o.alive)
    @test stats[end].sigma_x == rms_size(o, 1)

    # Same bits for any number of threads, and for a simulation done in pieces.
    serial = Simulation(line, plan; spacecharge=sim.spacecharge, threaded=false)
    @test propagate(b, serial)[1].X == o.X
    c = b
    for piece in cut(sim, 0.2, 0.41)
        c = propagate(c, piece)[1]
    end
    @test c.X == o.X && c.alive == o.alive && c.t == o.t
    @test_throws ArgumentError propagate(c, sim)        # wrong starting time
    @test_throws ArgumentError cut(sim, 0.2, 0.2)

    # In free flight a screen agrees with to_plane, and from_plane undoes to_plane.
    free = Simulation(Beamline(), plan_steps(Beamline(), b; zstop=0.6))
    screen = Screen(0.45)
    o = propagate(b, free; screens=[screen])[1]
    g0 = sqrt(1 + gamma_beta(3e5)^2)
    Y = to_plane(o, 0.45; gamma0=g0, tref=o.t)
    @test screen.data[:, 1] ≈ Y[:, 1]
    @test screen.data[:, 5] ≈ o.t .- Y[:, 5] ./ C_LIGHT
    back = from_plane(Y, 0.45; gamma0=g0, tref=o.t, charge=o.charge)
    @test maximum(abs, back.X .- o.X) < 1e-12
end
