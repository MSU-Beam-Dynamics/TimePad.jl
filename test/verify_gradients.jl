using Test, Enzyme
include("helpers.jl")

loss(X, alive) = 1e6 * rms_emittance(X, alive, 1) + 1e3 * rms_size(X, alive, 5)
value(sim, b) = (o = propagate(b, sim)[1]; loss(o.X, o.alive))
const STEPS = (1e-2, 1e-3, 1e-4, 1e-5)      # relative to the scales below

# All derivatives of `sim` against central differences.
function check(sim, b, knobs, scales; tol=1e-5, xtol=1e-4)
    r = value_and_gradient(loss, sim, b; knobs)
    @test r.value == value(sim, b)
    @test r.bunch.X == propagate(b, sim)[1].X
    foreach(i -> (@test knob_error(sim, b, knobs, scales, r, i, STEPS) < tol), eachindex(knobs))
    @test sim.spacecharge === nothing && sim.csr === nothing && isempty(sim.wakes) ? iszero(r.charge) : charge_error(sim, b, r, STEPS) < tol
    @test start_error(sim, b, r, randn(Xoshiro(7), size(b.X)) .* [rms_size(b, j) for j in 1:6]', STEPS ./ 10) < xtol
    return r
end
function knob_error(sim, b, knobs, scales, r, i, steps)
    v = knob_values(sim.line, knobs)
    f(h) = value(with_knobs(sim, knobs, v .+ h .* scales[i] .* (eachindex(v) .== i)), b)
    return best_difference(f, r.knobs[i] * scales[i], steps)
end
function charge_error(sim, b, r, steps)
    f(h) = (c = copy(b); c.charge *= 1 + h; value(sim, c))
    return best_difference(f, r.charge * b.charge, steps)
end
function start_error(sim, b, r, V, steps)
    f(h) = (c = copy(b); c.X .+= h .* V; value(sim, c))
    return best_difference(f, sum(r.X .* V), steps)
end

const RF = RFField(AxisMap(z -> exp(-(z / 0.03)^2), -0.12, 0.12); scale=1e6, freq=400e6, phase=1.2, zedge=0.15)
const SOL = SolenoidField(; b0=0.03, length=0.05, radius=0.02, center=0.3)

@testset "in flight" begin
    line = Beamline(:rf => RF, :sol => SOL, :quad => QuadrupoleField(; gradient=0.02, zedge=0.4, length=0.05, fringe=0.01),
                    :steer => DipoleField(; bx=1e-5, by=2e-5, zedge=0.45, length=0.05, fringe=0.01),
                    :tilted => Placed(SOL; origin=(1e-3, 0.0, 0.25), yaw=0.01))
    b = gaussian_bunch(Xoshiro(1), 600; charge=100e-12, ek=3e5, sigma_x=1e-3, sigma_z=1e-3, emit_x=1e-6, sigma_ek=300.0)
    plan = plan_steps(line, b; zstop=0.55, dz=1e-2)
    knobs = [:rf => :scale, :rf => :phase, :sol => :scale, :quad => :gradient, :steer => :by, :tilted => :yaw]
    scales = [1e5, 0.1, 3e-3, 1e-2, 1e-4, 0.01]
    grid = (12, 12, 12)
    check(Simulation(line, plan), b, knobs, scales)
    r = check(Simulation(line, plan; spacecharge=SpaceCharge(; grid)), b, knobs, scales)
    check(Simulation(line, plan; spacecharge=SpaceCharge(; grid, align=true)), b, knobs, scales)
    # Any field of any element comes with the same pass.
    @test r.line[:rf].scale == r.knobs[1]
    @test r.line[:quad].fringe != 0
end

@testset "sector magnet" begin
    # A solenoid 0.12 m behind the bend, on the turned axis.
    z = 0.1 + 0.1 / 0.5 * tan(0.25)
    sol = Placed(SolenoidField(; b0=0.03, length=0.05, radius=0.02, center=0.0); origin=(0.12sin(0.5), 0.0, z + 0.12cos(0.5)), yaw=0.5, rmax=0.015)
    line = Beamline(:bend => SectorField(; by=0.0105, zedge=0.1, length=0.1, angle=0.5, e1=0.1, e2=0.2, fringe=0.01), :sol => sol)
    b = gaussian_bunch(Xoshiro(1), 400; charge=50e-12, ek=3e5, sigma_x=1e-3, sigma_z=1e-3, emit_x=1e-6)
    sim = Simulation(line, plan_steps(line, b; zstop=0.3, dz=4e-3); spacecharge=SpaceCharge(; grid=(12, 12, 12), align=true))
    check(sim, b, [:bend => :by, :bend => :angle, :bend => :e1, :bend => :e2, :bend => :fringe], [1e-4, 1e-2, 1e-2, 1e-2, 1e-3])
end

@testset "spin" begin
    line = Beamline(:rf => RF, :sol => SOL, :steer => DipoleField(; bx=1e-3, by=2e-3, zedge=0.45, length=0.05, fringe=0.01))
    b = polarize!(gaussian_bunch(Xoshiro(1), 400; charge=100e-12, ek=3e5, sigma_x=1e-3, sigma_z=1e-3, emit_x=1e-6, sigma_ek=300.0), (0.6, 0.0, 0.7))
    b.X[:, 1] .+= 5e-4
    plan, spacecharge = plan_steps(line, b; zstop=0.55, dz=5e-3), SpaceCharge(; grid=(12, 12, 12))
    # The mean spin, its spread and the size of the bunch.
    spread(spin) = sum(j -> sum(i -> spin[i, j]^2, axes(spin, 1)) / size(spin, 1) - (sum(i -> spin[i, j], axes(spin, 1)) / size(spin, 1))^2, 1:3)
    loss(X, alive, spin) = (p = polarization(spin, alive); p[1] - 2p[2] + 3p[3]^2 + 10 * spread(spin) + 100 * rms_size(X, alive, 1))
    value(sim, b) = (o = propagate(b, sim)[1]; loss(o.X, o.alive, o.spin))
    knobs, scales = [:rf => :scale, :rf => :phase, :sol => :scale, :steer => :by], [1e5, 0.1, 3e-3, 1e-4]
    wakes = [Wakefield(structure_wake(; iris=2e-3, gap=2e-3, period=4e-3)...; zedge=0.05, length=0.2, cells=32)]
    @testset for sim in (Simulation(line, plan; spacecharge), Simulation(line, plan; spacecharge, wakes, csr=CSR(cells=32)))
        r = value_and_gradient(loss, sim, b; knobs)
        # The bunch has the same bits. The order in which `sum` adds up is left to the compiler.
        @test r.bunch.spin == propagate(b, sim)[1].spin && r.bunch.X == propagate(b, sim)[1].X
        @test r.value ≈ value(sim, b) rtol = 1e-14
        for i in eachindex(knobs)
            v = knob_values(line, knobs)
            f(h) = value(TimePad.with_knobs(sim, knobs, v .+ h .* scales[i] .* (eachindex(v) .== i)), b)
            @test best_difference(f, r.knobs[i] * scales[i], STEPS) < 1e-5
        end
        @test best_difference(h -> (c = copy(b); c.charge *= 1 + h; value(sim, c)), r.charge * b.charge, STEPS) < 1e-5
        V = randn(Xoshiro(7), size(b.X)) .* [rms_size(b, j) for j in 1:6]'
        @test best_difference(h -> (c = copy(b); c.X .+= h .* V; value(sim, c)), sum(r.X .* V), STEPS ./ 10) < 1e-4
        V = randn(Xoshiro(8), size(b.spin))
        @test best_difference(h -> (c = copy(b); c.spin .+= h .* V; value(sim, c)), sum(r.spin .* V), STEPS) < 1e-6
        # The same with few states in memory, and in pieces.
        for other in (value_and_gradient(loss, sim, b; knobs, memory=10^6), value_and_gradient(loss, TimePad.Pipeline(cut(sim, 0.3)), b; knobs))
            @test other.knobs ≈ r.knobs rtol = 1e-12
            @test other.spin ≈ r.spin rtol = 1e-12
        end
        # A loss of the coordinates does not see the spin.
        plain = value_and_gradient((X, alive) -> rms_size(X, alive, 1), sim, b; knobs)
        @test iszero(plain.spin) && plain.knobs == value_and_gradient((X, alive) -> rms_size(X, alive, 1), sim, polarize!(copy(b), nothing); knobs).knobs
    end
end

@testset "wakefields and CSR" begin
    line = Beamline(:rf => RF, :bend => SectorField(; by=0.0105, zedge=0.3, length=0.1, angle=0.5, fringe=0.01))
    b = gaussian_bunch(Xoshiro(1), 500; charge=200e-12, ek=3e5, sigma_x=1e-3, sigma_z=1e-3, emit_x=1e-6, sigma_ek=300.0)
    b.X[:, 1] .+= 5e-4
    plan = plan_steps(line, b; zstop=0.5, dz=5e-3)
    # Far stronger than in a real structure, so that the wakes dominate the change of the bunch.
    wakes = [Wakefield(structure_wake(; iris=2e-3, gap=2e-3, period=4e-3)...; zedge=0.05, length=0.2, cells=32),
             Wakefield(WakeTable([0.0, 5e-3, 0.1], [2e15, 1e14, 0.0]); zedge=0.1, length=0.1, cells=32)]
    knobs, scales = [:rf => :scale, :rf => :phase, :bend => :by], [1e5, 0.1, 1e-4]
    for (spacecharge, wakes, csr) in ((nothing, wakes, nothing), (nothing, Wakefield[], CSR(cells=32)), (SpaceCharge(; grid=(12, 12, 12)), wakes, CSR(cells=32)))
        sim = Simulation(line, plan; spacecharge, wakes, csr)
        @test value(sim, b) != value(Simulation(line, plan; spacecharge), b)
        check(sim, b, knobs, scales)
    end
end

@testset "field maps" begin
    z = range(SOL.zmin, SOL.zmax; length=101)
    r = range(0, 0.012; length=9)
    f = [field_at(Beamline(:s => SOL), ri, 0.0, zi, 0.0)[c] for c in (4, 6), ri in r, zi in z]
    x = range(-0.01, 0.01; length=11)
    f3 = [field_at(Beamline(:s => SOL), xi, yi, zi, 0.0)[c] for c in 4:6, xi in x, yi in x, zi in z]
    line = Beamline(:m2 => FieldMap2D(r, z; br=f[1, :, :], bz=f[2, :, :]), :m3 => FieldMap3D(x, x, z; b=f3, scale=0.5))
    b = gaussian_bunch(Xoshiro(1), 300; charge=50e-12, ek=3e5, sigma_x=1e-3, sigma_z=1e-3, emit_x=1e-6)
    sim = Simulation(line, plan_steps(line, b; zstop=0.5, dz=1e-2); spacecharge=SpaceCharge(; grid=(12, 12, 12)))
    check(sim, b, [:m2 => :scale, :m3 => :scale], [0.1, 0.1])
end

@testset "gun with cathode image" begin
    line = Beamline(:gun => RFField(AxisMap(z -> 1 / (1 + exp((z - 0.05) / 0.004)), 0.0, 0.1); scale=-6e6, freq=0.0), :sol => SOL; aperture=0.02)
    cathode = Cathode(cathode_beta(0.3))
    b = cathode_bunch(Xoshiro(1), 600; charge=50e-12, radius=2e-3, duration=50e-12, mte=0.3)
    plan = plan_steps(line, b; zstop=0.12, dz=5e-3, cathode, emission_steps=15)
    knobs, scales = [:gun => :scale, :sol => :scale], [1e5, 3e-3]
    for bins in (1, 3)
        sim = Simulation(line, plan; cathode, spacecharge=SpaceCharge(; grid=(12, 12, 12), bins))
        r = value_and_gradient(loss, sim, b; knobs)
        @test r.value == value(sim, b)
        # Settings change the bin of a particle now and then, so use small steps.
        foreach(i -> (@test knob_error(sim, b, knobs, scales, r, i, STEPS ./ 10) < 1e-4), 1:2)
        @test charge_error(sim, b, r, STEPS ./ 10) < 1e-4
        # Transverse start and emission time, each by itself.
        for (j, s) in ((1, 1e-4), (5, 1e-8))
            V = zeros(600, 6)
            V[:, j] .= s .* randn(Xoshiro(j), 600)
            @test start_error(sim, b, r, V, STEPS) < 1e-3
        end
        # Recomputing states instead of storing them changes nothing.
        low = value_and_gradient(loss, sim, b; knobs, memory=1e5)
        @test low.knobs == r.knobs && low.X == r.X && low.charge == r.charge
    end
end

@testset "lost particles" begin
    line = Beamline(:sol => SOL; aperture=3e-3)
    b = gaussian_bunch(Xoshiro(1), 500; charge=20e-12, ek=3e5, sigma_x=1e-3, sigma_z=1e-3, emit_x=1e-6)
    sim = Simulation(line, plan_steps(line, b; zstop=0.5, dz=1e-2); spacecharge=SpaceCharge(; grid=(12, 12, 12)))
    r = value_and_gradient(loss, sim, b; knobs=[:sol => :scale])
    lost = findall(!, r.bunch.alive)
    @test 5 < length(lost) < 250
    @test knob_error(sim, b, [:sol => :scale], [0.03], r, 1, STEPS ./ 100) < 1e-4
    # A lost particle still pushed on the others before; its own final position does not count.
    @test any(!iszero, r.X[lost, :])
end

@testset "a pipeline of tracked pieces" begin
    line = Beamline(:rf => RF, :sol => SOL)
    b = gaussian_bunch(Xoshiro(1), 300; charge=50e-12, ek=3e5, sigma_x=1e-3, sigma_z=1e-3, emit_x=1e-6)
    sim = Simulation(line, plan_steps(line, b; zstop=0.5, dz=1e-2); spacecharge=SpaceCharge(; grid=(12, 12, 12)))
    knobs = [:rf => :phase, :sol => :scale]
    whole, pieces = value_and_gradient(loss, sim, b; knobs), value_and_gradient(loss, Pipeline(cut(sim, 0.15, 0.3)), b; knobs)
    @test pieces.value == whole.value
    @test pieces.knobs ≈ whole.knobs rtol = 1e-12
    @test pieces.X ≈ whole.X rtol = 1e-12
    @test pieces.charge ≈ whole.charge rtol = 1e-12
end
