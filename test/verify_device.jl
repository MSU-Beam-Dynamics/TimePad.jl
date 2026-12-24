# Tracking on a device against the processor and against exact solutions.
#
# By default the device is KernelAbstractions.CPU(), which runs the kernels of TimePadGPUExt
# on the processor, in both precisions, and needs no GPU. test/gpu/runtests.jl runs this file
# on a real one: it defines DEVICE before.
include("helpers.jl")
using Test, KernelAbstractions
using TimePad: Single, Twofold, _antiderivative

const BACKEND = isdefined(Main, :DEVICE) ? Main.DEVICE : KernelAbstractions.CPU()
const PRECISIONS = KernelAbstractions.supports_float64(BACKEND) ? (Float64, Float32) : (Float32,)
on(sim, T) = with_device(sim, BACKEND; precision=T)

# Largest difference of any coordinate, in units of its rms size.
function deviation(a::Bunch, b::Bunch)
    @test a.alive == b.alive
    @test a.t == b.t
    return maximum(maximum(abs.(a.X[a.alive, j] .- b.X[a.alive, j])) / rms_size(a, j) for j in 1:6)
end
tolerance(::Type{Float64}) = 1e-6
tolerance(::Type{Float32}) = 2e-4

@testset "numbers" begin
    rng = Xoshiro(1)
    x, y = exp.(6 .* randn(rng, 10^4)), randn(rng, 10^4)
    X, Y = Twofold.(x), Twofold.(y)
    x, y = Float64.(X), Float64.(Y)
    worst(f, a...) = maximum(abs.(Float64.(f) .- a[1]) ./ abs.(a[1]))
    @test worst(X .* Y, x .* y) < 1e-13
    @test worst(X ./ Y, x ./ y) < 1e-13
    @test worst(X .+ X .* 1e-9, x .+ x .* 1e-9) < 1e-13
    @test worst(sqrt.(X), sqrt.(x)) < 1e-13
    @test worst(atan.(Y), atan.(y)) < 1e-13
    @test maximum(abs.(Float64.(log.(X)) .- log.(x))) < 2e-13
    # The distance of two close positions is exact, however far away they are.
    @test Float64(Twofold(5.0 + 1e-9) - Twofold(5.0)) ≈ 1e-9 rtol = 1e-5
    # Literals do not change the type.
    for (T, v) in ((Single, Single(1.5)), (Twofold, Twofold(1.5)))
        @test all(r -> r isa T, (2.0 * v, v + 1, 0.5 - v, v^2, 1 / v, sqrt(v), pi * v, muladd(v, 2.0, 1)))
        @test v > 1 && v <= 1.5 && 2.0 > v
    end
    @test Single(1.5) * Twofold(2.0) isa Twofold
end

@testset "Green function in two words" begin
    # Mean of 1/r over cells from differences of the antiderivative, which cancel to one
    # part in 10^8 here.
    mean_(T, h, i, j, k) = Float64(sum((-1)^(a + b + c) * -_antiderivative(T((i + a - 0.5) * h[1]), T((j + b - 0.5) * h[2]), T((k + c - 0.5) * h[3]))
                                       for a in 0:1, b in 0:1, c in 0:1)) / prod(h)
    for h in ((1.0, 1.0, 1.0), (0.02, 0.02, 1.0), (1.0, 1.0, 0.02)), ijk in ((0, 0, 0), (1, 0, 0), (5, 3, 1), (63, 60, 50), (63, 0, 0))
        @test mean_(Twofold, h, ijk...) ≈ Float64(mean_(BigFloat, big.(h), ijk...)) rtol = 1e-5
    end
end

@testset "drift over many small steps" begin
    # Exact: every particle moves on a straight line. In plain Float32 the steps of 0.25 mm at
    # z = 5 m would be rounded to 0.5 µm, alike in every step.
    b = gaussian_bunch(Xoshiro(2), 500; charge=0.0, ek=3e5, sigma_x=1e-4, sigma_z=1e-4, emit_x=1e-8, sigma_ek=100.0, z=5.0)
    n, dt = 20_000, 1e-12
    sim = Simulation(Beamline(), StepPlan(0.0, fill(dt, n), collect(range(5.0, 10.0, n + 1))))
    exact = copy(b.X)
    for i in 1:500
        d = C_LIGHT * n * dt / sqrt(1 + b.X[i, 2]^2 + b.X[i, 4]^2 + b.X[i, 6]^2)
        exact[i, [1, 3, 5]] .+= b.X[i, [2, 4, 6]] .* d
    end
    for T in PRECISIONS
        o, _ = propagate(b, on(sim, T))
        @test o.X[:, [2, 4, 6]] == (T === Float64 ? b.X : Float64.(Twofold.(b.X)))[:, [2, 4, 6]]
        # The velocity has 7 digits in single precision, so 5 m of path have an error of 1 µm.
        @test maximum(abs.(o.X[:, 5] .- exact[:, 5])) < (T === Float64 ? 1e-9 : 1e-6)
        @test maximum(abs.(o.X[:, 1] .- exact[:, 1])) < (T === Float64 ? 1e-12 : 1e-9)
    end
end

@testset "weak field over many steps" begin
    # Kicks of 1e-7 on a momentum of 10, below the resolution of Float32: they must add up.
    # In Float64, two roundings per step of a momentum of 12 may leave 1.8e-8 of the sum.
    b = Bunch([0.0 0.0 0.0 0.0 0.0 10.0; 1e-3 0.0 0.0 0.0 0.0 12.0]; charge=0.0)
    n, dt, e = 5_000, 1e-12, 170.0
    sim = Simulation(Beamline(:e => UniformField(; e=(0.0, 0.0, e))), StepPlan(0.0, fill(dt, n), collect(range(0.0, 1.5, n + 1))))
    du = -C_LIGHT / ELECTRON.mass * e * n * dt
    for T in PRECISIONS
        o, _ = propagate(b, on(sim, T))
        @test o.X[:, 6] .- b.X[:, 6] ≈ [du, du] rtol = (T === Float64 ? 2e-8 : 1e-6)
    end
end

@testset "uniformly charged ball" begin
    r = 1e-3
    P = ball(Xoshiro(3), 100_000) .* r
    q = 1e-10
    b = Bunch(hcat(P[:, 1], zeros(100_000), P[:, 2], zeros(100_000), P[:, 3], zeros(100_000)); charge=q)
    exact = -q / (4pi * EPS0 * r^3) .* P
    inner = findall(i -> 0.3r < sqrt(sum(abs2, P[i, :])) < 0.8r, 1:100_000)
    for T in PRECISIONS
        sim = Simulation(Beamline(), StepPlan(0.0, [1e-15], [0.0, 0.0]); spacecharge=SpaceCharge(; grid=(32, 24, 40)))
        o, _ = propagate(b, on(sim, T))
        f = (o.X[:, [2, 4, 6]] .- b.X[:, [2, 4, 6]]) ./ (-C_LIGHT / ELECTRON.mass * 1e-15)
        @test sqrt(sum(abs2, f[inner, :] .- exact[inner, :]) / sum(abs2, exact[inner, :])) < 0.04
    end
end

env(z, len) = 0 < z < len ? sin(pi * z / len)^4 : 0.0
function every_element()
    r, z = range(0, 0.04, 13), range(0, 0.1, 41)
    x, y = range(-0.04, 0.04, 9), range(-0.03, 0.03, 9)
    profile = AxisMap(z -> (u = 20.0 * z - 1.0; f = 1.0 - u * u; f * f * f * f), 0.0, 0.1)
    return Beamline(
        :rf => RFField(profile; scale=5e6, freq=1.3e9, phase=0.4, zedge=0.1),
        :sol => SolenoidField(profile; scale=0.05, zedge=0.15),
        :quad => QuadrupoleField(; gradient=0.3, zedge=0.3, length=0.05, fringe=0.01),
        :steer => DipoleField(; bx=1e-3, by=2e-3, zedge=0.35, length=0.05, fringe=0.01),
        :uniform => UniformField(; e=(1e4, 0.0, 1e4), b=(0.0, 1e-4, 0.0)),
        :map2 => FieldMap2D(r, z; ez=[env(z, 0.1) for r in r, z in z], bphi=[1e-9r * env(z, 0.1) for r in r, z in z], scale=3e6, freq=1.3e9, zedge=0.4),
        :map3 => FieldMap3D(x, y, z; b=[c == 2 ? env(z, 0.1) : 0.0 for c in 1:3, x in x, y in y, z in z], scale=0.01, zedge=0.45),
        :tilted => Placed(SolenoidField(profile; scale=0.05); origin=(1e-3, 0.0, 0.5), yaw=0.05, pitch=0.02, rmax=0.2),
        :sector => SectorField(; by=-2e-2, zedge=0.6, length=0.1, angle=0.1, e1=0.05, e2=0.05, fringe=0.01))
end

@testset "all elements and coordinates along the way" begin
    b = gaussian_bunch(Xoshiro(4), 2000; charge=20e-12, ek=2e6, sigma_x=5e-4, sigma_z=8e-4, emit_x=1e-6)
    line = every_element()
    sim = Simulation(line, plan_steps(line, b; zstop=0.75, dz=4e-3); spacecharge=SpaceCharge(; grid=(16, 16, 16), align=true))
    screens = [Screen(0.33), Screen(0.6)]
    ref, stats = propagate(b, sim; every=70, screens)
    for T in PRECISIONS
        dscreens = [Screen(0.33), Screen(0.6)]
        o, dstats = propagate(b, on(sim, T); every=70, screens=dscreens)
        @test deviation(ref, o) < tolerance(T)
        @test length(stats) == length(dstats)
        @test all(isapprox(collect(s), collect(d); rtol=10tolerance(T)) for (s, d) in zip(stats, dstats))
        for (s, d) in zip(screens, dscreens)
            @test isnan.(s.data) == isnan.(d.data) && count(!isnan, s.data) == 12000
            for j in 1:6
                @test maximum(abs.(s.data[:, j] .- d.data[:, j])) < tolerance(T) * (maximum(s.data[:, j]) - minimum(s.data[:, j]))
            end
        end
    end
end

@testset "cathode, image charge, energy bins and losses" begin
    b = cathode_bunch(Xoshiro(5), 3000; charge=50e-12, radius=1e-3, duration=5e-12, mte=0.2, ek=0.5)
    b.alive[7] = false
    line = Beamline(:gun => RFField(AxisMap(z -> exp(-(z / 0.03)^2), 0.0, 0.15); scale=-40e6, freq=1.3e9, phase=0.3),
                    :sol => SolenoidField(; b0=0.1, length=0.05, radius=0.02, center=0.15); aperture=4e-3)
    cathode = Cathode(cathode_beta(0.5); zimage=0.02)
    plan = plan_steps(line, b; zstop=0.12, dz=4e-3, cathode)
    for (shape, bins) in ((:tsc, 3), (:cic, 1))
        sim = Simulation(line, plan; spacecharge=SpaceCharge(; grid=(16, 16, 32), shape, bins), cathode)
        ref, _ = propagate(b, sim)
        @test 30 < count(.!ref.alive) < 2000
        for T in PRECISIONS
            o, _ = propagate(b, on(sim, T))
            @test deviation(ref, o) < tolerance(T)
            # Lost particles stay where they were lost.
            @test o.X[.!ref.alive, 5] ≈ ref.X[.!ref.alive, 5] rtol = 1e-5
        end
    end
end

@testset "spin" begin
    b = gaussian_bunch(Xoshiro(11), 2000; charge=20e-12, ek=2e6, sigma_x=5e-4, sigma_z=8e-4, emit_x=1e-6)
    b.alive[5] = false
    polarize!(b, (0.6, 0.0, 0.8))
    line = every_element()
    sim = Simulation(line, plan_steps(line, b; zstop=0.75, dz=4e-3); spacecharge=SpaceCharge(; grid=(16, 16, 16), align=true))
    screen = Screen(0.33)
    ref, stats = propagate(b, sim; every=70, screens=[screen])
    @test norm(polarization(ref) - polarization(b)) > 0.1
    for T in PRECISIONS
        dscreen = Screen(0.33)
        o, dstats = propagate(b, on(sim, T); every=70, screens=[dscreen])
        tol = T === Float64 ? 1e-8 : 2e-5
        @test deviation(ref, o) < tolerance(T)
        @test maximum(abs, o.spin .- ref.spin) < tol
        @test all(i -> abs(norm(o.spin[i, :]) - 1) < (T === Float64 ? 1e-12 : 1e-5), 1:length(b))
        @test isnan.(dscreen.spin) == isnan.(screen.spin)
        @test maximum(abs, filter(!isnan, dscreen.spin .- screen.spin)) < tol
        @test all(abs(s.spin_z - d.spin_z) < tol for (s, d) in zip(stats, dstats))
        @test propagate(b, on(sim, T))[1].spin == o.spin
    end
end

@testset "wakefields and CSR" begin
    b = gaussian_bunch(Xoshiro(10), 3000; charge=200e-12, ek=2e6, sigma_x=5e-4, sigma_z=8e-4, emit_x=1e-6)
    b.X[:, 1] .+= 1e-3
    b.alive[11] = false
    p = polarize!(copy(b), (0.6, 0.0, 0.8))
    line = Beamline(:bend => SectorField(; by=2e-2, zedge=0.3, length=0.15, angle=0.4, fringe=0.01))
    functions = structure_wake(; iris=2e-3, gap=2e-3, period=4e-3)
    wakes = [Wakefield(functions...; zedge=0.05, length=0.15), Wakefield(functions...; zedge=0.0, length=0.2, cells=32, origin=(5e-4, 0.0, 0.1), yaw=0.02)]
    plan = plan_steps(line, b; zstop=0.6, dz=5e-3)
    for (spacecharge, wakes, csr) in ((nothing, wakes, nothing), (nothing, Wakefield[], CSR(cells=48)), (SpaceCharge(; grid=(16, 16, 16)), wakes, CSR()))
        sim = Simulation(line, plan; spacecharge, wakes, csr)
        ref, _ = propagate(b, sim)
        free, _ = propagate(b, Simulation(line, plan; spacecharge))
        @test maximum(abs.(ref.X[:, 6] .- free.X[:, 6])) > 1e-4
        # CSR alone turns the spins little, since it acts along the momentum.
        turned = propagate(p, sim)[1]
        @test maximum(abs, turned.spin .- propagate(p, Simulation(line, plan; spacecharge))[1].spin) > (isempty(wakes) ? 1e-5 : 2e-4)
        for T in PRECISIONS
            o, _ = propagate(b, on(sim, T))
            @test deviation(ref, o) < tolerance(T)
            # The change by the wakes itself, not only the bunch.
            @test maximum(abs.((o.X .- ref.X)[ref.alive, 6])) < 1e-2 * maximum(abs.((ref.X .- free.X)[ref.alive, 6]))
            # Spins turn in these fields, and change nothing in the orbit.
            s = propagate(p, on(sim, T))[1]
            @test s.X == o.X
            @test maximum(abs, s.spin .- turned.spin) < (T === Float64 ? 1e-8 : 2e-5)
            @test propagate(p, on(sim, T))[1].spin == s.spin
        end
    end
end

@testset "same bits in every run" begin
    b = gaussian_bunch(Xoshiro(6), 20_000; charge=100e-12, ek=1e6, sigma_x=5e-4, sigma_z=5e-4, emit_x=1e-6)
    line = every_element()
    sim = Simulation(line, StepPlan(0.0, fill(1e-11, 20), collect(range(0.0, 0.06, 21))); spacecharge=SpaceCharge(; bins=2))
    for T in PRECISIONS
        d = on(sim, T)
        workspace = TimePad._workspace(d, length(b))
        first_ = propagate(b, d; workspace)[1].X
        @test propagate(b, d; workspace)[1].X == first_
        # A bunch in another order puts the same charge on the grid.
        order = shuffle(Xoshiro(7), 1:length(b))
        o = propagate(Bunch(b.X[order, :]; b.charge), d)[1].X
        @test maximum(abs.(o .- first_[order, :])) < (T === Float64 ? 1e-12 : 1e-6)
    end
end

@testset "sections, settings and data" begin
    b = gaussian_bunch(Xoshiro(8), 1000; charge=20e-12, ek=2e6, sigma_x=5e-4, sigma_z=8e-4, emit_x=1e-6)
    line = every_element()
    sim = Simulation(line, plan_steps(line, b; zstop=0.5, dz=5e-3); spacecharge=SpaceCharge(; grid=(16, 16, 16)))
    d = on(sim, nothing)
    whole = propagate(b, d)[1]
    pieces = cut(d, 0.2)
    @test all(p -> p.device == d.device, pieces)
    # Between the pieces the coordinates pass through the processor.
    @test deviation(whole, propagate(b, TimePad.Pipeline(pieces))[1]) < 1e-12 + (Float64 in PRECISIONS ? 0.0 : tolerance(Float32))
    knobs = [:quad => :gradient, :rf => :phase]
    changed = TimePad.with_knobs(d, knobs, [0.5, 0.6])
    @test changed.device == d.device
    @test deviation(propagate(b, TimePad.with_knobs(sim, knobs, [0.5, 0.6]))[1], propagate(b, changed)[1]) < tolerance(Float32)
    settings = [0.2 0.4; 0.3 0.5]
    a = section_data(sim, [b, b]; knobs, settings)
    c = section_data(d, [b, b]; knobs, settings)
    @test all(isapprox(x, y; rtol=1e-5) for (x, y) in zip(a.outputs, c.outputs))
    @test TimePad.fingerprint(sim, knobs, (0.0, 0.5)) == TimePad.fingerprint(d, knobs, (0.0, 0.5))
    @test with_device(d, nothing).device === nothing
end

# An element of a user, with and without a type parameter.
struct Wiggle{T} <: FieldElement
    b::T
    k::T
end
struct RigidWiggle <: FieldElement
    b::Float64
    k::Float64
end
TimePad.zrange(::Union{Wiggle,RigidWiggle}) = (0.0, 1.0)
TimePad.emfield(el::Union{Wiggle,RigidWiggle}, x, y, z, c, s) = (o = zero(x); SVector(o, o, o, o, el.b * sin(el.k * z), o))

@testset "elements from outside, and what is refused" begin
    b = gaussian_bunch(Xoshiro(9), 200; charge=0.0, ek=2e6, sigma_x=5e-4, sigma_z=8e-4, emit_x=1e-6)
    make(el) = (line = Beamline(:w => el); Simulation(line, plan_steps(line, b; zstop=0.3, dz=5e-3)))
    ref = propagate(b, make(Wiggle(0.01, 50.0)))[1]
    for T in PRECISIONS
        @test deviation(ref, propagate(b, on(make(Wiggle(0.01, 50.0)), T))[1]) < tolerance(T)
    end
    @test_throws ArgumentError propagate(b, on(make(RigidWiggle(0.01, 50.0)), Float32))
    sim = make(Wiggle(0.01, 50.0))
    @test_throws ArgumentError with_device(sim, "gpu")
    @test_throws ArgumentError with_device(sim, BACKEND; precision=Float16)
    @test_throws ArgumentError with_device(sim, nothing; precision=Float32)
    Float64 in PRECISIONS || @test_throws ArgumentError with_device(sim, BACKEND; precision=Float64)
    narrow = Simulation(Beamline(; aperture=1e-9), sim.plan)
    @test_throws ErrorException propagate(b, on(narrow, nothing))
end
