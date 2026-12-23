using Test
include("helpers.jl")

# A DC gap of 20 MV/m from a cathode.
const LINE = Beamline(:gap => UniformField(; e=(0.0, 0.0, -20e6)))
const BETA = cathode_beta(0.5)
source(n, charge) = cathode_bunch(Xoshiro(1), n; charge, radius=1e-3, duration=10e-12, mte=0.1, ek=0.5)
function run_gap(b, steps; image=true, sc=SpaceCharge(grid=(16, 16, 16)), t=40e-12)
    plan = StepPlan(0.0, fill(t / steps, steps), collect(range(0, 1; length=steps + 1)))
    return propagate(b, Simulation(LINE, plan; spacecharge=sc, cathode=Cathode(BETA; image)))[1]
end

@testset "single particles leave on time" begin
    # u = u0 + κE(t - t_emission), whatever the step
    b = source(500, 0.0)
    kappa = -C_LIGHT / ELECTRON.mass
    started = -b.X[:, 5] ./ (BETA * C_LIGHT)
    for steps in (7, 40)
        o = run_gap(b, steps; sc=nothing)
        @test all(o.X[:, 5] .> 0)
        @test o.X[:, 6] ≈ b.X[:, 6] .+ kappa .* -20e6 .* (40e-12 .- started) rtol = 1e-12
        @test o.X[:, 1] != b.X[:, 1]
    end
end

@testset "convergence with charge" begin
    b = source(2000, 100e-12)
    fine = run_gap(b, 1280)
    for j in (1, 5)
        error_(n) = abs(rms_size(run_gap(b, n), j) / rms_size(fine, j) - 1)
        @test error_(40) < 0.01         # ten steps of emission
        @test error_(160) < 0.4 * error_(40)
    end
    # The charge still in front of the cathode is not felt: nothing moves transversely before emission.
    early = run_gap(b, 4; t=1e-12)
    waiting = early.X[:, 5] .<= 0
    @test count(waiting) > 1500
    @test early.X[waiting, 1:4] == b.X[waiting, 1:4]
end

@testset "result is continuous in the emission time" begin
    # A particle that crosses just before or just after a step boundary. With charge a tiny
    # jump is left, since the edge of the space-charge box moves to the new particle.
    dt = 1e-12
    for (charge, jump) in ((0.0, 1e-9), (100e-12, 1e-6))
        out = map((-1e-9, 1e-9)) do eps
            b = source(300, charge)
            b.X[1, 5] = -BETA * C_LIGHT * 5dt * (1 + eps)
            run_gap(b, 40).X
        end
        @test maximum(abs, out[1] .- out[2]) < jump
    end
end
