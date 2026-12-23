using Test
include("helpers.jl")

# Output of IMPACT-T for the first two metres of a photoinjector: a 1.3 GHz gun with
# solenoid. How it was made: test/reference/README.md.
const DIR = joinpath(@__DIR__, "reference", "impactt")
const DECK = read_impactt(joinpath(DIR, "ImpactT.in"))
const START = read_impactt_particles(joinpath(DIR, "initial.txt"); charge=DECK.charge)
final(name) = read_impactt_particles(joinpath(DIR, name); charge=DECK.charge)
const PLAN = StepPlan(0.0, fill(DECK.dt, DECK.nsteps), zeros(DECK.nsteps + 1))

@testset "the deck" begin
    @test DECK.charge ≈ 1e-9
    @test DECK.species.charge == -1
    @test DECK.grid == (32, 32, 32)
    @test DECK.cathode.image && DECK.cathode.zimage == 0.016
    deck = read(joinpath(DIR, "ImpactT.in"), String)
    mktempdir() do dir
        write(joinpath(dir, "ImpactT.in"), deck * "\n0.1 1 1 4 1.0 0.0 0.0 0.0 0.0 0.0 0.0 /\n")
        for i in 1:3
            cp(joinpath(DIR, "rfdata$i"), joinpath(dir, "rfdata$i"))
        end
        @test_throws ArgumentError read_impactt(joinpath(dir, "ImpactT.in"))      # a dipole: refused, not skipped
    end
end

@testset "external fields, particle by particle" begin
    o = propagate(START, Simulation(DECK.line, PLAN; cathode=DECK.cathode))[1]
    ref = final("final_q0.txt")
    # IMPACT-T does not accelerate a particle during the step in which it leaves the
    # cathode; TimePad does. That shifts z and uz, by less than one step's worth.
    late = DECK.dt * C_LIGHT
    @test maximum(abs, o.X[:, 5] .- ref.X[:, 5]) < late
    @test maximum(abs, o.X[:, 1] .- ref.X[:, 1]) < 0.006 * rms_size(ref, 1)
    @test mean_kinetic_energy(o) ≈ mean_kinetic_energy(ref) rtol = 2e-3
end

@testset "with 1 nC and the image charge" begin
    o = propagate(START, Simulation(DECK.line, PLAN; spacecharge=SpaceCharge(; grid=DECK.grid, shape=:cic), cathode=DECK.cathode))[1]
    ref = final("final_q1.txt")
    for j in (1, 3, 5)
        @test rms_size(o, j) ≈ rms_size(ref, j) rtol = 0.025
    end
    for plane in (1, 2)
        @test rms_emittance(o, plane) ≈ rms_emittance(ref, plane) rtol = 0.09
    end
    @test mean_kinetic_energy(o) ≈ mean_kinetic_energy(ref) rtol = 2e-3
end
