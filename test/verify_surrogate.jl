using Test, Enzyme
include("helpers.jl")
using TimePad: apply!, outside_domain

const LINE = Beamline(:sol => SolenoidField(; b0=0.035, length=0.05, radius=0.02, center=0.25),
                      :rf => RFField(AxisMap(z -> exp(-(z / 0.03)^2), -0.1, 0.1); scale=5e5, freq=400e6, phase=0.0, zedge=0.45))
const KNOBS = [:sol => :scale, :rf => :phase]
source(rng, charge; n=2000) = gaussian_bunch(rng, n; charge, ek=3e5, sigma_x=1e-3, sigma_z=1.5e-3, emit_x=1e-6)
const SIM = Simulation(LINE, plan_steps(LINE, source(Xoshiro(1), 0.0); zstop=0.8, dz=8e-3); spacecharge=SpaceCharge(; grid=(16, 16, 16)))
const SPAN = 0.1 => 0.6
const SECTION = cut(SIM, SPAN...)[2]

function make_data(rng, m)
    upstream = cut(SIM, SPAN...)[1]
    settings = [0.035, 0.0] .+ [2e-3, 0.3] .* (2 .* rand(rng, 2, m) .- 1)
    bunches = [propagate(source(Xoshiro(100 + i), 100e-12 * (0.8 + 0.4rand(rng))), upstream)[1] for i in 1:m]
    return section_data(SECTION, bunches; knobs=KNOBS, settings)
end
const DATA = make_data(Xoshiro(2), 24)
const S0 = Surrogate(DATA; width=12, depth=6, hidden=12)
const S1 = Surrogate(DATA; width=12, depth=6, hidden=12)
const HISTORY = train!(S1, DATA; epochs=300)
rms(e) = sqrt.(sum(abs2, e; dims=2)[:] ./ size(e, 2))

@testset "training" begin
    test = make_data(Xoshiro(3), 6)
    before, after = rms(surrogate_errors(S0, test)), rms(surrogate_errors(S1, test))
    @info "rms errors of (σx, σy, σz, εx, εy, εz)" untrained = string(round.(before; digits=4)) trained = string(round.(after; digits=4)) validation = string(round.(extrema(HISTORY.validation); digits=4))
    @test HISTORY.validation[1] > 2 * minimum(HISTORY.validation)
    @test length(HISTORY.held_out) == 5
    @test all(after[1:3] .< 0.03)
    @test all(after[4:6] .< 0.12)
    @test sum(after) < sum(before) / 2
    again = Surrogate(DATA; width=12, depth=6, hidden=12)
    train!(again, DATA; epochs=2)
    twin = Surrogate(DATA; width=12, depth=6, hidden=12)
    train!(twin, DATA; epochs=2)
    @test again.theta == twin.theta
end

@testset "untrained, it is the linear map" begin
    b = Bunch(DATA.inputs[1]; charge=DATA.charges[1], t=S0.t_in)
    sim = with_knobs(SECTION, KNOBS, DATA.settings[:, 1])
    m = linear_map(sim, b)
    out = apply!(S0, copy(b), sim)
    center = sum(b.X; dims=1) ./ length(b)
    @test out.X ≈ (m.matrix * (b.X .- center)')' .+ m.center' rtol = 1e-9
    @test out.t == S0.t_out
end

@testset "the trained map is symplectic about its linear part" begin
    # Jacobian of what the network adds, for one particle, the bunch held fixed.
    w = TimePad.prepare!(TimePad.Prepared(S1.net), S1, Bunch(DATA.inputs[1]; charge=DATA.charges[1], t=S1.t_in), SECTION)
    phi(v) = TimePad.shears(SVector{6}(v), S1.theta, w.coef, SVector{3}(w.weights), S1.net)
    v0 = [0.3, -0.5, 0.2, 0.7, -0.4, 0.1]
    e(j) = 1e-5 .* (1:6 .== j)
    D = reduce(hcat, [(phi(v0 .+ e(j)) .- phi(v0 .- e(j))) ./ 2e-5 for j in 1:6])
    @test maximum(abs, D - I) > 1e-3
    # In normalised coordinates the form carries the weights.
    J = zeros(6, 6)
    for p in 1:3
        J[2p-1, 2p], J[2p, 2p-1] = 1 / w.weights[p], -1 / w.weights[p]
    end
    @test maximum(abs, D' * J * D - J) < 1e-8 * maximum(abs, J)
end

const FAST = replace_section(SIM, SPAN, S1)
const BUNCH = source(Xoshiro(100), 100e-12)

@testset "in place of the section" begin
    @test length(FAST.sections) == 3
    full, fast = propagate(BUNCH, SIM)[1], propagate(BUNCH, FAST)[1]
    @test fast.t ≈ full.t
    for j in (1, 3, 5)
        @test rms_size(fast, j) ≈ rms_size(full, j) rtol = 0.03
    end
    @test fast.X != full.X
    # any particle number will do
    small = propagate(source(Xoshiro(5), 100e-12; n=300), FAST)[1]
    @test rms_size(small, 1) ≈ rms_size(full, 1) rtol = 0.15
end

@testset "outside the training data" begin
    far = with_knobs(FAST, KNOBS, [0.05, 0.0])
    exact = propagate(BUNCH, with_knobs(SIM, KNOBS, [0.05, 0.0]))[1]
    out = @test_logs (:warn, r"sol.scale") match_mode = :any propagate(BUNCH, far)[1]
    @test out.X == exact.X                              # falls back to tracking
    strict = replace_section(SIM, SPAN, S1; outside=:error)
    @test_throws DomainError propagate(BUNCH, with_knobs(strict, KNOBS, [0.05, 0.0]))
    b = propagate(source(Xoshiro(1), 300e-12), cut(SIM, SPAN...)[1])[1]
    @test "charge" in outside_domain(S1, b, SECTION)
    # Changes the surrogate cannot know about are refused.
    other = Simulation(Beamline(:sol => LINE[:sol], :rf => LINE[:rf], :new => QuadrupoleField(; gradient=0.01, zedge=0.3, length=0.05)), SIM.plan; SIM.spacecharge)
    @test_throws ArgumentError replace_section(other, SPAN, S1)
    @test_throws ArgumentError replace_section(with_knobs(SIM, [:rf => :scale], [6e5]), SPAN, S1)
    @test_throws ArgumentError replace_section(SIM, 0.1 => 0.7, S1)
    # What does not touch the beam in the section may change.
    away = Simulation(Beamline(:sol => LINE[:sol], :rf => LINE[:rf], :new => QuadrupoleField(; gradient=0.01, zedge=0.7, length=0.05)), SIM.plan; SIM.spacecharge)
    @test replace_section(away, SPAN, S1) isa Pipeline
    @test_throws ArgumentError apply!(S1, BUNCH, SECTION)       # wrong time
end

@testset "gradients through the surrogate" begin
    loss(X, alive) = 1e6 * rms_emittance(X, alive, 1) + 1e3 * rms_size(X, alive, 5)
    pipe = Pipeline([SurrogateSection(S1, SECTION; outside=:ignore), cut(SIM, SPAN...)[3]])
    b = Bunch(DATA.inputs[2][1:500, :]; charge=DATA.charges[2], t=S1.t_in)
    v = [0.0355, 0.1]
    value(p, b) = (o = propagate(b, p)[1]; loss(o.X, o.alive))
    r = value_and_gradient(loss, with_knobs(pipe, KNOBS, v), b; knobs=KNOBS)
    @test r.value == value(with_knobs(pipe, KNOBS, v), b)
    for (i, s) in ((1, 2e-3), (2, 0.3))
        at(h) = value(with_knobs(pipe, KNOBS, v .+ h .* s .* (1:2 .== i)), b)
        @test best_difference(at, r.knobs[i] * s, (1e-2, 1e-3, 1e-4, 1e-5)) < 1e-4
    end
    atq(h) = (c = copy(b); c.charge *= 1 + h; value(with_knobs(pipe, KNOBS, v), c))
    @test best_difference(atq, r.charge * b.charge, (1e-2, 1e-3, 1e-4, 1e-5)) < 1e-4
    V = randn(Xoshiro(3), size(b.X)) .* [rms_size(b, j) for j in 1:6]'
    atx(h) = (c = copy(b); c.X .+= h .* V; value(with_knobs(pipe, KNOBS, v), c))
    @test best_difference(atx, sum(r.X .* V), (1e-3, 1e-4, 1e-5, 1e-6)) < 1e-3
end
