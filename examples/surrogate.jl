# Train a surrogate for the buncher and the second solenoid of the example injector and
# use it in place of that section. Run with several threads:
#
#     julia -t auto --project=examples examples/surrogate.jl
include("injector.jl")
using Enzyme, Printf, Statistics

const KNOBS = [:buncher => :scale, :buncher => :phase, :sol2 => :scale]
const SECTION = 0.40 => 1.20
const NOMINAL = [knob_values(INJECTOR, KNOBS); knob_values(INJECTOR, [:sol1 => :scale]); 300e-12]
const RANGE = [0.2e6, 0.3, 0.002, 0.0007, 100e-12]        # half widths: three knobs, sol1 [T], charge [C]

# Bunches as they arrive at the section, for random settings of everything upstream. The
# noise of the tracked field limits what can be learned, so do not save on particles here.
function arriving_bunches(sim, n; particles=8000, rng=Xoshiro(10))
    upstream = cut(sim, SECTION...)[1]
    upstream = Simulation(upstream.line, upstream.plan; upstream.spacecharge, upstream.cathode, threaded=false)
    settings = NOMINAL .+ RANGE .* (2 .* rand(rng, length(NOMINAL), n) .- 1)
    bunches = Vector{Bunch}(undef, n)
    Threads.@threads :dynamic for i in 1:n
        start = injector_bunch(particles; charge=settings[5, i], seed=100 + i)
        bunches[i] = propagate(start, with_knobs(upstream, [:sol1 => :scale], settings[4:4, i]))[1]
    end
    return bunches, settings[1:3, :]
end

function main(; n=96, epochs=600)
    sim = injector(5000)
    section = cut(sim, SECTION...)[2]
    t = @elapsed begin
        bunches, settings = arriving_bunches(sim, n)
        data = section_data(section, bunches; knobs=KNOBS, settings)
    end
    @printf("training data: %d bunches in %.1f s\n", n, t)

    surrogate = Surrogate(data)
    t = @elapsed history = train!(surrogate, data; epochs)
    @printf("training: %d parameters, %.1f s, validation loss %.2e (untrained %.2e)\n",
            length(surrogate.theta), t, minimum(history.validation), history.validation[1])

    # Bunches and settings that were never seen, neither in training nor in validation.
    bunches, settings = arriving_bunches(sim, 16; rng=Xoshiro(99))
    test = section_data(section, bunches; knobs=KNOBS, settings)
    untrained = Surrogate(data)
    println("rms relative error on 16 new bunches [%]:   σx     σy     σz     εx     εy     εz")
    for (name, s) in ("untrained (linear map with self-field)" => untrained, "surrogate" => surrogate)
        @printf("  %-40s %s\n", name, join([@sprintf("%6.2f", 100sqrt(mean(abs2, e))) for e in eachrow(surrogate_errors(s, test))], " "))
    end
    return sim, surrogate
end

sim, surrogate = main()

# The whole injector, tracked and with the surrogate in place of the section.
fast = replace_section(sim, SECTION, surrogate)
bunch = injector_bunch(5000)
settings = NOMINAL[1:3] .+ RANGE[1:3] .* [0.5, -0.4, 0.3]
show_stats(name, b) = (s = beam_stats(b); @printf("  %-10s σx %.4f mm  σz %.4f mm  εx %.3f µm  Ek %.3f keV\n", name, 1e3s.sigma_x, 1e3s.sigma_z, 1e6s.emit_x, s.ek / 1e3))
println("end of the injector, z = 1.4 m:")
show_stats("tracked", propagate(bunch, with_knobs(sim, KNOBS, settings))[1])
show_stats("pipeline", propagate(bunch, with_knobs(fast, KNOBS, settings))[1])

b1 = propagate(bunch, cut(sim, SECTION...)[1])[1]
best(f) = minimum(@elapsed(f()) for _ in 1:5)
t_track = best(() -> propagate(b1, cut(sim, SECTION...)[2]))
t_net = best(() -> propagate(b1, fast.sections[2]))
@printf("section alone: tracked %.1f ms, surrogate %.2f ms, %.0f times faster\n", 1e3t_track, 1e3t_net, t_track / t_net)

# Gradients pass through the surrogate as well.
loss(X, alive) = 1e6 * rms_emittance(X, alive, 1) + 1e3 * rms_size(X, alive, 5)
for (name, s) in ("tracked" => sim, "pipeline" => fast)
    r = value_and_gradient(loss, with_knobs(s, KNOBS, settings), bunch; knobs=KNOBS)
    @printf("  %-10s loss %.4f, gradient × range: %s\n", name, r.value, join([@sprintf("%+.4f", v) for v in r.knobs .* RANGE[1:3]], " "))
end
