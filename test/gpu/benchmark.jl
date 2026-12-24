# Time per step on the GPU and on the processor with all threads of this session.
using TimePad, Random, Printf

function benchmark(device; cases=((10^5, 32), (10^6, 32), (10^6, 64)), species=ELECTRON)
    @printf("%10s %6s %14s %20s %8s\n", "particles", "grid", "GPU [ms/step]", "$(Threads.nthreads()) threads [ms/step]", "ratio")
    for (n, g) in cases
        b = gaussian_bunch(Xoshiro(1), n; charge=100e-12, ek=5e6, sigma_x=5e-4, sigma_z=5e-4, emit_x=5e-7, species)
        line = Beamline(:q => QuadrupoleField(; gradient=0.3, zedge=0.0, length=0.1, fringe=0.01))
        # The difference of two lengths leaves out the transfer to the device and back.
        function per_step(device, k1, k2)
            sims = map(k -> Simulation(line, StepPlan(0.0, fill(5e-12, k), collect(range(0.0, 1e-3k, k + 1)));
                                       spacecharge=SpaceCharge(; grid=(g, g, g)), device), (k1, k2))
            workspace = TimePad._workspace(sims[1], n)
            propagate(b, sims[1]; workspace)
            t = map(s -> minimum(@elapsed(propagate(b, s; workspace)) for _ in 1:3), sims)
            return 1e3 * (t[2] - t[1]) / (k2 - k1)
        end
        gpu, cpu = per_step(device, 10, 60), per_step(nothing, 3, 13)
        @printf("%10d %4d³ %14.2f %20.2f %9.1f\n", n, g, gpu, cpu, cpu / gpu)
    end
end
isdefined(Main, :DEVICE) && benchmark(Main.DEVICE)
