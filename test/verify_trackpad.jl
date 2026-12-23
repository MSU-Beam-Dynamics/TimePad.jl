using Test, TrackPad       # both packages at once: no exported name clashes
include("helpers.jl")

const RAYS = [1e-3 2e-3 -5e-4 1e-3 1e-4 1e-3; -2e-3 1e-3 1e-3 -2e-3 -2e-4 -2e-3; 5e-4 0 5e-4 0 0 0; 0 0 0 0 0 0.0]

function both(el, beam; fringe=2e-3)
    lat = Lattice(AbstractElement[TrackPad.Drift(0.15; name=:D1), el, TrackPad.Drift(0.15; name=:D2)])
    L = 0.3 + el.L
    line = Beamline(lat, beam; fringe)
    b = from_plane(RAYS, 0.0; gamma0=beam.gamma, tref=0.0, charge=0.0, species=Species(beam))
    n = ceil(Int, 8L / fringe)
    v = beam.beta * C_LIGHT
    sim = Simulation(line, StepPlan(0.0, fill(L / v / n, n), collect(range(0, L; length=n + 1))))
    return to_plane(propagate(b, sim)[1], L; gamma0=beam.gamma, tref=L / v), track(lat, copy(RAYS), beam)
end

@testset "elements against TrackPad's own tracking" begin
    for beam in (Beam(kinetic=350e3), Beam(kinetic=2.5e6, mass=TrackPad.M_PROTON, charge=1.0))
        a, b = both(TrackPad.Drift(0.2; name=:D), beam)
        @test maximum(abs, a .- b) < 1e-11
        a, b = both(TrackPad.Quadrupole(0.1, 8.0; name=:Q), beam)
        @test maximum(abs, a .- b) < 5e-8
        # TrackPad 0.2 leaves the velocity slip of an off-energy particle out of z in its
        # solenoid and corrector, so z is compared for the on-energy rays only.
        for (el, tol) in ((TrackPad.Solenoid(0.2, 3.0; name=:S), 1e-5), (TrackPad.Corrector(0.1, 2e-3, -3e-3; name=:C), 5e-7))
            a, b = both(el, beam)
            @test maximum(abs, a[:, [1, 2, 3, 4, 6]] .- b[:, [1, 2, 3, 4, 6]]) < tol
            @test maximum(abs, a[3:4, 5] .- b[3:4, 5]) < tol
        end
    end
    # The hard edge is approached as the fringe shrinks.
    beam = Beam(kinetic=350e3)
    err(f) = ((a, b) = both(TrackPad.Quadrupole(0.1, 8.0; name=:Q), beam; fringe=f); maximum(abs, a[:, 1:4] .- b[:, 1:4]))
    @test err(8e-3) > 3err(4e-3)
end

@testset "what cannot be converted is refused" begin
    beam = Beam(kinetic=350e3)
    convert_(el) = Beamline(Lattice(AbstractElement[el]), beam; fringe=1e-3)
    @test_throws ArgumentError convert_(TrackPad.Sextupole(0.1, 1.0; name=:SX))
    @test_throws ArgumentError convert_(TrackPad.RFCavity(0.1, 1e5, 4e8; name=:RF))
    @test_throws ArgumentError convert_(TrackPad.SBend(0.1, 0.1; name=:B))
    @test_throws ArgumentError convert_(TrackPad.Quadrupole(0.1, 1.0; name=:Q, t1=[1e-3, 0, 0, 0, 0, 0]))
    @test_throws ArgumentError convert_(TrackPad.Quadrupole(0.1, 1.0; name=:Q, polynom_b=[0, 0, 1.0, 0]))
    @test_throws ArgumentError convert_(TrackPad.Corrector(0.0, 1e-3, 0.0; name=:C))
    lat = Lattice(AbstractElement[TrackPad.Quadrupole(0.1, 1.0; name=:Q), TrackPad.RFCavity(0.1, 1e5, 4e8; name=:RF), TrackPad.Quadrupole(0.1, 1.0; name=:Q)])
    cavity(z) = RFField(AxisMap(u -> exp(-(u / 0.02)^2), -0.05, 0.05); scale=1e6, freq=4e8, zedge=z + 0.05)
    line = Beamline(lat, beam; fringe=1e-3, fields=Dict(:RF => cavity), zstart=1.0)
    @test keys(line) == [:Q, :RF, :Q_2]
    @test line[:RF].zedge ≈ 1.15 && line[:Q_2].zedge ≈ 1.2
    @test_throws ArgumentError Beamline(lat, beam; fringe=1e-3, fields=Dict(:RF => cavity, :typo => cavity))
end
