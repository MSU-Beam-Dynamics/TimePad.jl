using Test
include("helpers.jl")

# div and curl of E and B at a point by central differences, against curl E = -dB/dt and
# curl B = dE/dt / c². Returns the largest residual relative to `scale`.
function maxwell_residual(line, p, t; escale=Inf, bscale=Inf, h=1e-5)
    f(x, y, z, t) = field_at(line, x, y, z, t)
    d(j) = (e = ntuple(k -> k == j ? h : 0.0, 3); (f((p .+ e)..., t) - f((p .- e)..., t)) / 2h)
    dx, dy, dz = d(1), d(2), d(3)
    dt = 1e-14
    ft = (f(p..., t + dt) - f(p..., t - dt)) / 2dt
    divergence(o) = dx[o+1] + dy[o+2] + dz[o+3]
    curl(o) = (dy[o+3] - dz[o+2], dz[o+1] - dx[o+3], dx[o+2] - dy[o+1])
    faraday = maximum(abs, curl(0) .+ (ft[4], ft[5], ft[6]))
    ampere = maximum(abs, curl(3) .- (ft[1], ft[2], ft[3]) ./ C_LIGHT^2)
    return max(abs(divergence(0)) / escale, faraday / escale, abs(divergence(3)) / bscale, ampere / bscale)
end

@testset "axis profiles" begin
    m = AxisMap(z -> exp(-(z / 0.03)^2), -0.15, 0.15; n=1001)
    for z in (-0.0501, 0.00013, 0.0372)
        g = exp(-(z / 0.03)^2)
        u = z / 0.03
        exact = (g, -2u * g / 0.03, (4u^2 - 2) * g / 0.03^2, (12u - 8u^3) * g / 0.03^3)
        @test all(isapprox.(TimePad.axis_eval(m, z), exact; rtol=1e-6))
    end
    z = range(-0.15, 0.15; length=301)
    s = AxisMap(z, exp.(-(z ./ 0.03) .^ 2); harmonics=60)
    @test maximum(abs(axis_value(s, v) - axis_value(m, v)) for v in -0.149:0.0007:0.149) < 1e-6
    # a0/2 + a1 cos + b1 sin
    f = fourier_axis_map([2.0, 0.5, 0.25], 0.0, 0.2)
    @test axis_value(f, 0.03) ≈ 1 + 0.5cos(2pi * (0.03 - 0.1) / 0.2) + 0.25sin(2pi * (0.03 - 0.1) / 0.2) rtol = 1e-9
end

@testset "Maxwell's equations" begin
    rf = RFField(AxisMap(z -> exp(-(z / 0.03)^2), -0.15, 0.15); scale=1e6, freq=1.3e9, phase=0.4)
    sol = SolenoidField(; b0=0.1, length=0.1, radius=0.03, center=0.0)
    quad = QuadrupoleField(; gradient=2.0, zedge=-0.05, length=0.1, fringe=0.01)
    dip = DipoleField(; bx=0.02, by=0.05, zedge=-0.05, length=0.1, fringe=0.01)
    sector = SectorField(; by=0.05, zedge=-0.05, length=0.1, angle=0.6, e1=0.2, e2=-0.1, fringe=0.01)
    # The expansions stop at r³, so what is left out grows at least as r² relative to d/dz.
    for (el, scales) in ((rf, (; escale=1e6 / 0.03, bscale=1e6 / 0.03 / C_LIGHT)), (sol, (; bscale=0.1 / 0.03)),
                         (quad, (; bscale=2.0)), (dip, (; bscale=0.05 / 0.01)), (sector, (; bscale=0.05 / 0.01)))
        line = Beamline(:el => el)
        for z in (-0.053, 0.012, 0.047)
            near = maxwell_residual(line, (0.5e-3, -0.3e-3, z), 1e-10; scales...)
            far = maxwell_residual(line, (2e-3, -1.2e-3, z), 1e-10; scales...)
            @test near < 5e-4
            @test near < far / 8 + 1e-7
        end
    end
end

@testset "field maps against the expansions they were sampled from" begin
    rf = RFField(AxisMap(z -> exp(-(z / 0.03)^2), -0.15, 0.15); scale=1.0, freq=1.3e9)
    sol = SolenoidField(; b0=1.0, length=0.1, radius=0.03, center=0.0)
    rfline, solline = Beamline(:a => rf), Beamline(:a => sol)
    quarter = 0.25 / 1.3e9          # where sin = 1
    r = range(0, 0.01; length=21)
    z = range(-0.15, 0.15; length=301)
    at(line, c, t) = [field_at(line, ri, 0.0, zi, t)[c] for ri in r, zi in z]
    map_rf = FieldMap2D(r, z; ez=at(rfline, 3, 0.0), er=at(rfline, 1, 0.0), bphi=at(rfline, 5, quarter), scale=3e6, freq=1.3e9, phase=0.7, zedge=0.2)
    map_sol = FieldMap2D(r, z; bz=at(solline, 6, 0.0), br=at(solline, 4, 0.0), scale=0.2, zedge=0.2)
    x = range(-0.006, 0.006; length=25)
    cart(line, t) = [field_at(line, xi, yi, zi, t)[c] for c in 1:6, xi in x, yi in x, zi in z]
    e, b = cart(rfline, 0.0)[1:3, :, :, :], cart(rfline, quarter)[4:6, :, :, :]
    map3 = FieldMap3D(x, x, z; e, b, scale=3e6, freq=1.3e9, phase=0.7, zedge=0.2)
    map3s = FieldMap3D(x, x, z; b=cart(solline, 0.0)[4:6, :, :, :], scale=0.2, zedge=0.2)
    exact_rf = Beamline(:a => RFField(rf.map; scale=3e6, freq=1.3e9, phase=0.7, zedge=0.2))
    exact_sol = Beamline(:a => SolenoidField(sol.map; scale=0.2, zedge=0.2))
    rng = Xoshiro(1)
    for _ in 1:50
        p = (0.004 * (2rand(rng) - 1), 0.004 * (2rand(rng) - 1), 0.2 + 0.1 * (2rand(rng) - 1))
        t = 1e-9 * rand(rng)
        ref = field_at(exact_rf, p..., t)
        for m in (map_rf, map3)
            f = field_at(Beamline(:m => m), p..., t)
            @test maximum(abs, f[1:3] - ref[1:3]) < 1e-4 * 3e6
            @test maximum(abs, f[4:6] - ref[4:6]) < 1e-4 * 3e6 / C_LIGHT
        end
        ref = field_at(exact_sol, p..., t)
        for m in (map_sol, map3s)
            @test maximum(abs, field_at(Beamline(:m => m), p..., t) - ref) < 1e-4 * 0.2
        end
    end
    @test iszero(field_at(Beamline(:m => map3), 0.0, 0.0, 0.36, 0.0))
    @test iszero(field_at(Beamline(:m => map3), 0.007, 0.0, 0.2, 0.0))
    @test_throws ArgumentError FieldMap2D(range(0.001, 0.01; length=21), z; ez=zeros(21, 301))
    @test_throws DimensionMismatch FieldMap2D(r, z; ez=zeros(301, 21))
end

@testset "placement" begin
    quad(g; zedge=0.0) = QuadrupoleField(; gradient=g, zedge, length=0.1, fringe=0.01)
    p = (1e-3, 2e-3, 0.53)
    moved = Beamline(:q => Placed(quad(2.0); origin=(0.0, 0.0, 0.5)))
    @test field_at(moved, p..., 0.0) ≈ field_at(Beamline(:q => quad(2.0; zedge=0.5)), p..., 0.0)
    rolled = Beamline(:q => Placed(quad(2.0); origin=(0.0, 0.0, 0.5), roll=pi / 2))
    @test field_at(rolled, p..., 0.0) ≈ field_at(Beamline(:q => quad(-2.0; zedge=0.5)), p..., 0.0)
    # A yaw of 90° turns the element's z axis to x, and a uniform B along z with it.
    b = Beamline(:b => Placed(UniformField(; b=(0.0, 0.0, 1.0)); yaw=pi / 2))
    @test field_at(b, 0.1, 0.0, 0.0, 0.0) ≈ [0, 0, 0, 1, 0, 0]
    # The axis of a pitched element: a point on it sees the on-axis field.
    sol = SolenoidField(; b0=0.1, length=0.1, radius=0.03, center=0.0)
    tilt = Beamline(:s => Placed(sol; origin=(0.01, 0.0, 0.3), pitch=0.2, yaw=-0.3))
    axis = TimePad._placement(tilt[:s]) * SVector(0, 0, 1.0)
    f = field_at(tilt, (SVector(0.01, 0, 0.3) + 0.02axis)..., 0.0)
    @test f[4:6] ≈ field_at(Beamline(:s => sol), 0.0, 0.0, 0.02, 0.0)[6] * axis
end

@testset "sector magnet" begin
    # With both faces normal to the chord it is a straight dipole, turned by half the angle.
    for angle in (0.7, -0.4, 0.0)
        sector = SectorField(; by=0.05, zedge=0.2, length=0.15, angle, e1=angle / 2, e2=angle / 2, fringe=0.008)
        chord = iszero(angle) ? 0.15 : 0.15 * sin(angle / 2) / (angle / 2)
        dipole = Placed(DipoleField(; by=0.05, zedge=0.0, length=chord, fringe=0.008); origin=(0.0, 0.0, 0.2), yaw=angle / 2)
        for p in ((3e-3, 2e-3, 0.19), (-8e-3, -4e-3, 0.205), (0.02, 1e-3, 0.28), (0.03, 3e-3, 0.345))
            @test maximum(abs, field_at(Beamline(:a => sector), p..., 0.0) - field_at(Beamline(:a => dipole), p..., 0.0)) < 1e-10
        end
    end
    # Nothing before the entrance face, also for a bend beyond 90°, nor behind the exit face.
    line = Beamline(:b => SectorField(; by=0.05, zedge=0.0, length=2.0, angle=2.0))
    @test iszero(field_at(line, 0.0, 0.0, -0.01, 0.0)) && iszero(field_at(line, 0.0, 0.0, -3.0, 0.0))
    @test field_at(line, 1 - cos(1.0), 0.0, sin(1.0), 0.0) == [0, 0, 0, 0, 0.05, 0]
    @test iszero(field_at(line, 1 - cos(2.0) + 0.01sin(2.0), 0.0, sin(2.0) + 0.01cos(2.0), 0.0))
    @test_throws ArgumentError SectorField(; by=0.05, zedge=0.0, length=2.0, angle=3.2)
    @test_throws ArgumentError SectorField(; by=0.05, zedge=0.0, length=0.0, angle=0.2)
end

@testset "beamline and knobs" begin
    rf = RFField(AxisMap(z -> one(z), 0.0, 0.1); scale=1e6, freq=1e9)
    line = Beamline(:gun => rf, :q => QuadrupoleField(; gradient=1.0, zedge=0.2, length=0.1); aperture=0.02)
    knobs = [:gun => :phase, :q => :gradient]
    new = with_knobs(line, knobs, [0.3, 2.0])
    @test knob_values(new, knobs) == [0.3, 2.0]
    @test knob_values(line, knobs) == [0.0, 1.0]
    @test_throws ArgumentError with_knobs(line, [:gun => :zedge], [0.1])
    @test_throws ArgumentError with_knobs(line, [:gun => :map], [0.1])
    @test_throws KeyError with_knobs(line, [:gnu => :phase], [0.1])
    @test_throws DimensionMismatch with_knobs(line, knobs, [0.1])
    @test_throws ArgumentError Beamline(:a => rf, :a => rf)
end
