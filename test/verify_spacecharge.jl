using Test
include("helpers.jl")

const Q = 100e-12
const N = 100_000
const POINTS = ball(Xoshiro(3), N)
coulomb(q) = -q / (4pi * EPS0)                          # electrons
relative_rms(a, b) = sqrt(sum(abs2, a .- b) / sum(abs2, b))
beam(P, uz) = Bunch(hcat(P[:, 1], zeros(N), P[:, 2], zeros(N), P[:, 3], fill(uz, N)); charge=Q)

@testset "uniform sphere in its rest frame" begin
    R = 1e-3
    exact = coulomb(Q) / R^3 .* (R .* POINTS)
    for shape in (:cic, :tsc), uz in (0.0, 1.2)
        gamma = sqrt(1 + uz^2)
        P = R .* POINTS .* [1 1 1/gamma]
        f = self_force(beam(P, uz), SpaceCharge(; shape))
        # Force in the laboratory: E'/γ across and E' along the direction of motion.
        @test relative_rms(f, exact .* [1/gamma 1/gamma 1]) < 0.04
        @test all(abs.(sum(f; dims=1)) .< 1e-3 .* sum(abs, f; dims=1))      # no net force
    end
    f = self_force(beam(R .* POINTS, 0.0), SpaceCharge(; align=true))       # no direction to align to
    @test relative_rms(f, exact) < 0.04
end

@testset "Gaussian bunch" begin
    s = 1e-3
    P = s .* clamp.(randn(Xoshiro(4), N, 3), -5, 5)
    r = sqrt.(sum(abs2, P; dims=2)) ./ s
    # Q(<r) of a Gaussian; erf from its integral
    erf_(x) = (h = x / 200; 2 / sqrt(pi) * h * (sum(k -> (isodd(k) ? 4 : 2) * exp(-(k * h)^2), 1:199) + 1 + exp(-x^2)) / 3)
    enclosed = erf_.(r ./ sqrt(2)) .- sqrt(2 / pi) .* r .* exp.(-r .^ 2 ./ 2)
    exact = coulomb(Q) .* enclosed ./ (r .* s) .^ 3 .* P
    f = self_force(beam(P, 1e-6), SpaceCharge(grid=(48, 48, 48)))
    @test relative_rms(f, exact) < 0.05
end

@testset "very flat bunch" begin
    # Like a bunch just off a cathode: a uniformly charged disc, E = σ/2ε0 next to it.
    R, d = 2e-3, 2e-7
    P = POINTS .* [0 0 d/2]
    rng = Xoshiro(5)
    for i in 1:N
        rho, phi = R * sqrt(rand(rng)), 2pi * rand(rng)
        P[i, 1], P[i, 2] = rho * cos(phi), rho * sin(phi)
        P[i, 3] = d * (rand(rng) - 0.5)
    end
    f = self_force(beam(P, 1e-6), SpaceCharge())
    core = [i for i in 1:N if hypot(P[i, 1], P[i, 2]) < 0.5R && abs(P[i, 3]) > 0.3d]
    slope = sum(f[i, 3] * P[i, 3] for i in core) / sum(P[i, 3]^2 for i in core)
    @test slope ≈ -Q / (pi * R^2) / EPS0 / d rtol = 0.03
end

@testset "cathode image" begin
    # A small sphere far from the plane sees a point charge -Q at the mirror position.
    R, d = 2e-4, 2e-3
    P = R .* POINTS .+ [0 0 d]
    b = beam(P, 1e-6)
    with_, without = (self_force(b, SpaceCharge(); cathode=Cathode(1e-6; image)) for image in (true, false))
    @test sum(with_ .- without; dims=1)[3] / N ≈ -coulomb(Q) / (2d)^2 rtol = 0.01
    # On the plane itself the field is normal: a flat bunch touching it feels little transverse force.
    P = 1e-3 .* POINTS .* [1 1 0.01] .+ [0 0 1.001e-5]
    b = beam(P, 1e-6)
    with_, without = (self_force(b, SpaceCharge(); cathode=Cathode(1e-6; image)) for image in (true, false))
    @test sum(abs2, with_[:, 1]) < 0.01 * sum(abs2, without[:, 1])
    @test_throws ArgumentError Simulation(Beamline(), StepPlan(0.0, [1e-12], [0.0, 0.0]); cathode=Cathode(0.01), spacecharge=SpaceCharge(align=true))
end

@testset "bins and direction" begin
    P = 1e-3 .* POINTS .* [1 1.2 0.6]
    b = beam(P, 1.2)
    b.X[:, 6] .+= 1e-9 .* randn(Xoshiro(6), N)
    one_ = self_force(b, SpaceCharge())
    @test relative_rms(self_force(b, SpaceCharge(bins=4)), one_) < 0.01
    @test relative_rms(self_force(b, SpaceCharge(align=true)), one_) < 1e-6
    # The whole bunch turned about y: the force turns with it.
    s, c = sincos(0.6)
    R = [c 0 s; 0 1 0; -s 0 c]
    turned = copy(b)
    turned.X[:, [1, 3, 5]] .= b.X[:, [1, 3, 5]] * R'
    turned.X[:, [2, 4, 6]] .= b.X[:, [2, 4, 6]] * R'
    @test relative_rms(self_force(turned, SpaceCharge(align=true)) * R, one_) < 0.01
    @test relative_rms(self_force(turned, SpaceCharge()) * R, one_) > 0.05     # so align is needed
end

@testset "convolution" begin
    # Exact, and with the same bits for any number of threads and in every plan.
    for n in ((16, 24, 20), (64, 64, 128), (128, 128, 128))
        a, b = randn(Xoshiro(1), n), randn(Xoshiro(2), n)
        a[2:end, :, :] .= 0
        a[:, 2:end, :] .= 0
        a[:, :, 4:end] .= 0
        exact = sum(a[1, 1, k] .* circshift(b, (0, 0, k - 1)) for k in 1:3)
        results = [(o = zeros(n); TimePad.convolve!(o, a, b, TimePad.ConvolutionPlan(n, threads)); o) for threads in (1, 4, 3, 1)]
        @test results[1] ≈ exact rtol = 1e-14
        @test all(==(results[1]), results)
    end
end
