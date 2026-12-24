# The EIC preinjector: field maps of GPT and PARMELA, PARMELA's results and the reference orbit
# of the GPT deck. The files are not part of TimePad. They are read from the directory
# `Preinjector` of the lattice repository, given by the environment variable
# TIMEPAD_PREINJECTOR; without it these tests are skipped.
using Test
include("helpers.jl")

const DIR = get(ENV, "TIMEPAD_PREINJECTOR", "")
const PARMELA = joinpath(DIR, "parmela")
const GPT = joinpath(DIR, "gpt", "GPT_input_12-14-2026")
isempty(DIR) || isdir(PARMELA) && isdir(GPT) || error("TIMEPAD_PREINJECTOR = $DIR has no parmela/ and gpt/GPT_input_12-14-2026/")

const N_REF = [0 0 0 0 0 gamma_beta(0.4)]       # a particle at rest on the cathode, but for 0.4 eV
at(z, y, s) = (k = searchsortedfirst(z, s); y[k-1] + (s - z[k-1]) / (z[k] - z[k-1]) * (y[k] - y[k-1]))

# PARMELA's table against the mean z of the bunch, after the emission.
function parmela_table()
    rows = Vector{Float64}[]
    for l in eachline(joinpath(PARMELA, "TIMESTEPEMITTANCE_rr18.tbl"))
        v = tryparse.(Float64, split(l))
        length(v) == 20 && all(!isnothing, v) || continue
        v[1] / 360 / 2856e6 > 480e-12 && push!(rows, v)
        v[2] > 160 && break
    end
    column(c, unit) = [unit * r[c] for r in rows]
    zref = column(2, 1e-2)
    return (; zref, z=zref .+ column(18, 1e-2), ex=column(6, 1e-6), ey=column(7, 1e-6), sx=column(9, 1e-3), sy=column(10, 1e-3),
            sz=column(11, 1e-3), ek=column(12, 1e6))
end

# A solenoid of PARMELA: a block of field, linear in r. Its edges are softened a little, with ∫B² kept.
struct BlockSolenoid <: FieldElement
    b0::Float64
    z1::Float64
    z2::Float64
    w::Float64
end
TimePad.zrange(el::BlockSolenoid) = (el.z1 - 12el.w, el.z2 + 12el.w)
function TimePad.emfield(el::BlockSolenoid, x, y, z, c, s)
    a, b = tanh((z - el.z1) / el.w), tanh((z - el.z2) / el.w)
    b0 = el.b0 / sqrt(1 - el.w / (el.z2 - el.z1))
    slope = 0.5 * (b^2 - a^2) / el.w
    o = zero(x)
    return SVector(o, o, o, -0.5x * slope * b0, -0.5y * slope * b0, 0.5 * (a - b) * b0)
end

function field_map_tests()
    @testset "every map can be read" begin
        for f in readdir(GPT; join=true)
            endswith(f, ".gdf") || continue
            columns = keys(read_gdf(f))
            el = "R" in columns ? FieldMap2D(f) : FieldMap3D(f)
            @test any(!iszero, field_at(Beamline(:a => el), 1e-3, 1e-3, sum(TimePad.zrange(el)) / 2, 0.0))
        end
        # RF maps: curl B = (dE/dt)/c² ties the magnetic column, its sign and its unit to the electric ones.
        for f in ("197M.T7", "1300M.T7", "1300MHz_3p0.T7")
            el = FieldMap2D(joinpath(PARMELA, f))
            line, w, h = Beamline(:a => el), 2pi * el.freq, 1e-3
            lo, hi = TimePad.zrange(el)
            r = 0.01
            z = range(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo); length=41)
            b(r, z) = field_at(line, r, 0.0, z, 0.25 / el.freq)[5]
            curl = [((r + h) * b(r + h, s) - (r - h) * b(r - h, s)) / 2h / r for s in z]
            ez = [field_at(line, r, 0.0, s, 0.0)[3] for s in z]
            @test curl ≈ -w / C_LIGHT^2 .* ez rtol = 1e-3
        end
    end
end

function gun_tests()
    @testset "gun: energy of PARMELA's reference particle" begin
        p = parmela_table()
        line = Beamline(:gun => FieldMap2D(joinpath(PARMELA, "GUN350_22.T7"); scale=0.914, zedge=-0.0744))
        b = Bunch(N_REF; charge=0.0)
        stats = propagate(b, Simulation(line, plan_steps(line, b; zstop=0.24, dz=1e-3, du=0.01)); every=1)[2]
        z, ek = [s.z for s in stats], [s.ek for s in stats]
        for s in (0.05, 0.07, 0.10, 0.15)
            @test at(z, ek, s) ≈ at(p.zref, p.ek, s) atol = 300     # of 320 keV
        end
    end
end

# PARMELA's own bunch at 20 cm, continued through its two solenoids with 1.7 nC.
function solenoid_tests()
    @testset "two solenoids with space charge, against PARMELA" begin
        p = parmela_table()
        deck = [parse(Float64, split(l)[5]) for l in eachline(joinpath(PARMELA, "rr18.inp")) if startswith(l, r"Solenoid 10 5 1 ")]
        line = Beamline(:s1 => BlockSolenoid(1e-4deck[1], 0.307, 0.407, 3e-3), :s2 => BlockSolenoid(1e-4deck[2], 0.917, 1.017, 3e-3))
        z0, u = 0.20, gamma_beta(at(p.zref, p.ek, 0.20))
        # A uniform cylinder with PARMELA's sizes, slopes and emittances.
        n = 20000
        rng = Xoshiro(1)
        slope(y) = (at(p.z, y, z0 + 4e-3) - at(p.z, y, z0 - 4e-3)) / 8e-3
        X = zeros(n, 6)
        normal() = (v = randn(rng, n); (v .- sum(v) / n) ./ sqrt(sum(abs2, v .- sum(v) / n) / n))
        r, phi = 2 .* sqrt.(shuffle(rng, ((1:n) .- 0.5) ./ n)), 2pi .* rand(rng, n)
        for (j, q, s, e) in ((1, r .* cos.(phi), p.sx, p.ex), (3, r .* sin.(phi), p.sy, p.ey))
            size = at(p.z, s, z0)
            X[:, j] = size .* q
            X[:, j+1] = u .* slope(s) .* q .+ at(p.z, e, z0) / size .* normal()
        end
        flat = sqrt(12) .* (((1:n) .- 0.5) ./ n .- 0.5)
        X[:, 5] = z0 .+ at(p.z, p.sz, z0) .* flat
        X[:, 6] = u .* (1 .+ (1 + u^2) .* slope(p.sz) .* flat)
        b = Bunch(X; charge=1.7e-9)
        sim = Simulation(line, plan_steps(line, b; zstop=1.25, dz=2e-3); spacecharge=SpaceCharge(; grid=(32, 32, 64)))
        stats = propagate(b, sim; every=2)[2]
        z = [s.z for s in stats]
        for s in (0.25, 0.5, 0.6, 0.7, 0.8, 1.08, 1.16)
            sx, sy, sz = (at(z, [getfield(t, f) for t in stats], s) for f in (:sigma_x, :sigma_y, :sigma_z))
            VERBOSE && println(s, "  ", 100 .* (sx / at(p.z, p.sx, s) - 1, sy / at(p.z, p.sy, s) - 1, sz / at(p.z, p.sz, s) - 1))
            @test sx ≈ at(p.z, p.sx, s) rtol = 0.02
            @test sy ≈ at(p.z, p.sy, s) rtol = 0.02
            @test sz ≈ at(p.z, p.sz, s) rtol = 0.005
        end
        # The test would notice: without the charge the bunch is much smaller at the end.
        free = propagate(b, Simulation(line, sim.plan))[1]
        @test rms_size(free, 1) < 0.7 * stats[end].sigma_x
    end
end

# The line of the deck `au4_sb2.in` with the settings of `original_30_3.bat`: a gun, two solenoids, a
# 16° sector magnet, and on the turned axis quadrupoles and two Wien filters, whose electric and
# magnetic fields of opposite effect come from separate maps.
function gpt_line(; efactor=1.0, fringe=2e-3)
    text = read(joinpath(GPT, "original_30_3.bat"), String)
    set = Dict(m[1] => parse(Float64, m[2]) for m in eachmatch(r"(\w+)=(-?[\d.]+)", text))
    file(name) = joinpath(GPT, name * ".gdf")
    angle, length_, cross = deg2rad(16), 0.200651, 1.347
    turned(el, s) = Placed(el; origin=(s * sin(angle), 0.0, cross + s * cos(angle)), yaw=angle, rmax=0.1)
    # The field of the deck, from its γ, β, c and e/m.
    by = 1.62622 * 0.788588 * 3e8 / (1.7588e11 * length_ / angle) - 1e-4 * set["deltaB"]
    quad(scale) = FieldMap3D(file("quad_2cm_41"); scale)
    electric = FieldMap3D(file("E_11_P11_222205"); scale=efactor * set["Efactor"])
    magnetic = FieldMap3D(file("m23_X0_3D"); scale=set["Bfactor"])
    return Beamline(:gun => FieldMap2D(file("18"); scale=set["gun_voltage"] / 350, zedge=-0.0745),
                    :sol1 => FieldMap2D(file("sol_ew"); scale=0.235, zedge=0.357), :sol2 => FieldMap2D(file("sol_ew"); scale=0.175, zedge=0.967),
                    :bend => SectorField(; by, zedge=cross - length_ / angle * tan(angle / 2), length=length_, angle, e1=angle / 4, e2=angle / 4, fringe),
                    :q1 => turned(quad(-set["q11"]), 0.36), :q2 => turned(quad(set["q12"]), 0.40),
                    :e1 => turned(electric, 0.835), :b1 => turned(magnetic, 0.835),
                    :q3 => turned(quad(set["q21"]), 1.27), :q4 => turned(quad(-set["q22"]), 1.31), :q5 => turned(quad(set["q21"]), 1.35),
                    :e2 => turned(electric, 1.785), :b2 => turned(magnetic, 1.785),
                    :steer => turned(UniformField(; b=(-1e-4 * set["rect_Bfield2"], 0.0, 0.0), zmin=-0.025, zmax=0.025), 2.125),
                    :q6 => turned(quad(set["qlast"]), 2.22), :sol3 => turned(FieldMap2D(file("SolFGFG_ew_cw"); scale=set["Solfactor_2"]), 2.31))
end
# The particle of the gun in the turned axes (x, x', y, y') at the distances s, all in field-free gaps.
function gpt_orbit(line, distances; dz=5e-4)
    angle = deg2rad(16)
    sn, cs = sincos(angle)
    b = Bunch(N_REF; charge=0.0)
    return map(distances) do s
        zstop = 1.347 + s * cs
        b = propagate(b, Simulation(line, plan_steps(line, b; zstop, dz, du=0.01)))[1]
        x, ux, y, uy, z, uz = b.X
        px, pz = cs * ux - sn * uz, sn * ux + cs * uz
        flight = (s - (sn * x + cs * (z - 1.347))) / pz
        [cs * x - sn * (z - 1.347) + flight * px, px / pz, y + flight * uy, uy / pz]
    end
end
function orbit_tests()
    @testset "reference orbit of the GPT deck" begin
        line = gpt_line()
        behind_bend, behind_all = gpt_orbit(line, (0.2, 2.6))
        VERBOSE && println(behind_bend, "\n", behind_all)
        # The designed orbit is the axis. It is not exactly the orbit of the maps: GPT's γ and c are rounded.
        @test abs(behind_bend[1]) < 0.1e-3 && abs(behind_bend[2]) < 0.3e-3       # of an angle of 279 mrad
        @test behind_bend[3] == behind_bend[4] == 0
        # The electric field of one Wien filter alone would turn the beam by more than a radian.
        @test abs(behind_all[1]) < 0.3e-3 && abs(behind_all[2]) < 0.3e-3
        @test abs(behind_all[3]) < 0.3e-3 && abs(behind_all[4]) < 0.5e-3
        # How sharp that is: 1% more electric field in both filters.
        off = gpt_orbit(gpt_line(; efactor=1.01), (2.6,))[1]
        VERBOSE && println(off)
        @test hypot(off[3], off[4]) > 1e-3
        # Converged in the step and in the assumed fringe of the bend, which the deck leaves hard-edged.
        finer = gpt_orbit(gpt_line(; fringe=1e-3), (0.2, 2.6); dz=2.5e-4)
        VERBOSE && println(finer)
        @test maximum(abs, finer[2] .- behind_all) < 3e-5
    end
end

# The Wien filters are there to turn the spin from the direction of motion to the vertical.
function spin_tests()
    @testset "spin in the Wien filters" begin
        line = gpt_line()
        G, angle = ELECTRON.anomaly, deg2rad(16)
        b = polarize!(Bunch(N_REF; charge=0.0), (0, 0, 1))
        turns, spins = Float64[], SVector{3,Float64}[]
        for s in (0.2, 1.3, 2.6)
            b = propagate(b, Simulation(line, plan_steps(line, b; zstop=1.347 + s * cos(angle), dz=5e-4, du=0.01)))[1]
            push!(spins, b.spin[1, :])
            push!(turns, acos(clamp(dot(spins[end], normalize(b.X[1, [2, 4, 6]])), -1, 1)))
        end
        VERBOSE && println(rad2deg.(turns))
        # Behind the bend: Gγ times its angle.
        gamma = sqrt(1 + sum(abs2, b.X[1, [2, 4, 6]]))
        @test turns[1] ≈ G * gamma * angle rtol = 0.02
        # Per filter, from the fields on its axis: (q/m)·∫[(G + 1/γ)·B - (G + 1/(γ+1))·βE/c] dt.
        integral(el) = (h = (TimePad.zrange(el)[2] - TimePad.zrange(el)[1]) / 5000;
                        h * sum(k -> field_at(Beamline(:a => el), 0.0, 0.0, TimePad.zrange(el)[1] + (k - 0.5) * h, 0.0), 1:5000))
        e, m = integral(line[:e1].element)[2], integral(line[:b1].element)[4]
        beta = sqrt(1 - 1 / gamma^2)
        filter = ((G + 1 / gamma) * C_LIGHT * abs(m) / beta - (G + 1 / (gamma + 1)) * abs(e)) / ELECTRON.mass
        @test rad2deg(filter) ≈ 45 atol = 0.5
        @test turns[2] ≈ filter atol = deg2rad(0.3)
        @test turns[3] ≈ 2filter atol = deg2rad(0.5)
        @test abs(spins[3][2]) > 0.9999
    end
end

const VERBOSE = haskey(ENV, "TIMEPAD_VERBOSE")
@testset "preinjector" begin
    if isempty(DIR)
        @info "TIMEPAD_PREINJECTOR is not set: the comparison with the EIC preinjector is skipped"
        @test_skip "preinjector"
    else
        field_map_tests()
        gun_tests()
        solenoid_tests()
        orbit_tests()
        spin_tests()
    end
end
