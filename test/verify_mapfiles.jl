using Test
include("helpers.jl")

# A GDF file with the given arrays, after a text and a single number, as GPT's tools write it.
function write_gdf(path, arrays)
    open(path, "w") do io
        text(s) = [codeunits(s); zeros(UInt8, 16 - sizeof(s))]
        block(name, type, data) = write(io, text(name), htol(UInt32(type)), htol(UInt32(sizeof(data))), data)
        write(io, htol(TimePad._GDF_ID), htol(UInt32(0)), text("test"), text(""), zeros(UInt8, 8))
        block("remark", 0x401, Vector{UInt8}("a text"))
        block("n", 0x403, [3.0])
        foreach(((name, v),) -> block(name, 0x803, v), arrays)
    end
    return path
end

const SOL = SolenoidField(; b0=0.1, length=0.1, radius=0.03, center=0.0)
const RF = RFField(AxisMap(z -> exp(-(z / 0.03)^2), -0.15, 0.15); scale=1e6, freq=1.3e9)
sample(el, c, x, y, z, t=0.0) = field_at(Beamline(:a => el), x, y, z, t)[c]
same(a, b) = all(1:30) do i
    p = [0.005, 0.005, 0.1] .* (2 .* rand(Xoshiro(i), 3) .- 1)
    field_at(Beamline(:a => a), p..., 1e-10 * i) ≈ field_at(Beamline(:a => b), p..., 1e-10 * i)
end

@testset "GDF maps, points in any order" begin
    mktempdir() do dir
        r, z = range(0, 0.01; length=11), range(-0.15, 0.15; length=61)
        points = shuffle(Xoshiro(1), [(a, b) for a in r for b in z])
        # Coordinates as they come from a table with seven digits.
        R, Z = [round(p[1]; sigdigits=7) for p in points], [round(p[2]; sigdigits=7) for p in points]
        Br, Bz = [sample(SOL, 4, p[1], 0.0, p[2]) for p in points], [sample(SOL, 6, p[1], 0.0, p[2]) for p in points]
        file(arrays...) = write_gdf(joinpath(dir, "map.gdf"), arrays)
        good = ("R" => R, "Z" => Z, "Br" => Br, "Bz" => Bz)
        @test read_gdf(file(good...)) == Dict(good)
        direct = FieldMap2D(r, z; br=[sample(SOL, 4, a, 0.0, b) for a in r, b in z], bz=[sample(SOL, 6, a, 0.0, b) for a in r, b in z],
                            scale=0.7, zedge=0.02)
        @test same(FieldMap2D(file(good...); scale=0.7, zedge=0.02), direct)

        # Never a part of a file, nor a guess.
        @test_throws ArgumentError FieldMap2D(file(good..., "Bphi2" => Bz))                    # an unknown column
        @test_throws ArgumentError FieldMap2D(file("R" => R, "Z" => Z))                         # no field
        @test_throws ArgumentError FieldMap2D(file("r" => R, "Br" => Br))                       # no z
        @test_throws ArgumentError FieldMap2D(file((k => v[2:end] for (k, v) in good)...))      # a hole
        @test_throws ArgumentError FieldMap2D(file((k => [v[2]; v[2:end]] for (k, v) in good)...))       # a point twice
        @test_throws ArgumentError FieldMap2D(file("R" => R, "Z" => Z .^ 3, "Bz" => Bz))        # not uniform
        @test_throws ArgumentError FieldMap2D(file("R" => R, "Z" => Z, "Bz" => replace(Bz, Bz[7] => NaN)))
        @test_throws ArgumentError FieldMap2D(file(good...); freq=1e9)
        @test_throws ArgumentError read_gdf(file(good..., good...))                             # as in a file with groups
        whole = read(file(good...))
        cut_ = joinpath(dir, "cut.gdf")
        for n in (100, 10_000, length(whole) - 8)
            write(cut_, whole[1:n])
            @test_throws ArgumentError read_gdf(cut_)
        end
        write(cut_, zeros(UInt8, 100))
        @test_throws ArgumentError read_gdf(cut_)

        x, y, z = range(-0.006, 0.006; length=7), range(-0.008, 0.008; length=9), range(-0.15, 0.15; length=61)
        points = shuffle(Xoshiro(2), vec(collect(Iterators.product(x, y, z))))
        column(c) = [sample(SOL, c, p...) for p in points]
        cart = ("X" => first.(points), "Y" => getindex.(points, 2), "Z" => last.(points), "Bx" => column(4), "By" => column(5), "Bz" => column(6))
        direct = FieldMap3D(x, y, z; b=[sample(SOL, c, i, j, k) for c in 4:6, i in x, j in y, k in z], scale=0.7)
        @test same(FieldMap3D(file(cart...); scale=0.7), direct)
        @test_throws ArgumentError FieldMap3D(file(cart[1:5]...))
        @test_throws ArgumentError FieldMap2D(file(cart...))
    end
end

@testset "T7 maps" begin
    mktempdir() do dir
        path = joinpath(dir, "map.T7")
        line(v...) = join(v, "  ") * "\n"
        # Electrostatic: r and z in cm, r fastest, Er and Ez in V/cm.
        gap = RFField(AxisMap(z -> exp(-(z / 0.03)^2), -0.15, 0.15); scale=1e6, freq=0.0)
        r, z = range(0, 0.01; length=11), range(-0.15, 0.15; length=61)
        rows = [line(sample(gap, 1, a, 0.0, b) / 100, sample(gap, 3, a, 0.0, b) / 100) for a in r, b in z]
        write(path, line(0.0, 1.0, 10), line(-15.0, 15.0, 60), rows...)
        direct = FieldMap2D(r, z; er=[sample(gap, 1, a, 0.0, b) for a in r, b in z], ez=[sample(gap, 3, a, 0.0, b) for a in r, b in z], scale=2.0)
        @test same(FieldMap2D(path; scale=2.0), direct)
        @test read_t7(path).freq == 0
        @test_throws ArgumentError FieldMap2D(path; freq=1e9)
        write(path, line(0.0, 1.0, 10), line(-15.0, 15.0, 60), rows[2:end]...)
        @test_throws ArgumentError read_t7(path)
        write(path, "R Z\n1 2\n3 4\n5 6\n")
        @test_throws ArgumentError read_t7(path)

        # RF: z fastest, Ez Er |E| in MV/m and H in A/m, for which B is -μ0·H·sin.
        quarter = 0.25 / RF.freq
        ez, er = [sample(RF, 3, a, 0.0, b) for a in r, b in z], [sample(RF, 1, a, 0.0, b) for a in r, b in z]
        bphi = [sample(RF, 5, a, 0.0, b, quarter) for a in r, b in z]
        write(path, line(-15.0, 15.0, 60), line(1300.0), line(0.0, 1.0, 10),
              (line(ez[i, k] / 1e6, er[i, k] / 1e6, hypot(ez[i, k], er[i, k]) / 1e6, -bphi[i, k] / 4e-7pi) for i in eachindex(r) for k in eachindex(z))...)
        direct = FieldMap2D(r, z; ez, er, bphi, freq=1.3e9, phase=0.4)
        @test same(FieldMap2D(path; phase=0.4), direct)
        @test FieldMap2D(path).freq ≈ 1.3e9 && FieldMap2D(path; freq=1.301e9).freq == 1.301e9
    end
end
