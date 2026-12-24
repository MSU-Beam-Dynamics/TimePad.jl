# All tests, or only those named: julia --project=. test/runtests.jl fields tracking
# Every file also runs alone, so they can be run at the same time.
using Test

const FILES = ["fields", "mapfiles", "tracking", "spin", "spacecharge", "wakefields", "emission", "impactt", "preinjector", "gradients", "surrogate", "trackpad", "device"]
const CHOSEN = isempty(ARGS) ? FILES : ARGS

@testset "TimePad" begin
    for name in CHOSEN
        name in FILES || error("no test file verify_$name.jl")
        @testset "$name" begin
            isolated = Module(Symbol(:Verify_, name))
            Core.eval(isolated, :(include(path) = Base.include($isolated, path)))
            Base.include(isolated, joinpath(@__DIR__, "verify_$name.jl"))
        end
    end
end
