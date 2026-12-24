# The device tests on the GPU of this machine, with a speed measurement:
#   julia --project=test/gpu -e 'using Pkg; Pkg.instantiate()'
#   julia --project=test/gpu -t auto test/gpu/runtests.jl
import CUDA, Metal
using Test

const DEVICE = CUDA.functional() ? CUDA.CUDABackend() : Metal.functional() ? Metal.MetalBackend() :
               error("neither CUDA nor Metal finds a usable GPU on this machine")
println("Testing on ", nameof(typeof(DEVICE)))
@testset "device" begin
    include("../verify_device.jl")
end
include("benchmark.jl")
