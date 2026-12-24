# The device tests on the GPU of this machine, with a speed measurement:
#   julia --project=test/gpu -e 'using Pkg; Pkg.instantiate()'
#   julia --project=test/gpu -t auto test/gpu/runtests.jl
if Sys.isapple()
    import Metal as GPU
else
    import CUDA as GPU
end
using Test

GPU.functional() || error("$(nameof(GPU)) finds no usable GPU on this machine")
const DEVICE = Sys.isapple() ? GPU.MetalBackend() : GPU.CUDABackend()
println("Testing on ", nameof(typeof(DEVICE)))
@testset "device" begin
    include("../verify_device.jl")
end
include("benchmark.jl")
