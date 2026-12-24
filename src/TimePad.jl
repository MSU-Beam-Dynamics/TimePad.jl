"""
    TimePad

Differentiable time-domain tracking of low-energy beams with three-dimensional space
charge, the companion of TrackPad.jl for injectors: DC and RF guns, bunchers, solenoids
and field maps, where time and not `s` is the natural independent variable.

- [`Bunch`](@ref), [`Beamline`](@ref), [`Simulation`](@ref), [`propagate`](@ref): tracking.
- [`SpaceCharge`](@ref), [`Wakefield`](@ref), [`CSR`](@ref): forces of the bunch on itself.
- [`value_and_gradient`](@ref) (`using Enzyme`): exact gradients of any function of the
  final bunch with respect to all settings, the bunch charge and the initial particles.
- [`taylor_map`](@ref): Taylor maps of the external fields, by PolySeries.
- [`with_device`](@ref) (`using Metal` or `using CUDA`): tracking on a GPU.
- [`Surrogate`](@ref), [`train!`](@ref), [`replace_section`](@ref): learn a section and use
  the network in its place.
"""
module TimePad

using FFTW
using LinearAlgebra
using PolySeries
using Random
using StaticArrays

include("numbers.jl")
include("bunch.jl")
include("axismap.jl")
include("elements.jl")
include("mapfiles.jl")
include("spacecharge.jl")
include("wakefields.jl")
include("simulation.jl")
include("taylormap.jl")
include("linearmap.jl")
include("impactt.jl")
include("surrogate.jl")

"""
    value_and_gradient(loss, sim, bunch; knobs=[], memory=2^30) -> NamedTuple

`sim` is a [`Simulation`](@ref) or a [`Pipeline`](@ref).

`loss(X, alive)` of the bunch after `sim`, with its gradient. Needs `using Enzyme`. If the
bunch has spins and `loss` a method for it, `loss(X, alive, spin)` is called instead.

`X` is the final `N×6` coordinate matrix and `loss` returns a `Float64`; the moment
functions ([`rms_emittance`](@ref), [`rms_size`](@ref), …) can be used in it. The result
holds

- `value`, and `bunch`, the final bunch;
- `knobs`: derivative with respect to each entry of `knobs`, e.g. `[:gun => :phase]`;
- `line`: a [`Beamline`](@ref) whose element fields are the derivatives with respect to
  those fields, for all elements at once;
- `charge`: derivative with respect to the bunch charge [1/C];
- `X`: derivative with respect to the initial coordinates (`N×6`);
- `spin`: derivative with respect to the initial spins (`N×3`), `nothing` without them.

This is the adjoint of the discrete time stepping, self-fields included, so it is exact
for the tracked result and its cost does not depend on the number of settings. The step
plan, the assignment to energy bins, and which particles are lost are held fixed. All
states are kept if they fit into `memory` bytes; otherwise about `2√n` of `n` are kept,
at the price of one more forward pass. Gradients are computed on the processor only.
"""
function value_and_gradient end

# TrackPad's exports are avoided on purpose, so that both can be loaded together.
export Species, ELECTRON, PROTON, Bunch, gaussian_bunch, cathode_bunch, gamma_beta, cathode_beta
export beam_stats, rms_size, rms_emittance, mean_coordinate, central_moment, mean_kinetic_energy
export to_plane, from_plane, polarize!, polarization
export AxisMap, axis_value, fourier_axis_map
export FieldElement, RFField, SolenoidField, QuadrupoleField, DipoleField, SectorField, UniformField
export FieldMap2D, FieldMap3D, Placed, Beamline, Knob, knob_values, with_knobs, field_at
export Wakefield, CSR, WakeTable, structure_wake, resistive_wall_wake
export SpaceCharge, Cathode, StepPlan, plan_steps, Simulation, with_device, Screen, propagate, propagate!, cut
export linear_map, TaylorMap, taylor_map, linear_part, symplectic_defect
export value_and_gradient
export SectionData, section_data, Surrogate, train!, surrogate_errors, SurrogateSection, Pipeline, replace_section
export read_impactt, read_impactt_particles, read_gdf, read_t7

end # module TimePad
