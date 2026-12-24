# TimePad.jl

Differentiable time-domain tracking of low-energy beams with 3D space charge, in Julia: DC
and RF guns, bunchers, solenoids and field maps, where time and not `s` is the natural
independent variable. It is the companion of
[TrackPad.jl](https://github.com/MSU-Beam-Dynamics/TrackPad.jl), and the two can be loaded
together.

- **Tracking** by the method of IMPACT-T: drift–kick–drift with the Boris rotation, and
  quasi-static space charge from integrated Green functions, with energy bins and the
  image charge of a cathode. Wakefields of structures and pipes, and coherent synchrotron
  radiation in bends.
- **Spin** precession of every particle in all these fields.
- **Gradients** of any function of the final bunch with respect to all settings, the bunch charge
  and every initial coordinate, in one pass (Enzyme).
- **GPUs**: the same tracking on Apple GPUs (Metal) and NVIDIA GPUs (CUDA).
- **Taylor maps** of the external fields to any order (PolySeries).
- **Surrogates**: learn a section of the line, with its space charge, and use the network in its
  place. Gradients pass through it.

## Installation

Julia 1.12 or later. TimePad and PolySeries are not registered yet:

```julia
using Pkg
Pkg.add(url="https://github.com/MSU-Beam-Dynamics/PolySeries.jl")
Pkg.add(url="https://github.com/MSU-Beam-Dynamics/TimePad.jl")
```

Gradients and training need `using Enzyme`, GPUs `using Metal` or `using CUDA`, and the
conversion of TrackPad lattices `using TrackPad`. Start Julia with several threads (`julia -t auto`).

## Tracking

```julia
using TimePad, Random

# Field profiles on the axis: functions, samples or IMPACT-T coefficients.
gap = AxisMap(z -> 1 / (1 + exp((z - 0.05) / 0.004)), 0.0, 0.15)
line = Beamline(:gun => RFField(gap; scale=-6e6, freq=0.0),          # V/m
                :sol => SolenoidField(; b0=0.034, length=0.08, radius=0.04, center=0.22);
                aperture=0.03)

bunch = cathode_bunch(Xoshiro(1), 5000; charge=300e-12, radius=3e-3, duration=100e-12, mte=0.15)
cathode = Cathode(cathode_beta(0.15))
plan = plan_steps(line, bunch; zstop=0.6, dz=3e-3, cathode)
sim = Simulation(line, plan; cathode, spacecharge=SpaceCharge(grid=(32, 32, 32)))

final, history = propagate(bunch, sim; every=10)
beam_stats(final)
```

`plan_steps` chooses the steps once. The plan then stays the same while settings vary, so that
a simulation is a fixed function of them. Its limits are not an error estimate: halve them and
compare.

## Gradients

```julia
using Enzyme

loss(X, alive) = 1e6 * rms_emittance(X, alive, 1)
g = value_and_gradient(loss, sim, bunch; knobs=[:gun => :scale, :sol => :scale])
g.value, g.knobs        # and g.charge, g.X, and g.line for every other setting
```

This is the adjoint of the discrete steps, so it is the derivative of the tracked result
itself. Its cost does not depend on the number of settings: 7 tracking runs for the injector
in `examples/` with 5000 particles, 13 with 50,000 (12 threads). Three things are held fixed:
the step plan, the energy bin of each particle, and which particles are lost.

The space-charge box follows the outermost particles, so the result has kinks where another
particle becomes the outermost. A finite-difference check disagrees when its step crosses one;
use a smaller step.

## Wakefields and CSR

```julia
linac = Wakefield(structure_wake(; iris=13e-3, gap=29e-3, period=35e-3)...; zedge=1.0, length=3.0)
pipe  = Wakefield(resistive_wall_wake(; radius=10e-3, conductivity=5.8e7)...; zedge=4.0, length=2.0)
sim   = Simulation(line, plan; spacecharge, wakes=[linac, pipe], csr=CSR())
```

Both act through the line density of the bunch. Gradients, GPUs, `cut` and `Pipeline` work with
them, and each adds 10 to 30% to the time of a step with a 32³ grid.

- A wake is any function of the distance behind a point charge, or a `WakeTable`: longitudinal,
  and transverse for the dipole. Such wakes assume a bunch at nearly the speed of light.
- `CSR` computes the field of a line charge along the path of the reference particle, at any
  energy, with the transients at both ends of a bend and in the drift behind it. It replaces
  the usual formulas for γ → ∞ and becomes equal to them. The bunch has no width in this
  model, it keeps its shape while the radiation catches up, and there is no shielding by the
  chamber and no transverse force.
- Checked against exact solutions: on a circle the bunch loses the power it radiates within
  10⁻⁷ (γ = 1.05 to 10), and over a whole bend with the drift behind it within 3·10⁻⁴ (γ = 1.6
  and 3). Wakes agree with sums over all pairs of particles. CSR has not been compared with
  another code or with measurements.
- A surrogate has to learn these forces whole, since `linear_map` leaves them out. In a test
  with 48 bunches it reproduced rms sizes and momentum spreads within 5% where a wake changed
  `uz` by up to 5 times its initial rms, within 12% at 18 times, and failed at 50 times. Look
  at `surrogate_errors` for bunches it has not seen.

## Spin

```julia
polarize!(bunch, (0, 0, 0.9))                           # 90% along z, for every particle
final, history = propagate(bunch, sim; every=10)
polarization(final)                                     # and history[k].spin_x, …

g = value_and_gradient((X, alive, spin) -> polarization(spin, alive)[3], sim, bunch; knobs)
```

A bunch with spins carries an `N×3` matrix `bunch.spin`: the spin of each particle in its rest
frame, along the axes of the laboratory. It turns by the equation of Thomas, Bargmann, Michel and
Telegdi in the external fields, the self-field, wakefields and CSR, second order in the step, and
its length stays the same. Spins do not act on the orbit. All this works on a GPU as well, except
the gradient, and a `Screen` records the spins.

- Electrons, positrons, protons and antiprotons have their anomaly. Any other species needs it:
  `Species(mass, charge, (g - 2) / 2)`.
- A transverse wake is known only as a force, and is taken for an electric field. If all of it were
  magnetic, the spin would turn by (1 + G)/γ of the deflection more, where G is the anomaly.
- Not included are the force of a field gradient on the magnetic moment, and depolarisation by
  radiation or by collisions.
- A surrogate refuses a bunch with spins. Taylor maps are maps of the orbit only.

In the EIC preinjector (see below) a spin along z comes out of the 16° bend and the two Wien filters
vertical, 89.8° from the direction of motion. Each filter turns it by 44.8°, as follows from
the integrals of its field maps.

## On a GPU

```julia
using Metal                                             # or: using CUDA
gpu = with_device(sim, MetalBackend())                  # or: CUDABackend()
final, _ = propagate(bunch, gpu)
```

`Simulation(…; device=MetalBackend())` does the same. Everything that takes a simulation keeps
its device: `cut`, `with_knobs`, `section_data`, `Pipeline`. Bunches and results are ordinary
arrays, and a surrogate, the statistics and the gradients are computed on the processor;
`value_and_gradient` refuses a simulation with a device, so give it `with_device(gpu, nothing)`.

Metal was tested on an M3 Max. On an NVIDIA GPU all tests below passed before wakefields, CSR
and spin were added; their kernels compile for CUDA but have not been run there. That GPU took 0.45 ms per step
for 10⁵ particles and a 32³ grid, 3.3 ms for 10⁶ and 32³, and 2.6 ms for 10⁶ and 64³.

Time per step in ms, with space charge, on an M3 Max (GPU with Metal, processor with 12 threads):

| particles | grid | GPU | processor | ratio |
|---:|---:|---:|---:|---:|
| 10⁴ | 32³ | 0.5 | 1.2 | 2.5 |
| 10⁵ | 32³ | 0.7 | 2.1 | 3 |
| 10⁵ | 64³ | 1.8 | 9.3 | 5 |
| 10⁶ | 32³ | 3.4 | 10.6 | 3 |
| 10⁶ | 64³ | 3.8 | 20 | 5 |
| 10⁶ | 128³ | 12.5 | 88 | 7 |

- The first call compiles for some seconds. After that a run costs the time above per step, and
  about 40 ms per million particles to go to the device and back. `every` brings the bunch back
  each time, so do not record every step.
- NVIDIA GPUs track in `Float64`. Apple GPUs have only `Float32`, which `precision=Float32` also
  selects elsewhere. Coordinates and the Green function are then kept in pairs of `Float32`,
  with 14 digits, and only fields and kicks have 7. For the example injector with 100,000
  particles and a 48³ grid, sizes, emittances and energy spread agree with the processor
  within 2·10⁻⁵, and single particles within 6·10⁻⁴ of the rms size. A particle that
  passes a sharp edge within rounding, of an aperture or of a hard-edge magnet, may end up on
  the other side of it.
- A run gives the same bits every time on the same device, but not the same as the processor.
- An element of your own needs fields of parametric type for `Float32`; see `?FieldElement`.
- Space charge needs Metal 1.10 or later. In one environment with TrackPad 0.2, Julia installs
  Metal 1.11 or CUDA 5.11, which TimePad supports as well as the current versions.
- Other backends of KernelAbstractions.jl (AMD, Intel) may work. They have not been tried.

To test and time the GPU of a machine:

```
julia --project=test/gpu -e 'using Pkg; Pkg.instantiate()'
julia --project=test/gpu -t auto test/gpu/runtests.jl
```

## Surrogates

```julia
section = cut(sim, 0.40, 1.20)[2]
data = section_data(section, bunches; knobs, settings)      # track them through the section
s = Surrogate(data)
train!(s, data)                                             # needs Enzyme
fast = replace_section(sim, 0.40 => 1.20, s)                # use like a Simulation
```

[`examples/surrogate.jl`](examples/surrogate.jl) does all of this in about a minute.

For each bunch the surrogate computes the linear map of the section with the linear part of
the self-field (`linear_map`), and a network adds the nonlinear rest as a chain of symplectic
shears. The network sees the settings, the charge and the moments of the bunch, so the number
of particles is free.

For 0.8 m of the example injector, with a buncher and a solenoid, trained on 96 bunches of
8000 particles, on 16 bunches it had not seen:

| rms error [%] | σx | σy | σz | εx | εy | εz |
|:--|--:|--:|--:|--:|--:|--:|
| linear map only | 5.1 | 5.4 | 0.2 | 13.5 | 12.2 | 38.2 |
| surrogate | 0.3 | 0.4 | 0.1 | 3.2 | 3.1 | 1.2 |

It takes 1.2 ms instead of 201 ms for 5000 particles.

- Train on bunches as they arrive at the section, over the whole range of settings upstream.
- Train on many particles. The self-field of few particles is noisy; that limits what can be
  learned, and it also raises the tracked emittance (in this section 4.1, 3.3 and 3.0 µm with
  2,000, 8,000 and 32,000 particles).
- Outside the range of its training data a surrogate hands over to tracking, with a warning
  (`outside=:fallback`; also `:error` and `:ignore`).
- It is refused if anything in the section other than its knobs has changed since training.
- Bunches that agree in charge, first and second moments and kurtosis are treated alike.

For a model of your own, use the arrays in `SectionData`, and define `TimePad.apply!` and
`TimePad.outside_domain` for it.

## From a TrackPad lattice

```julia
using TrackPad, TimePad
line = Beamline(lattice, beam; fringe=5e-3, fields=Dict(:RF1 => z -> RFField(map; scale, freq, phase, zedge=z)))
```

Quadrupoles, solenoids, correctors and drifts are converted. An RF cavity needs a field map
through `fields`, as may any other element. Whatever cannot be converted throws.
`to_plane` and `from_plane` exchange bunches with TrackPad's coordinates at a fixed `s`.

## Field maps from GPT and PARMELA

```julia
line = Beamline(:gun  => FieldMap2D("gun.T7"; scale=0.914, zedge=-0.0744),      # PARMELA, Superfish
                :sol  => FieldMap2D("sol.gdf"; scale=0.235, zedge=0.357),       # GPT
                :wien => FieldMap3D("wien_e.gdf"; zedge=0.8))
```

`zedge` is added to the z of the file. GDF maps are static, with the usual column names (`R`,
`Z`, `Er`, …) in SI units; T7 maps are electrostatic or RF, and an RF map brings its frequency.
A file with holes, unknown columns or a non-uniform grid is refused. `read_gdf` and `read_t7`
return the arrays.

`SectorField` is a bend with tilted pole faces. Behind it the beam is no longer along z, so
that later elements are wrapped in `Placed(el; origin, yaw=angle)`, and
`SpaceCharge(align=true)` turns the grid with the beam. That excludes the image charge of a
cathode, so the gun and the bend need a `Simulation` each; `Pipeline` joins them.

## Conventions

- SI units. A bunch is an `N×6` matrix `(x, ux, y, uy, z, uz)` at one time `t`, with
  `u = γβ = p/(mc)`. TrackPad's coordinates are at one `s` and differ.
- Energies are kinetic and in eV; charges of species are signed, in units of `e`.
- RF fields are `scale · f(z) · cos(2π f t + phase)`, `phase` in radians. Electrons are
  accelerated towards +z by a negative `Ez`.
- Off the axis, `RFField` and `SolenoidField` are expanded to third order in `r`. Use
  `FieldMap2D` or `FieldMap3D` where that is not enough.
- Emittances are normalised rms values. Particles still behind the cathode are included in
  all statistics.
- A positive `angle` of `SectorField` bends towards +x, like a positive `yaw`. This is opposite to
  MAD and TrackPad. Electrons turn to +x for `By > 0`.
- A particle takes part in the step in which it leaves the cathode with the fraction of the
  step after its crossing.

## Comparison with IMPACT-T

`read_impactt` reads a deck with drifts, hard-edge quadrupoles and the field-map elements 101
to 105, and refuses all others. For IMPACT-T's `Sample1`, a 1.3 GHz gun with 1 nC, 10,000
particles, a 32³ grid and 160 steps of 1 ps:

- Without charge every particle agrees in x and y within 0.8% of the rms size. In z the rms
  difference is 6% of σz, since IMPACT-T does not accelerate a particle in the step in which
  it leaves the cathode.
- With charge and default settings the rms sizes agree within 1.6%, the emittances within 2.6%
  and the energy within 0.3%.
- IMPACT-T differs in two ways by choice: it averages the charge density over the azimuth, and
  it counts particles still behind the cathode in the mean energy of the bunch. With both
  removed, the two codes converge to the same result as the step shrinks, to 0.1% in size
  and emittance.
- At 1 ps the energy is within 0.002% of its converged value (IMPACT-T: 0.24%).
- Run time on an Apple M-series laptop: 0.89 s with one thread and 0.28 s with 8, against 4.4 s
  for a single process of IMPACT-T (gfortran `-O3`, with its usual output).

## Comparison with PARMELA

For the EIC preinjector, 1.7 nC at 320 keV:

- Through the two solenoids from 0.20 to 1.16 m, started as a uniform cylinder with PARMELA's
  rms sizes, slopes and emittances, σx and σy agree within 1.3% and σz within 0.1%.
- In the gun the energy of the reference particle agrees within 0.3 keV and σz within 1%, but
  at 20 cm PARMELA's σx is 14% larger. IMPACT-T with the same field map and particles agrees
  with TimePad there, to 1%. The cause of the difference is not known.

With the field maps and settings of the GPT model of the same line, through a 16° bend and two
Wien filters, each with ∫E dz = 653 kV, the reference particle comes out within 0.2 mm and 0.3 mrad of
the axis. TimePad has not been compared with results of GPT, or with measurements.

## Not included

Gradients on a GPU, collisions between particles, ionisation, long-range wakes, shielding of CSR
and its transverse force, and conducting boundaries other than a flat cathode at `z = 0`. Space
charge assumes that the velocities within a bunch, or within an energy bin, differ little from
their mean.

## Tests

```julia
using Pkg; Pkg.test("TimePad")
```

The files in `test/` also run alone, and at the same time. The GPU kernels are tested on the
processor, through KernelAbstractions.jl; `test/gpu` tests them on a GPU. The comparison with the EIC
preinjector needs files that are not part of TimePad. It is skipped, and counted as `Broken`,
unless `TIMEPAD_PREINJECTOR` holds the path of the `Preinjector` directory of the lattice
repository.

## Credits

The numerical method, except for the treatment of emission and the gradients, is that of
IMPACT-T: J. Qiang, S. Lidia, R. D. Ryne and C. Limborg-Deprey, *Phys. Rev. ST Accel. Beams* **9**,
044204 (2006), and [its source](https://github.com/impact-lbl/IMPACT-T). TimePad is written
from scratch and contains none of its code; `test/reference/` holds one of its example decks
and its output.

MIT license.
