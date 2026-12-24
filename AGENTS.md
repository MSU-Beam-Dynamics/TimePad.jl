# TimePad repository guide for coding agents

README.md has the conventions and is normative for them.

## Scope

A general time-domain tracking engine. Code for one application or one consumer stays outside.
Lattice optics and tracking in `s` belong to TrackPad.

## Layout

`src/TimePad.jl` defines the include order; dependencies flow downward.

0. `numbers.jl`: `Single` and `Twofold`, the numbers of devices without `Float64`.
1. `bunch.jl`: species, `Bunch`, sources, moments, planes.
2. `axismap.jl`, `elements.jl`, `mapfiles.jl`: field profiles and elements, `Beamline`, knobs,
   GDF and T7 files.
3. `spacecharge.jl`: geometry, deposit, Green functions, gather. `wakefields.jl`: the same steps on
   the line density, for wakefields and CSR.
4. `simulation.jl`: step kernels, `propagate!`, `plan_steps`, `cut`.
5. `taylormap.jl`, `linearmap.jl`: maps.
6. `impactt.jl`: deck reader.
7. `surrogate.jl`: data, network, pipelines.

`ext/TimePadEnzymeExt.jl` has all adjoints and the training, `ext/TimePadTrackPadExt.jl` the
lattice conversion, `ext/TimePadGPUExt.jl` tracking on Metal, CUDA and any other backend of
KernelAbstractions.jl. None may become a hard dependency.

## Rules

- Do not export a name that TrackPad exports. `test/verify_trackpad.jl` loads both.
- Results are the same to the bit for any number of threads. Sums over particles run over a
  fixed number of blocks (`DEPOSIT_BLOCKS`), never over `nthreads()`.
- FFTW plans are made with `ESTIMATE`. `MEASURE` picks by timing, which changes the last bits.
- Every kernel has an adjoint in the extension that calls it with the same arguments. Changing
  the signature of a kernel, or adding one to `step!`, means changing `step_adjoint!` or
  `selffield_adjoint!` or `linefields_adjoint!` and running `verify_gradients.jl`.
- A kernel may not divide by zero in a branch that is not taken: x86 evaluates both when it
  vectorises, and the adjoint is `NaN`. Test gradients on x86 as well as on arm.
- The nodes of a `LineKernel` are constants to the adjoint. They may depend on the step and on
  `_power_of_two` of the bunch length, not on particles or settings.
- `TimePadGPUExt` calls the particle kernels (`first_drift!`, `deposit!`, `gather!`, `precess!`,
  `kick!`, `last_drift!`, `find_losses!`, `emfield`, `line_deposit!`, `line_gather!`) with a range of
  one particle. It has its own versions of the loops over the grid and of `assign_bins!`, `geometry!`
  and `line_geometry!`; change both together and run `verify_device.jl`, and
  `test/gpu/runtests.jl` on a machine with a GPU.
- In these kernels a type may not depend on a branch, and no `Float64` may be computed at run
  time: write `zero(x)` and not `0.0` for a result, and `_index(x, i)` and not `Float64(i)`.
  Literals in formulas are fine. Coordinates may be `Twofold`: take differences first, then
  `_short`.
- On a device charge is added up in integers, and reductions run over fixed groups, so that
  results are the same in every run. Do not add up floating-point numbers with atomics.
- The extension has to run with KernelAbstractions 0.9, which TrackPad needs, and 0.10. So no
  `@groupreduce`, and each `@index` on a line of its own in a kernel with `@synchronize`.
- `precess!` runs before `kick!`, on the same fields and the momentum before the kick. Spins never
  act on the orbit: with and without them it has the same bits.
- Decisions by branches (bins, losses, steps) are taken in `begin_step!` and `find_losses!`,
  outside the differentiated kernels, and are held fixed in the adjoint.
- `emfield` must work for `Float64`, `Single` and PolySeries `CTPS`: no branches on coordinates except
  through `_val`, and no functions that `CTPS` lacks (`tanh`: use `_tanh`).
- An axis profile must be zero, and smooth, at the end of its window. Cutting it at a finite
  field leaves out the edge kick and makes the map non-symplectic.
- Field tables are constants to Enzyme (`FieldTable`, `AxisMap`).
- A deck, lattice or map file is converted completely or refused with an error. Never skip an
  element or a column.
- Elements check their settings in the keyword constructor, not in an inner one: gradients are
  stored in a copy of the element, where a length may be negative.
- `linear_map` and the network must stay symplectic. Check with `symplectic_defect`, which has
  to fall by four when the step is halved.
- Whatever changes tracking changes what a stored surrogate means. `fingerprint` has to cover
  every input of a section.

## Tests

`julia --project=. test/runtests.jl [names]`, or each `test/verify_*.jl` alone, all at once.
Compare with an exact solution, another code or finite differences, not with an earlier
output of TimePad. `test/reference/README.md` says how the IMPACT-T data were made; IMPACT-T
is not needed to run the tests.

`verify_preinjector.jl` reads the maps, settings and PARMELA results of the EIC preinjector from
the directory in `TIMEPAD_PREINJECTOR`, and is skipped without it. Do not copy those files here.

In a finite-difference check scan the step (`best_difference`): the space-charge box follows
the outermost particles, which leaves kinks.
