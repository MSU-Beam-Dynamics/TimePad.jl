# TimePad repository guide for coding agents

README.md has the conventions and is normative for them.

## Scope

A general time-domain tracking engine. Code for one application or one consumer stays outside.
Lattice optics and tracking in `s` belong to TrackPad.

## Layout

`src/TimePad.jl` defines the include order; dependencies flow downward.

1. `bunch.jl`: species, `Bunch`, sources, moments, planes.
2. `axismap.jl`, `elements.jl`, `mapfiles.jl`: field profiles and elements, `Beamline`, knobs,
   GDF and T7 files.
3. `spacecharge.jl`: geometry, deposit, Green functions, gather.
4. `simulation.jl`: step kernels, `propagate!`, `plan_steps`, `cut`.
5. `taylormap.jl`, `linearmap.jl`: maps.
6. `impactt.jl`: deck reader.
7. `surrogate.jl`: data, network, pipelines.

`ext/TimePadEnzymeExt.jl` has all adjoints and the training, `ext/TimePadTrackPadExt.jl` the
lattice conversion. Neither may become a hard dependency.

## Rules

- Do not export a name that TrackPad exports. `test/verify_trackpad.jl` loads both.
- Results are the same to the bit for any number of threads. Sums over particles run over a
  fixed number of blocks (`DEPOSIT_BLOCKS`), never over `nthreads()`.
- Every kernel has an adjoint in the extension that calls it with the same arguments. Changing
  the signature of a kernel, or adding one to `step!`, means changing `step_adjoint!` or
  `selffield_adjoint!` and running `verify_gradients.jl`.
- Decisions by branches (bins, losses, steps) are taken in `begin_step!` and `find_losses!`,
  outside the differentiated kernels, and are held fixed in the adjoint.
- `emfield` must work for `Float64` and for PolySeries `CTPS`: no branches on coordinates except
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
