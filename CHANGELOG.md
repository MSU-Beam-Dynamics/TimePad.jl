# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- Tracking in time with 3D space charge, cathode emission and image charge, on threads, with
  the same bits for any number of threads.
- Fields from axis profiles, 2D and 3D maps, quadrupoles and dipoles with fringes, and
  rigid-body placement of any of them.
- `value_and_gradient`: adjoint gradients for settings, charge and initial coordinates
  (with Enzyme).
- `taylor_map` of the external fields and `linear_map` with the linear self-field.
- `Surrogate`, `train!`, `replace_section` and `Pipeline`.
- `read_impactt` and `read_impactt_particles`.
- `Beamline(lattice, beam)` for TrackPad lattices (with TrackPad).
- `FieldMap2D(path)` and `FieldMap3D(path)` for the field maps of GPT (GDF) and PARMELA (T7), with
  `read_gdf` and `read_t7`.
- `SectorField`, a sector magnet with pole-face angles.
- Tracking on Apple and NVIDIA GPUs: `with_device`, and `device` and `precision` of `Simulation`
  (with Metal or CUDA).
- `Wakefield`, with `structure_wake`, `resistive_wall_wake` and `WakeTable`, and `CSR`, coherent
  synchrotron radiation with transients at any energy: `wakes` and `csr` of `Simulation`.
- Spin tracking: `polarize!`, `polarization`, `Bunch.spin`, `Screen.spin`, and `Species` with the
  anomaly of the magnetic moment. A loss in `value_and_gradient` may take the spins.

### Changed

- Elements, `AxisMap` and `FieldTable` have type parameters for their numbers and tables, e.g.
  `RFField{Float64,…}`. Constructors and results are the same.

### Fixed

- On x86 processors (Linux, Windows, older Macs) all gradients were `NaN` for bunches that do not start at a cathode.
- Results with space charge could differ in the last bits between numbers of threads and between
  runs, because FFTW chose its plans by timing them.
- A bunch, or an energy bin, exactly at rest had no space charge.
- `plan_steps` limits a step also by the field in its middle. A map that began a rounding error
  ahead of the particle was entered with one long step, which gave a wrong energy and no error.
