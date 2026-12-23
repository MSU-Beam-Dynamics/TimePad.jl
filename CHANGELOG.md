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

### Fixed

- `plan_steps` limits a step also by the field in its middle. A map that began a rounding error
  ahead of the particle was entered with one long step, which gave a wrong energy and no error.
