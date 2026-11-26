# Changelog

Any change that moves an output is a new minor version (see README,
"Versioning"). Patch versions never move a number.

## 0.1.0

First release as a standalone package, extracted from optim-api
(`apps/traffic`, commit 49cc8388). Numerically identical to it. Licensed
under the PolyForm Noncommercial License 1.0.0.

- Engine, land-cover module and HTTP routes moved as-is; the optim-api coupling
  removed: wool's free-flow constants are declared in the engine, GCS settings
  are read from the environment, authentication is injected by the deployment
  (`server.app.create_app(dependencies=...)`).
- `engine.load_store(paths)`: build a store from explicit tables, strict (no
  silent population-only fallback).
- `engine.place_susceptibility`: the per-place term, for road-graph consumers.
- Reference tables, published at doi:10.5281/zenodo.24561890:
  - `population_h3.parquet` sha256 `cf76bda2a48454756369a7f1377e7065470d474a4a6174f9b908441222b73f5b`
  - `land_cover_h3.parquet` sha256 `e82aa03e361595301a739776dcf73b6ea594a1015b70b1d2f62922486247c1f8`
