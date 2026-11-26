# urban-traffic

How much slower than free flow is a road at a given time of day? This package
answers with a **speed factor** in ]0, 1] — 1 is free flow, 0.5 is twice the
travel time — from two open signals on an H3 grid:

- **population density** (Kontur Population, CC BY 4.0), which says where trips
  start and end;
- **land cover** (Copernicus Corine Land Cover 2018), which sees what population
  misses — airports, ports and industrial estates fill roads at 08:00 with no
  residents — and how street morphology degrades a given demand.

A place gets a **susceptibility** in [0, 1]; the clock gets a **congestion
intensity** in [0, 1] from a diurnal profile fitted against measured travel
times (a plateau from 08:00 to 18:00, peaks at 08:30 and 17:00, nothing between
23:00 and 05:00, weekends off). The factor is
`clip(1 - max_slowdown * susceptibility * intensity, min_speed_factor, 1)`.

The engine's docstring (`src/urban_traffic/engine.py`) explains the model
and the three properties of it that are counter-intuitive; read it before
changing a number.

It is developed by Woop / Melting Point, which runs it in production for its
route optimiser. The [ANR MAMUT](https://anr.fr/Project-ANR-22-CE22-0016)
project uses it to generate time-dependent vehicle-routing benchmarks
([MAMUT-routing](https://github.com/ANR-MAMUT/MAMUT-routing)).

## Install

```bash
pip install urban-traffic            # the engine
pip install 'urban-traffic[server]'  # + the HTTP app
pip install 'urban-traffic[gcs]'     # + GCS-backed table resolution
```

From a checkout: `uv sync` (engine, server and test tools).

## Reference tables

The model reads two parquet tables (~67 MB together), not stored in git but
published on Zenodo, [doi:10.5281/zenodo.24561890](https://doi.org/10.5281/zenodo.24561890)
(a published record never changes; a rebuild is a new version with a new DOI):

```bash
for f in population_h3 land_cover_h3; do
  curl -fLo data/$f.parquet "https://zenodo.org/records/24561890/files/$f.parquet?download=1"
done
```

| file | content | source |
|---|---|---|
| `population_h3.parquet` | inhabitants per km² per H3 res-7 cell, with the density anchors in its metadata | Kontur Population 2023-11-01 |
| `land_cover_h3.parquet` | Corine pixel counts per bucket per H3 res-8 cell | Corine Land Cover 2018 |

They are rebuilt from the public sources with `scripts/build_population_h3.py`
and `scripts/build_land_cover_h3.py` (`build` extra). See `NOTICE` for their
licences.

Two ways to give them to the engine:

```python
from urban_traffic import engine

# Explicit paths — for callers that pin the bytes (check the sha256 yourself).
store = engine.load_store("population_h3.parquet", "land_cover_h3.parquet")

# Resolved — for a server: POPULATION_H3_PATH / LAND_COVER_H3_PATH, then data/
# (URBAN_TRAFFIC_DATA_DIR), then a freshness-checked GCS cache.
store = engine.get_store_sync()
```

## Use

```python
from datetime import datetime
from urban_traffic import engine

# Corridor speed factors (crow-fly walk, arrival times solved by iteration):
result = engine.travel_speed_factors(
    store, sources=[(48.8566, 2.3789)], destinations=[(48.8417, 2.2997)],
    departure=datetime(2026, 9, 15, 8, 0),
)
result.speed_factor  # (1, 1) array

# Per-place term only, for callers that route on a real road graph and apply
# the clock themselves (engine.congestion_intensity):
engine.place_susceptibility(store, lat=[48.859], lng=[2.380])
```

`place_susceptibility` returns exactly what a short corridor through the point
reads (`tests/test_place.py`).

### HTTP

```bash
uvicorn urban_traffic.server.app:traffic_app   # unauthenticated, local use
```

A deployment mounts its own authentication:

```python
from fastapi import Depends
from urban_traffic.server.app import create_app

app = create_app(dependencies=[Depends(my_auth)])
```

Routes: `POST /traffic/speed-factor`, `POST /traffic/legs`,
`GET /traffic/density-at`. Size workers against ~880 MB resident each (see
`server/app.py`).

## Versioning — read this before changing a number

Two consumers depend on this package for different reasons: a production
optimiser wants the best current calibration, a benchmark collection wants
published numbers that never move. Both are served by one rule:

**Any change that moves an output — a constant, a weight, the diurnal profile,
the free-flow model, a table rebuild — is a new minor version, recorded in
`CHANGELOG.md` with the new tables' sha256 when they change.** Patch versions
never move a number. Consumers pin the minor they were built against.

`tests/test_place.py::test_real_control_points` pins the published tables'
values at control points; a change that moves them must update them in the
same commit, which is what makes it visible.

## Tests

```bash
uv run pytest
```

The synthetic-table tests always run. The parity and control-point tests need
the real tables (in `data/`, or via `POPULATION_H3_PATH` /
`LAND_COVER_H3_PATH`) and are skipped otherwise.

## Licence

The code is under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
(`LICENSE`): free for research, teaching, personal use and noncommercial
organisations (universities, public research bodies, government institutions,
charities), whatever their funding. Commercial use needs a separate licence
from Melting Point (Woop); open an issue to ask for one.

The data tables are not covered by it: they carry their own licences
(`NOTICE`), CC BY 4.0 for the published copies.
