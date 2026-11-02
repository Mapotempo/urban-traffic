"""Synthetic reference tables, so the engine runs for real without the 67 MB.

A res-7 population disk around a point near Lyon with varied densities, and a
res-8 land-cover layer over part of it with mixed buckets — enough for every
branch the engine has (fine table, coarse table, cells with and without land
cover, populated and empty cells).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from h3ronpy import cells_area_km2, change_resolution_list, grid_disk
from h3ronpy.vector import coordinates_to_cells

from urban_traffic import engine, land_cover

CENTRE = (45.75, 4.85)


def _cells(lat, lng, resolution: int) -> np.ndarray:
    return np.asarray(
        coordinates_to_cells(np.asarray(lat, dtype=np.float64), np.asarray(lng, dtype=np.float64), resolution),
        dtype=np.uint64,
    )


def _disk(cell: int, k: int) -> np.ndarray:
    listed = pa.array(grid_disk(np.array([cell], dtype=np.uint64), k))
    return np.unique(np.asarray(listed.values, dtype=np.uint64))


def write_synthetic_tables(folder: Path, seed: int = 3) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)

    cells7 = _disk(int(_cells([CENTRE[0]], [CENTRE[1]], 7)[0]), 6)
    area7 = np.asarray(cells_area_km2(cells7), dtype=np.float64)
    density = rng.choice([0.0, 50.0, 400.0, 2_000.0, 9_000.0, 30_000.0], size=len(cells7)).astype(np.float32)
    keep = density > 0  # Kontur only publishes populated cells
    pop = pa.table(
        {
            "cell": pa.array(cells7[keep], pa.uint64()),
            "population": pa.array((density * area7)[keep], pa.float32()),
            "density": pa.array(density[keep], pa.float32()),
        }
    ).replace_schema_metadata(
        {
            "locusgen_population": json.dumps(
                {"resolution": 7, "floor_density": 355.4, "reference_density": 33_564.1}
            )
        }
    )
    pop_path = folder / "population_h3.parquet"
    pq.write_table(pop, pop_path)

    # Land cover over the inner part of the disk only, so coarse-only cells
    # remain; within it, some res-8 cells stay bare (parks).
    inner = _disk(int(_cells([CENTRE[0]], [CENTRE[1]], 7)[0]), 3)
    listed = pa.array(change_resolution_list(inner, 8))
    cells8 = np.unique(np.asarray(listed.values, dtype=np.uint64))
    cells8 = cells8[rng.random(len(cells8)) < 0.8]
    area8 = np.asarray(cells_area_km2(cells8), dtype=np.float64)
    full = np.rint(area8 / 0.01).astype(np.int64)
    counts = np.zeros((len(cells8), len(land_cover.BUCKET_NAMES)), dtype=np.int64)
    dominant = rng.integers(0, len(land_cover.BUCKET_NAMES), size=len(cells8))
    share = rng.uniform(0.1, 1.0, size=len(cells8))
    counts[np.arange(len(cells8)), dominant] = np.rint(full * share).astype(np.int64)
    lc = pa.table(
        {
            "cell": pa.array(cells8, pa.uint64()),
            **{f"px_{b}": pa.array(counts[:, i], pa.int32()) for i, b in enumerate(land_cover.BUCKET_NAMES)},
        }
    ).replace_schema_metadata(
        {
            "locusgen_land_cover": json.dumps(
                {
                    "resolution": 8,
                    "buckets": {b: [i] for i, b in enumerate(land_cover.BUCKET_NAMES)},
                    "pixel_area_km2": 0.01,
                }
            )
        }
    )
    lc_path = folder / "land_cover_h3.parquet"
    pq.write_table(lc, lc_path)
    return {"population": pop_path, "land_cover": lc_path}


@pytest.fixture(scope="session")
def synthetic_paths(tmp_path_factory) -> dict[str, Path]:
    return write_synthetic_tables(tmp_path_factory.mktemp("tables"))


@pytest.fixture(scope="session")
def synthetic_store(synthetic_paths) -> engine.PopulationStore:
    return engine.load_store(synthetic_paths["population"], synthetic_paths["land_cover"])


@pytest.fixture(scope="session")
def synthetic_points() -> np.ndarray:
    """Points spread over the synthetic tables (inner land cover and beyond)."""
    rng = np.random.default_rng(11)
    return np.column_stack(
        [CENTRE[0] + rng.normal(0, 0.06, 400), CENTRE[1] + rng.normal(0, 0.08, 400)]
    )
