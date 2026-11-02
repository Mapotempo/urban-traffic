"""`place_susceptibility` is the corridor solver's per-place term, nothing else.

The contract a road-graph consumer relies on: for a point, the susceptibility
it returns is what a short corridor through that point reads, so applying
`1 - max_slowdown * susceptibility * intensity(t)` per road edge is the same
model as the engine's corridor walk. Checked on synthetic tables (always) and
on the real ones at the land-cover control points (when present).
"""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from urban_traffic import engine, tables

# A Tuesday at 17:00, where the diurnal profile peaks at exactly 1.0; `here`
# mode has no router baseline divisor, so 1 - factor = max_slowdown * sus.
PEAK = datetime(2026, 11, 3, 17, 0, 0)
HERE = replace(engine.DEFAULT_PARAMS, router_mode="here")


def corridor_susceptibility(store, points: np.ndarray, params=HERE) -> np.ndarray:
    """Susceptibility read back from a ~0.5 m corridor at each point."""
    out = []
    for lat, lng in points:
        result = engine.travel_speed_factors(
            store,
            sources=[(float(lat), float(lng))],
            destinations=[(float(lat), float(lng) + 0.000006)],
            departure=PEAK,
            params=params,
            need_density=False,
        )
        out.append((1.0 - float(result.speed_factor[0, 0])) / params.max_slowdown)
    return np.array(out)


def test_place_matches_a_short_corridor(synthetic_store, synthetic_points) -> None:
    place = engine.place_susceptibility(synthetic_store, synthetic_points[:, 0], synthetic_points[:, 1], HERE)
    corridor = corridor_susceptibility(synthetic_store, synthetic_points)
    # Some points must exercise each branch for the test to mean anything.
    assert (place == 0).any() and (place > 0.5).any()
    np.testing.assert_allclose(place, corridor, atol=1e-4)


def test_place_with_land_cover_off_matches_too(synthetic_store, synthetic_points) -> None:
    params = replace(HERE, clc_weight=0.0)
    place = engine.place_susceptibility(synthetic_store, synthetic_points[:, 0], synthetic_points[:, 1], params)
    corridor = corridor_susceptibility(synthetic_store, synthetic_points, params)
    np.testing.assert_allclose(place, corridor, atol=1e-4)


def test_land_cover_changes_some_places(synthetic_store, synthetic_points) -> None:
    lat, lng = synthetic_points[:, 0], synthetic_points[:, 1]
    with_lc = engine.place_susceptibility(synthetic_store, lat, lng, HERE)
    without = engine.place_susceptibility(synthetic_store, lat, lng, replace(HERE, clc_weight=0.0))
    assert (with_lc != without).any()
    assert ((with_lc >= 0) & (with_lc <= 1)).all()


def test_population_only_store(synthetic_paths, synthetic_points) -> None:
    # Asking for no land cover on purpose gives the clc_weight=0 numbers.
    store = engine.load_store(synthetic_paths["population"])
    lat, lng = synthetic_points[:, 0], synthetic_points[:, 1]
    np.testing.assert_array_equal(
        engine.place_susceptibility(store, lat, lng, HERE),
        engine.place_susceptibility(store, lat, lng, replace(HERE, clc_weight=0.0)),
    )


# Measured with the engine's corridor solver on the published tables
# (population sha256 cf76bda2…, land cover e82aa03e…) — the land-cover module
# docstring's control points among them.
CONTROL_POINTS = [
    ("Paris 11e", (48.859, 2.38), 1.000000),
    ("Roissy CDG", (49.0097, 2.5479), 0.620023),
    ("Rungis", (48.755, 2.35), 0.614989),
    ("Bordeaux centre", (44.8378, -0.5792), 0.856033),
    ("Bordeaux Le Haillan", (44.872, -0.678), 0.416625),
    ("Lyon Part-Dieu", (45.7606, 4.859), 0.870033),
    ("ZI Venissieux", (45.7, 4.88), 0.686957),
    ("Lille", (50.6292, 3.0573), 0.945900),
    ("Creuse", (46.09, 2.0), 0.000000),
    ("Nantes", (47.2184, -1.5536), 0.709565),
]

_LOCAL = tables.data_dir() / tables.POPULATION.filename


@pytest.mark.skipif(
    not (_LOCAL.exists() or os.getenv("POPULATION_H3_PATH") or os.getenv("GCS_BUCKET_NAME")),
    reason="no reference table",
)
def test_real_control_points() -> None:
    store = engine.get_store_sync()
    points = np.array([point for _, point, _ in CONTROL_POINTS])
    place = engine.place_susceptibility(store, points[:, 0], points[:, 1])
    for (name, _, expected), value in zip(CONTROL_POINTS, place):
        assert value == pytest.approx(expected, abs=5e-4), name
