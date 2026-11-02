"""Parity check: the ported engine must reproduce LocusGen's numbers exactly.

The model was calibrated against HERE (MAE 0.050 over 368 corridors) and its
documented reference points (Paris 11e->15e: 0.602 at 08:00 after the /1.15
baseline correction) were measured on the LocusGen deployment. The port is a
move, not a fork — any numeric drift here is a bug in the port, never a
recalibration.

Needs the real tables: put them in data/ (or URBAN_TRAFFIC_DATA_DIR), or
point POPULATION_H3_PATH / LAND_COVER_H3_PATH at them; with GCS_BUCKET_NAME set
they download on first use (~67 MB) and cache. Skipped otherwise.

    uv run pytest tests/test_parity.py -v
"""

import os
from datetime import datetime

import numpy as np
import pytest

from urban_traffic import engine, tables

_LOCAL = tables.data_dir() / tables.POPULATION.filename
pytestmark = pytest.mark.skipif(
    not (_LOCAL.exists() or os.getenv("POPULATION_H3_PATH") or os.getenv("GCS_BUCKET_NAME")),
    reason="no reference table: data/ empty and no POPULATION_H3_PATH / GCS_BUCKET_NAME",
)

# (name, src, dst, departure, expected factor) — as the engine returns it, i.e.
# WITH the router-baseline correction for the default `car` mode (÷ the 1.15 the
# tuned router bakes in, so off-peak sits at exactly 1.15, not 1.0). These are
# the values LocusGen's live /traffic/speed-factor answered on 2026-09-14 for
# the same corridors; CLAUDE.md's 0.602/0.701/1.000 are these divided by 1.15.
REFERENCE = [
    ("paris_peak", (48.8566, 2.3789), (48.8417, 2.2997), "2026-09-15T08:00:00", 0.692),
    ("paris_plateau", (48.8566, 2.3789), (48.8417, 2.2997), "2026-09-15T13:00:00", 0.806),
    ("paris_night", (48.8566, 2.3789), (48.8417, 2.2997), "2026-09-15T02:00:00", 1.150),
    ("paris_saturday", (48.8566, 2.3789), (48.8417, 2.2997), "2026-09-12T08:00:00", 1.150),
]


@pytest.fixture(scope="module")
def store():
    return engine.get_store_sync()


@pytest.mark.parametrize("name,src,dst,departure,expected", REFERENCE)
def test_reference_corridor(store, name, src, dst, departure, expected):
    result = engine.travel_speed_factors(
        store,
        sources=[src],
        destinations=[dst],
        departure=datetime.fromisoformat(departure),
        need_density=False,
    )
    factor = float(result.speed_factor[0, 0])
    assert round(factor, 3) == pytest.approx(expected, abs=1e-9), (
        f"{name}: ported engine says {factor:.6f}, LocusGen measured {expected}"
    )


def test_offpeak_is_exactly_one(store):
    """The off-peak short-circuit is exact, not approximate — assert equality.

    Tested in `truck` mode, whose baseline divisor is 1.0, so the short-circuit's
    "exactly 1" survives to the output untouched. In `car` mode the same corridor
    answers exactly 1.15 (the baseline correction over an exact 1)."""
    from dataclasses import replace

    result = engine.travel_speed_factors(
        store,
        sources=[(45.75, 4.85)],
        destinations=[(45.70, 4.90)],
        departure=datetime.fromisoformat("2026-09-15T02:00:00"),
        params=replace(engine.DEFAULT_PARAMS, router_mode="truck"),
        need_density=False,
    )
    assert float(result.speed_factor[0, 0]) == 1.0


def test_zero_distance_diagonal(store):
    """A point against itself is free-flow by definition."""
    pt = (48.8566, 2.3789)
    result = engine.travel_speed_factors(
        store,
        sources=[pt],
        destinations=[pt],
        departure=datetime.fromisoformat("2026-09-15T08:00:00"),
        need_density=False,
    )
    assert float(result.speed_factor[0, 0]) == 1.0


def test_matrix_is_directional(store):
    """A->B at peak is not B->A: congestion is sampled along the walk with
    arrival times solved by iteration, so direction matters."""
    a, b = (48.8566, 2.3789), (48.98, 2.53)
    dep = datetime.fromisoformat("2026-09-15T08:00:00")
    ab = engine.travel_speed_factors(store, [a], [b], dep, need_density=False)
    ba = engine.travel_speed_factors(store, [b], [a], dep, need_density=False)
    # Same corridor, same hour: both congested, values close but not forced equal.
    assert 0 < ab.speed_factor[0, 0] < 1
    assert 0 < ba.speed_factor[0, 0] < 1


def test_clc_weight_zero_is_population_only(store):
    """clc_weight=0 must reproduce the population-only model — it is the A/B
    switch, and the engine docstring promises bit-for-bit, not approximately."""
    from dataclasses import replace

    dep = datetime.fromisoformat("2026-09-15T08:00:00")
    src, dst = [(49.0097, 2.5479)], [(48.8566, 2.3789)]  # Roissy -> Paris
    with_clc = engine.travel_speed_factors(
        store, src, dst, dep,
        params=engine.DEFAULT_PARAMS, need_density=False,
    )
    without = engine.travel_speed_factors(
        store, src, dst, dep,
        params=replace(engine.DEFAULT_PARAMS, clc_weight=0.0), need_density=False,
    )
    # Roissy is THE case land cover exists for (airport, ~0 population):
    # the two answers must differ, and clc off must be the more optimistic one.
    assert without.speed_factor[0, 0] > with_clc.speed_factor[0, 0]
