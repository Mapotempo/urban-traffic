"""Corine Land Cover, binned to H3, for the urban-traffic model.

WHAT THIS ADDS TO THE TRAFFIC MODEL
    Population density measures where people SLEEP. The traffic model's only
    spatial signal was that, and it is blind in two specific ways:

    1.  Places nobody lives but everybody drives to. Roissy CDG reads 181
        inhabitants/km2, normalises to 0.000, and was therefore reported as
        free-flowing countryside at 08:00. Same for Rungis, ports, industrial
        estates.
    2.  Places with the same density that do not drive alike. A villa suburb
        (Le Vesinet, 4,416/km2) and an industrial estate (ZI Venissieux,
        3,281/km2) scored 0.668 and 0.707 — ranked the wrong way round.

    CLC knows what is actually on the ground, so it answers both. It enters
    the model as TWO scalars per cell, at deliberately different scales:

    `friction`  — the morphology of the street you are on. Continuous urban
                  fabric is a signal every 100 m, on-street parking and
                  double-parked deliveries (1.20); a motorway corridor is the
                  opposite (0.80). **Local**: the cell's own composition.

    `activity`  — trip generation the population table cannot see. An
                  industrial estate or an airport fills roads at 08:00 with
                  zero residents (0.80 / 0.85). Residential classes are
                  deliberately LOW (0.05-0.15) because population already
                  counts those; anything higher double-bills them.
                  **Regional**: a ~7 km catchment (a k=1 disk at res 7).

    ACTIVITY IS A FICTIONAL POPULATION DENSITY, on exactly the population
    index's own 0-1 scale, and it is ADDED to the real one. So `industrial:
    0.80` reads literally as "land that is entirely industrial generates as
    much rush-hour traffic as a residential neighbourhood of ~13,500
    inhab/km2" (at res 7's anchors, 355 -> 33,564). That is the sentence to
    argue with when retuning; the bare number is not judgeable.

    The weight is a CEILING: it assumes the whole 7 km catchment wears that
    class, which essentially never happens. Measured: Roissy reaches 70% of
    the airport weight, Rungis 59%, ZI Venissieux 46%, and the industrial
    land around Bordeaux Le Haillan only 17%.

    The real weakness of `industrial` is not its value but its CLASS. CLC 121
    lumps factories, warehouses, business parks, retail parks, hospitals and
    schools into one code — a hypermarket and a dead warehouse are
    indistinguishable in it, and they do not fill roads alike at 08:00. No
    value of 0.80 fixes that; a source that separates retail from logistics
    (OSM landuse=retail vs landuse=industrial) would.

WHY THE TWO SCALES ARE NOT ONE
    They were, in the first version — a single ~1 km window for both — and it
    scored the A6 in open country at 0.695 because one logistics platform sat
    inside the window. A warehouse cannot congest a motorway. Splitting them
    put it back to 0.963: the road you drive is a local fact, the traffic
    filling it is a regional one. If you collapse these back into one radius,
    that regression is what you will get.

HOW IT REACHES THE SOLVER FOR FREE
    The traffic solver already does one `np.searchsorted` per representative
    cell to read population. These scalars are merged into the SAME sorted
    `cell` arrays at load (`attach_to_population`), so the runtime reads them
    on the SAME index — no second search, two `uint8` gathers. That is the
    whole reason the source is pre-binned to H3 offline: the raster itself is
    3 GB and answers point queries at 14.9 us, i.e. ~15 minutes for one
    60M-sample request. It can never be on the hot path.

    The merge is a UNION, not a left join. An airport hex has no residents and
    is therefore absent from Kontur; a left join would drop exactly the cells
    this exists to fix.

WHY uint8
    Quantised to 1/255 of range, which is two orders of magnitude finer than
    the model's own accuracy, and 4x less memory traffic than float32 on the
    hot gather. The encodings pin the IDENTITY values exactly — an absent cell
    is q=0 -> activity 0.0 and q=128 -> friction 1.0 — so a cell with no
    artificial cover leaves `pop_norm` untouched bit for bit (`a + 0 - 0 == a`
    and `x * 1.0 == x` in IEEE754). Outside the CLC extent the endpoint's
    numbers are therefore unchanged, with no branch anywhere.

WEIGHTS ARE DEPLOYMENT-LEVEL, NOT PER REQUEST
    The 16 numbers below are a CALIBRATION, like the population density
    anchors, not a scenario knob — and per-request weights would mean
    recomputing the dense arrays (~50 ms) on every call. Requests get one
    lever instead, `clc_weight` in TrafficParams: it scales both scalars
    toward their identity values, so 0 reproduces the population-only model
    exactly and 1 is the calibrated default. That is the A/B switch.

    They come from nine hand-checked control points and are honest but not
    rigorous. Before trusting them further, build a fixture set.
"""

from __future__ import annotations

import json
import logging as log
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pyarrow.parquet as pq
from h3ronpy import cells_area_km2, change_resolution, grid_disk

from urban_traffic import tables

ATTRIBUTION = "Corine Land Cover 2018 (Copernicus)"

# Bucket order is the contract with scripts/build_land_cover_h3.py. The parquet
# metadata carries the same list and `_load_tables` asserts they match, so a
# bucket cannot be renamed or reordered on one side only.
BUCKET_NAMES = (
    "continuous",  # 111 continuous urban fabric
    "discontinuous",  # 112 discontinuous urban fabric
    "industrial",  # 121 industrial or commercial units
    "road_rail",  # 122 road and rail networks and associated land
    "port",  # 123 port areas
    "airport",  # 124 airports
    "urban_green",  # 141 green urban areas, 142 sport and leisure
    "other_artificial",  # 131 mineral, 132 dump, 133 construction
)
N_BUCKETS = len(BUCKET_NAMES)

# ── the calibration ─────────────────────────────────────────────────────────
# READ THIS BEFORE CHANGING A NUMBER: a weight's effect is its value times HOW
# MUCH OF EUROPE WEARS THAT CLASS, and the two are wildly out of proportion.
# Measured shares of artificial land: discontinuous 69.0%, industrial 13.0%,
# urban_green 6.6%, other_artificial 4.6%, continuous 3.2%, road_rail 1.7%,
# airport 1.4%, port 0.5%.
#
# That leverage is why `discontinuous` friction is 1.00 and not the 1.05 it
# started at: at 1.05 — the most timid non-neutral value there is — it still
# produced 65% of ALL friction deviation in Europe, three times what
# `continuous` produced over Haussmannian Paris, and it charged every suburb
# on the continent for it. Nudging it moves far more than its value suggests;
# nudging `port` moves nothing outside a port.
# scripts/tune_land_cover_weights.py prints that leverage table beside the
# control points — use it rather than reasoning about one number in isolation.
#
# Every weight is env-overridable (LAND_COVER_ACTIVITY_<BUCKET> and
# LAND_COVER_FRICTION_<BUCKET>, bucket name uppercased) so a retune ships as
# configuration rather than a code change. These values are a CALIBRATION from
# a dozen hand-checked control points, not a measurement.

# Trip generation NOT already counted by population density. Residential
# classes are near zero on purpose (see module docstring): population owns
# them, and adding them here bills the same demand twice.
_ACTIVITY_DEFAULTS = {
    "continuous": 0.15,
    "discontinuous": 0.05,
    "industrial": 0.80,
    "road_rail": 0.30,
    "port": 0.70,
    "airport": 0.85,
    "urban_green": 0.05,
    "other_artificial": 0.20,
}

# How badly a given amount of demand degrades speed, by street morphology.
# 1.0 is neutral; road_rail is BELOW 1 because motorway corridor land is where
# traffic flows best, and a corridor crossing it should not be penalised for
# the city it is bypassing.
_FRICTION_DEFAULTS = {
    "continuous": 1.20,
    "discontinuous": 1.00,
    "industrial": 1.00,
    "road_rail": 0.80,
    "port": 1.00,
    "airport": 1.05,
    "urban_green": 0.95,
    "other_artificial": 1.00,
}


def _weights(defaults: dict, prefix: str) -> dict:
    """Defaults with per-bucket env overrides applied.

    A malformed value raises rather than falling back to the default: a weight
    that silently did nothing is precisely the failure this endpoint refuses
    everywhere else (see TrafficModel's extra="forbid"), and a mistuned model
    that looks correctly tuned is worse than a crash on boot.
    """
    resolved = {}
    for bucket in BUCKET_NAMES:
        raw = os.getenv(f"{prefix}{bucket.upper()}")
        if raw is None:
            resolved[bucket] = defaults[bucket]
            continue
        try:
            resolved[bucket] = float(raw)
        except ValueError as exc:
            raise RuntimeError(
                f"{prefix}{bucket.upper()}={raw!r} is not a number"
            ) from exc
    return resolved


ACTIVITY_WEIGHTS = _weights(_ACTIVITY_DEFAULTS, "LAND_COVER_ACTIVITY_")
FRICTION_WEIGHTS = _weights(_FRICTION_DEFAULTS, "LAND_COVER_FRICTION_")

# Catchment for `activity`, as a k-ring at res 7. k=1 is 7 cells ~ 7 km across,
# which is the scale that separated "a warehouse by the motorway" from "an
# industrial basin". Widening it dilutes genuine single-site generators
# (Roissy, Rungis); narrowing it brings back the A6 false positive.
ACTIVITY_RING_RESOLUTION = 7
ACTIVITY_RING_K = int(os.getenv("LAND_COVER_ACTIVITY_RING_K", "1"))

# Quantisation. FRICTION_ZERO is the code meaning "neutral" and must dequantise
# to exactly 1.0, which it does: 1.0 + (128-128) * step.
FRICTION_MIN, FRICTION_MAX = 0.5, 1.5
FRICTION_ZERO = 128
FRICTION_STEP = (FRICTION_MAX - FRICTION_MIN) / 255.0

# Resolutions the traffic solver walks. 8 exists for short urban corridors; the
# coarser ones are aggregated from it.
BASE_RESOLUTION = 8
DERIVED_RESOLUTIONS = (7, 6, 5)


def dequantise_activity(codes: np.ndarray) -> np.ndarray:
    """uint8 -> [0, 1]. Code 0 is exactly 0.0 (absent cell)."""
    return codes.astype(np.float32) * np.float32(1.0 / 255.0)


def dequantise_friction(codes: np.ndarray) -> np.ndarray:
    """uint8 -> [0.5, 1.5]. Code FRICTION_ZERO is exactly 1.0 (absent cell)."""
    return np.float32(1.0) + (
        codes.astype(np.float32) - np.float32(FRICTION_ZERO)
    ) * np.float32(FRICTION_STEP)


def _quantise_activity(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values * 255.0), 0, 255).astype(np.uint8)


def _quantise_friction(values: np.ndarray) -> np.ndarray:
    codes = np.rint((values - 1.0) / FRICTION_STEP) + FRICTION_ZERO
    return np.clip(codes, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #
@dataclass
class LandCoverLayer:
    """One resolution's land-cover scalars, sorted by cell.

    Quantised at rest: this is looked up by merging into the population tables,
    and the population tables are the memory-sensitive part.
    """

    resolution: int
    cells: np.ndarray  # uint64, sorted ascending
    activity_q: np.ndarray  # uint8
    friction_q: np.ndarray  # uint8
    dominant: np.ndarray  # uint8, index into BUCKET_NAMES (explainability only)


@dataclass
class LandCoverStore:
    layers: dict  # {resolution: LandCoverLayer}
    meta: dict

    def layer_for(self, resolution: int) -> Optional[LandCoverLayer]:
        return self.layers.get(resolution)


def _fractions(
    counts: np.ndarray, cells: np.ndarray, pixel_area_km2: float
) -> np.ndarray:
    """Pixel counts -> share of each cell's AREA, per bucket.

    Denominated by the exact H3 cell area rather than by the pixel total, which
    is what lets absent cells mean "no artificial cover" rather than "unknown":
    a cell holding one warehouse reads ~0.02, not 1.0. It also makes the
    parent aggregation a plain sum of counts, since the areas are exact at
    every resolution.
    """
    area = np.asarray(cells_area_km2(cells), dtype=np.float64)
    return (counts * pixel_area_km2 / np.maximum(area, 1e-9)[:, None]).astype(
        np.float32
    )


def _aggregate(
    cells: np.ndarray, counts: np.ndarray, resolution: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sum pixel counts into parent cells at `resolution`."""
    parents = np.asarray(change_resolution(cells, resolution), dtype=np.uint64)
    unique, inverse = np.unique(parents, return_inverse=True)
    inverse = inverse.ravel()
    summed = np.zeros((len(unique), N_BUCKETS), dtype=np.int64)
    for bucket in range(N_BUCKETS):
        summed[:, bucket] = np.bincount(
            inverse, weights=counts[:, bucket], minlength=len(unique)
        ).astype(np.int64)
    return unique, summed


def _smoothed_activity(
    cells7: np.ndarray, fractions7: np.ndarray, activity_weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Activity over a k-ring catchment at res 7 — (cells, activity).

    Returned over the DILATED cell set: a cell with no artificial cover of its
    own still sits in the catchment of its neighbours, and that is the point.
    An industrial estate raises the roads approaching it, not just the roads
    on it.

    Averaged over the FULL disk size (7 cells at k=1), not over the cells
    present, so a lone site surrounded by farmland is diluted exactly as much
    as the geometry says it should be. Dividing by the present-cell count
    instead would make one warehouse in open country score like a city.
    """
    raw = fractions7 @ activity_weights  # per-cell, own composition only

    # grid_disk returns one list per input cell; every list has the same length
    # except at the 12 pentagons per resolution, which have one neighbour
    # fewer. Reshaping would corrupt those, so ride the offsets.
    # It hands back an arro3 LargeList, which numpy cannot take directly.
    import pyarrow as pa

    disk_array = pa.array(grid_disk(cells7, ACTIVITY_RING_K))
    neighbours = np.asarray(disk_array.values, dtype=np.uint64)
    offsets = np.asarray(disk_array.offsets, dtype=np.int64)
    lengths = np.diff(offsets)
    source = np.repeat(np.arange(len(cells7)), lengths)

    # Every neighbour receives this cell's own raw activity, and each target
    # keeps the mean over a full disk.
    targets, inverse = np.unique(neighbours, return_inverse=True)
    inverse = inverse.ravel()
    disk_size = 1 + 3 * ACTIVITY_RING_K * (ACTIVITY_RING_K + 1)
    spread = np.bincount(inverse, weights=raw[source], minlength=len(targets))
    return targets, (spread / disk_size).astype(np.float32)


def _load_store() -> LandCoverStore:
    return load_store(tables.resolve_source(tables.LAND_COVER))


def load_store(path: str | Path) -> LandCoverStore:
    """Build the land-cover store from an explicit parquet path."""
    path = Path(path)
    t0 = time.time()
    table = pq.read_table(path)

    # See engine.py: the `locusgen_*` metadata key is historical and load-bearing,
    # because it is read from files already in the bucket.
    raw_meta = (table.schema.metadata or {}).get(b"locusgen_land_cover")
    if not raw_meta:
        raise RuntimeError(
            f"{path} carries no `locusgen_land_cover` metadata; rebuild it with "
            "scripts/build_land_cover_h3.py (the resolution, the bucket order "
            "and the pixel area live in there and are not guessable from the "
            "rows)."
        )
    meta = json.loads(raw_meta)

    stored_buckets = tuple(meta["buckets"].keys())
    if stored_buckets != BUCKET_NAMES:
        raise RuntimeError(
            "land_cover_h3.parquet bucket order does not match this service: "
            f"file has {stored_buckets}, service expects {BUCKET_NAMES}. "
            "Rebuild the table or fix BUCKET_NAMES — the two are one contract."
        )

    base_resolution = int(meta["resolution"])
    pixel_area_km2 = float(meta["pixel_area_km2"])

    cells = table.column("cell").to_numpy().astype(np.uint64, copy=False)
    counts = np.stack(
        [
            table.column(f"px_{name}").to_numpy().astype(np.int64)
            for name in BUCKET_NAMES
        ],
        axis=1,
    )

    activity_weights = np.array(
        [ACTIVITY_WEIGHTS[name] for name in BUCKET_NAMES], dtype=np.float32
    )
    friction_weights = np.array(
        [FRICTION_WEIGHTS[name] for name in BUCKET_NAMES], dtype=np.float32
    )

    per_resolution = {base_resolution: (cells, counts)}
    for resolution in DERIVED_RESOLUTIONS:
        per_resolution[resolution] = _aggregate(cells, counts, resolution)

    # Activity is computed ONCE, at its own fixed physical scale, and then
    # shared with every resolution. It describes a real catchment; it must not
    # change because the solver happened to pick a coarser walk.
    cells7, counts7 = per_resolution[ACTIVITY_RING_RESOLUTION]
    fractions7 = _fractions(counts7, cells7, pixel_area_km2)
    activity_cells, activity_values = _smoothed_activity(
        cells7, fractions7, activity_weights
    )

    layers = {}
    for resolution, (res_cells, res_counts) in per_resolution.items():
        fractions = _fractions(res_counts, res_cells, pixel_area_km2)

        # Friction is the area-weighted mean over the cell, with unbuilt land
        # contributing exactly 1.0 — so a cell that is 5% industrial reads
        # 1.0, not 1.0-times-something.
        artificial = fractions.sum(axis=1)
        friction = fractions @ friction_weights + (1.0 - artificial)

        activity = _project_activity(
            res_cells, resolution, activity_cells, activity_values
        )

        dominant = np.where(
            res_counts.sum(axis=1) > 0,
            res_counts.argmax(axis=1),
            0,
        ).astype(np.uint8)

        layers[resolution] = LandCoverLayer(
            resolution=resolution,
            cells=res_cells,
            activity_q=_quantise_activity(activity),
            friction_q=_quantise_friction(friction),
            dominant=dominant,
        )

    summary = ", ".join(
        f"res{r}={len(layer.cells):,}"
        for r, layer in sorted(layers.items(), reverse=True)
    )
    log.warning(f"Land cover H3 store loaded: {summary} in {time.time() - t0:.1f}s")
    return LandCoverStore(layers=layers, meta=meta)


def _project_activity(
    cells: np.ndarray,
    resolution: int,
    activity_cells: np.ndarray,
    activity_values: np.ndarray,
) -> np.ndarray:
    """Res-7 catchment activity, carried to `resolution`'s cell set.

    Finer than 7: take the res-7 ancestor's value — the catchment is a 7 km
    fact, so every child of a cell shares it.
    Coarser than 7: average the res-7 descendants that carry a value, over the
    full descendant count, so a coarse cell holding one industrial res-7 patch
    is diluted rather than promoted.
    """
    if resolution >= ACTIVITY_RING_RESOLUTION:
        probe = (
            cells
            if resolution == ACTIVITY_RING_RESOLUTION
            else np.asarray(
                change_resolution(cells, ACTIVITY_RING_RESOLUTION), dtype=np.uint64
            )
        )
        index = np.searchsorted(activity_cells, probe)
        clipped = np.minimum(index, len(activity_cells) - 1)
        hit = activity_cells[clipped] == probe
        return np.where(hit, activity_values[clipped], 0.0).astype(np.float32)

    # Coarser than the ring resolution: aggregate the descendants.
    parents = np.asarray(change_resolution(activity_cells, resolution), dtype=np.uint64)
    index = np.searchsorted(cells, parents)
    clipped = np.minimum(index, len(cells) - 1)
    hit = cells[clipped] == parents
    summed = np.bincount(
        clipped[hit], weights=activity_values[hit], minlength=len(cells)
    )
    # Number of res-7 cells inside one cell at this resolution.
    descendants = 7 ** (ACTIVITY_RING_RESOLUTION - resolution)
    return (summed / descendants).astype(np.float32)


_store: Optional[LandCoverStore] = None
_load_lock = threading.Lock()


def get_store_sync() -> LandCoverStore:
    global _store
    if _store is None:
        with _load_lock:
            if _store is None:
                _store = _load_store()
    return _store


def try_get_store_sync() -> Optional[LandCoverStore]:
    """The store, or None if it cannot be loaded.

    The traffic model must keep answering without land cover — the table is an
    enrichment over a global population model, and it only covers Europe
    anyway. A missing file degrades to the population-only numbers, which are
    exactly what `clc_weight: 0` produces.
    """
    try:
        return get_store_sync()
    except Exception as exc:
        log.warning(
            f"Land cover H3 store unavailable ({exc}); traffic runs without it."
        )
        return None
