#!/usr/bin/env python3
"""
Tune the land-cover weights behind the urban-traffic model, without
restarting anything.

WHAT IT IS FOR
    The 16 weights in api/services/land_cover.py decide how much each Corine
    class slows a corridor at rush hour. They are a CALIBRATION from a handful
    of hand-checked places, not a measurement, and they will be wrong in ways
    that only show up on real geography. This prints the whole calibration at
    once — every control point, before and after — so a change can be judged
    on its consequences rather than on whether the number feels right.

WHY A SINGLE NUMBER IS ALWAYS MISLEADING HERE
    A weight's effect is its value times HOW MUCH OF EUROPE wears that class,
    and the two are wildly out of proportion. `discontinuous` covers 69% of all
    artificial land, so at friction 1.05 — the most timid non-neutral value in
    the table — it produces 65% of all friction deviation on the continent,
    three times what `continuous` produces at 1.35. Meanwhile `port` at 1.00
    could be moved to 2.0 and change almost nothing outside a port.

    So the LEVERAGE table below is printed next to the weights, always. Read
    both or you will spend an afternoon tuning a class that covers 0.5% of the
    map.

RUN
    myenv/bin/python scripts/tune_land_cover_weights.py
    myenv/bin/python scripts/tune_land_cover_weights.py \
        --friction discontinuous=1.0 --activity industrial=0.7

    Needs the two H3 tables. Point at local copies with LAND_COVER_H3_PATH and
    POPULATION_H3_PATH, or let them come from GCS.

THEN DEPLOY
    Nothing here writes anything. A calibration you like ships as environment
    variables, printed at the end ready to paste:

        LAND_COVER_FRICTION_DISCONTINUOUS=1.0
        LAND_COVER_ACTIVITY_INDUSTRIAL=0.7

    Set them on the LocusGen service and restart it. Same numbers, no rebuild
    of the parquet — the table stores raw pixel counts precisely so that
    retuning never means re-running the build.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from h3.api import basic_int as h3  # noqa: E402
from h3ronpy import cells_area_km2, change_resolution, grid_disk  # noqa: E402

from urban_traffic import land_cover as lc  # noqa: E402
from urban_traffic.engine import (  # noqa: E402
    MAX_SLOWDOWN,
    get_store_sync as population_store,
)

# Each control point is a place the model has been WRONG about, or a place it
# must not become wrong about. The second kind matters as much: a calibration
# that fixes Roissy by making open countryside congested has not helped.
#
# `guard` is what the point exists to protect:
#   "fix"     — was wrong, must move
#   "hold"    — was right, must not move
#   "order"   — must stay on the correct side of another point
CONTROL_POINTS = [
    ("Roissy CDG", 49.0097, 2.5479, "fix"),
    ("Rungis MIN", 48.7480, 2.3560, "fix"),
    ("ZI Venissieux", 45.7000, 4.8900, "order"),
    ("Le Vesinet (pavillon.)", 48.8930, 2.1300, "order"),
    ("Port de Gennevilliers", 48.9350, 2.2960, "fix"),
    ("La Defense (bureaux)", 48.8920, 2.2380, "fix"),
    ("Bourges centre", 47.0840, 2.3960, "fix"),
    ("Bordeaux Le Bouscat", 44.8569, -0.6229, "fix"),
    ("Bordeaux Talence", 44.7847, -0.5745, "fix"),
    ("Paris 11e", 48.8580, 2.3780, "hold"),
    ("A6 rase campagne", 47.8500, 3.5500, "hold"),
    ("A10 Beauce (vide)", 48.2500, 1.7000, "hold"),
    ("Creuse rurale", 46.0900, 1.8700, "hold"),
]

# ZI Venissieux must stay BELOW Le Vesinet: an industrial estate does not drive
# like a villa suburb, and the population-only model had them the wrong way
# round. This is the ordering the whole feature was built to fix, so it is
# asserted rather than eyeballed.
ORDERING = [("ZI Venissieux", "Le Vesinet (pavillon.)")]


def parse_overrides(pairs: list[str], valid: tuple) -> dict:
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            sys.exit(f"FATAL: expected bucket=value, got {pair!r}")
        bucket, _, raw = pair.partition("=")
        if bucket not in valid:
            sys.exit(f"FATAL: unknown bucket {bucket!r}; known: {', '.join(valid)}")
        try:
            out[bucket] = float(raw)
        except ValueError:
            sys.exit(f"FATAL: {raw!r} is not a number")
    return out


def load_counts() -> tuple[np.ndarray, np.ndarray, float]:
    """(res-8 cells, per-bucket pixel counts, pixel area) straight from parquet.

    Read raw rather than through the store, because the store has already
    collapsed the counts into quantised scalars using the CURRENT weights —
    which is exactly what this script needs to vary.
    """
    path = os.getenv("LAND_COVER_H3_PATH")
    path = Path(path) if path else lc._resolve_source()
    table = pq.read_table(path)
    import json

    meta = json.loads(table.schema.metadata[b"locusgen_land_cover"])
    cells = table.column("cell").to_numpy().astype(np.uint64)
    counts = np.stack(
        [table.column(f"px_{n}").to_numpy().astype(np.int64) for n in lc.BUCKET_NAMES],
        axis=1,
    )
    return cells, counts, float(meta["pixel_area_km2"])


def scalars_at(
    cells8: np.ndarray,
    counts8: np.ndarray,
    pixel_area: float,
    activity_w: dict,
    friction_w: dict,
    points: list,
) -> list:
    """(activity, friction) at each control point, for one weight set.

    Mirrors services/land_cover.py exactly — friction from the res-8 cell's own
    composition, activity from the res-7 k=1 disk — because a tuning tool that
    models the model rather than the code is worth nothing.
    """
    a_vec = np.array([activity_w[n] for n in lc.BUCKET_NAMES], dtype=np.float64)
    f_vec = np.array([friction_w[n] for n in lc.BUCKET_NAMES], dtype=np.float64)

    def fractions(cells, counts):
        area = np.asarray(cells_area_km2(cells), dtype=np.float64)
        return counts * pixel_area / np.maximum(area, 1e-9)[:, None]

    # Friction: res 8, own composition.
    frac8 = fractions(cells8, counts8)
    friction8 = frac8 @ f_vec + (1.0 - frac8.sum(axis=1))

    # Activity: res 7, spread over a k=1 disk.
    parents = np.asarray(change_resolution(cells8, 7), dtype=np.uint64)
    cells7, inverse = np.unique(parents, return_inverse=True)
    counts7 = np.zeros((len(cells7), len(lc.BUCKET_NAMES)), dtype=np.int64)
    for bucket in range(len(lc.BUCKET_NAMES)):
        counts7[:, bucket] = np.bincount(
            inverse.ravel(), weights=counts8[:, bucket], minlength=len(cells7)
        ).astype(np.int64)
    raw7 = fractions(cells7, counts7) @ a_vec

    import pyarrow as pa

    disk = pa.array(grid_disk(cells7, lc.ACTIVITY_RING_K))
    neighbours = np.asarray(disk.values, dtype=np.uint64)
    lengths = np.diff(np.asarray(disk.offsets, dtype=np.int64))
    source = np.repeat(np.arange(len(cells7)), lengths)
    targets, inv = np.unique(neighbours, return_inverse=True)
    disk_size = 1 + 3 * lc.ACTIVITY_RING_K * (lc.ACTIVITY_RING_K + 1)
    activity7 = (
        np.bincount(inv.ravel(), weights=raw7[source], minlength=len(targets))
        / disk_size
    )

    out = []
    for _, lat, lng, _ in points:
        cell8 = np.uint64(h3.latlng_to_cell(lat, lng, 8))
        index = np.searchsorted(cells8, cell8)
        friction = (
            float(friction8[index])
            if index < len(cells8) and cells8[index] == cell8
            else 1.0
        )
        cell7 = np.uint64(h3.latlng_to_cell(lat, lng, 7))
        index = np.searchsorted(targets, cell7)
        activity = (
            float(activity7[index])
            if index < len(targets) and targets[index] == cell7
            else 0.0
        )
        out.append((activity, friction))
    return out


def leverage(counts: np.ndarray, activity_w: dict, friction_w: dict) -> None:
    """Share of Europe's artificial land per bucket, and what it actually moves.

    The reason this is printed on every run: without it, tuning `port` looks as
    consequential as tuning `discontinuous`, and it is 138x less so.
    """
    total = counts.sum(axis=0)
    share = 100 * total / total.sum()

    act = np.array([activity_w[n] for n in lc.BUCKET_NAMES]) * total
    fri = np.abs(np.array([friction_w[n] for n in lc.BUCKET_NAMES]) - 1.0) * total

    print(
        f"\n{'bucket':18s} {'% of built land':>15s} {'activity w':>11s} "
        f"{'-> % of act':>12s} {'friction w':>11s} {'-> % of fri':>12s}"
    )
    print("-" * 84)
    for i, name in sorted(
        enumerate(lc.BUCKET_NAMES), key=lambda kv: -share[kv[0]]
    ):
        print(
            f"{name:18s} {share[i]:14.1f}% {activity_w[name]:11.2f} "
            f"{100 * act[i] / max(act.sum(), 1e-9):11.1f}% {friction_w[name]:11.2f} "
            f"{100 * fri[i] / max(fri.sum(), 1e-9):11.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune the land-cover weights and see every control point move.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="example: --friction discontinuous=1.0 --activity industrial=0.7",
    )
    parser.add_argument(
        "--activity", action="append", metavar="BUCKET=VALUE",
        help="override a trip-generation weight (0-1)",
    )
    parser.add_argument(
        "--friction", action="append", metavar="BUCKET=VALUE",
        help="override a street-morphology weight (1.0 = neutral)",
    )
    args = parser.parse_args()

    activity_over = parse_overrides(args.activity, lc.BUCKET_NAMES)
    friction_over = parse_overrides(args.friction, lc.BUCKET_NAMES)
    changed = bool(activity_over or friction_over)

    base_activity, base_friction = dict(lc.ACTIVITY_WEIGHTS), dict(lc.FRICTION_WEIGHTS)
    new_activity = {**base_activity, **activity_over}
    new_friction = {**base_friction, **friction_over}

    cells8, counts8, pixel_area = load_counts()
    leverage(counts8, new_activity, new_friction)

    population = population_store()
    from urban_traffic.engine import point_density

    pop = [
        point_density(population, lat, lng, 7)["normalized"]
        for _, lat, lng, _ in CONTROL_POINTS
    ]
    current = scalars_at(
        cells8, counts8, pixel_area, base_activity, base_friction, CONTROL_POINTS
    )
    candidate = (
        scalars_at(
            cells8, counts8, pixel_area, new_activity, new_friction, CONTROL_POINTS
        )
        if changed
        else current
    )

    def factor(norm: float, activity: float, friction: float) -> float:
        demand = norm + activity - norm * activity
        return 1.0 - MAX_SLOWDOWN * min(friction * demand, 1.0)

    print(
        f"\n{'control point':24s} {'guard':>6s} {'pop only':>9s} {'current':>9s}"
        + (f" {'candidate':>10s} {'delta':>7s}" if changed else "")
    )
    print("-" * (50 + (18 if changed else 0)))
    results = {}
    for (name, _, _, guard), norm, (a0, f0), (a1, f1) in zip(
        CONTROL_POINTS, pop, current, candidate
    ):
        bare = 1.0 - MAX_SLOWDOWN * norm
        now, cand = factor(norm, a0, f0), factor(norm, a1, f1)
        results[name] = cand
        line = f"{name:24s} {guard:>6s} {bare:9.3f} {now:9.3f}"
        if changed:
            line += f" {cand:10.3f} {cand - now:+7.3f}"
        print(line)

    print()
    for worse, better in ORDERING:
        ok = results[worse] < results[better]
        print(
            f"  ordering {worse} ({results[worse]:.3f}) < {better} "
            f"({results[better]:.3f}): {'OK' if ok else 'BROKEN'}"
        )
    for name, _, _, guard in CONTROL_POINTS:
        if guard == "hold" and results[name] < 0.90 and name != "Paris 11e":
            print(f"  WARNING: {name} is a 'hold' point and dropped to {results[name]:.3f}")

    if changed:
        print("\nShip this calibration with:")
        for bucket, value in sorted(activity_over.items()):
            print(f"  LAND_COVER_ACTIVITY_{bucket.upper()}={value:g}")
        for bucket, value in sorted(friction_over.items()):
            print(f"  LAND_COVER_FRICTION_{bucket.upper()}={value:g}")
        print("(set on the LocusGen service and restart — no parquet rebuild)")


if __name__ == "__main__":
    main()
