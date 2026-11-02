#!/usr/bin/env python3
"""
Build the H3 population-density reference parquet behind the urban-traffic
model (`POST /traffic/speed-factor`, urban_traffic/engine.py).

SOURCE
    Kontur Population, global, H3 **resolution 8** population counts.
    https://data.humdata.org/dataset/kontur-population-dataset
    Licence: Creative Commons Attribution 4.0 (CC BY) — attribution is a
    licence condition, and is carried in the API response's `attribution`
    field. A fusion of GHSL, Meta, Microsoft Buildings, Copernicus Global
    Land Service Land Cover and OpenStreetMap.

WHY RESOLUTION 7 AND NOT 8
    The consumer walks the corridor along a **crow-fly** line, which is only
    an approximation of the road a vehicle will actually drive. Res 8 hexes
    (0.74 km²) would be precise about a line that is itself imprecise: the
    real road leaves the sampled hexes constantly. Res 7 (5.16 km², 1.41 km
    edge) is coarse enough that the crow-fly line and the real road stay
    inside mostly the same cells. Aggregating 8 -> 7 also shrinks the table
    ~7x, which is what lets the whole thing sit in RAM as numpy arrays.

WHY THE GEOMETRY IS NEVER READ
    A GeoPackage is a SQLite database, and its attribute table is a plain
    SQLite table. All 6.7 GB of the decompressed file is the hexagon polygon
    blobs — which we do not need, because the H3 index already IS the
    geometry. `sqlite_scan` with a projection of (h3, population) skips them
    entirely. Reading this through a spatial driver instead would cost
    minutes and gigabytes of RAM for data that is thrown away.

OUTPUT SCHEMA
    cell        UBIGINT  H3 index at POPH3_RES, **sorted ascending**
    population  FLOAT    total inhabitants in the cell
    density     FLOAT    inhabitants per km2 (exact per-cell H3 area)

    `cell` sorting is LOAD-BEARING: the service looks cells up with
    `np.searchsorted` over this column, which is only correct on sorted
    input. The self-checks below assert it.

    Parquet key-value metadata under the `locusgen_population` key carries
    {resolution, floor_density, reference_density, cell_count,
    total_population, source, built_at}. It rides *inside* the parquet rather
    than in a sidecar JSON so there is exactly one object to upload and no way
    for the pair to drift. The two density anchors define what 0.0 and 1.0
    mean, so they must travel with the data that produced them.

    The service derives res 6 and res 5 tables from this one at load time,
    recomputing their anchors at the same quantiles — coarser cells average
    the tail away, so inherited anchors would misread badly.

RUN
    myenv/bin/python scripts/build_population_h3.py

    Raw inputs are read from POPH3_RAW if present, otherwise downloaded and
    decompressed there (2.4 GB compressed, 6.7 GB decompressed — both kept,
    so a re-run is cheap).

THEN UPLOAD
    gcloud storage cp data/population_h3.parquet \
        gs://$GCS_BUCKET_NAME/open-data/population/population_h3.parquet
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
SOURCE_NAME = "Kontur Population 2023-11-01 (CC BY 4.0)"
SOURCE_URL = (
    "https://geodata-eu-central-1-kontur-public.s3.eu-central-1.amazonaws.com"
    "/kontur_datasets/kontur_population_20231101.gpkg.gz"
)
GPKG_TABLE = "population"

RAW_DIR = Path(os.environ.get("POPH3_RAW", "/tmp/poph3/raw"))
OUT_PATH = Path(
    os.environ.get(
        "POPH3_OUT",
        Path(__file__).resolve().parent.parent / "data" / "population_h3.parquet",
    )
)
RESOLUTION = int(os.environ.get("POPH3_RES", "7"))

# The score is a log-scale index between TWO data-derived anchors.
#
# High anchor -> 1.0. Population density is power-law distributed, so the
# *maximum* is a terrible reference: a handful of extreme cells would push
# every ordinary city to ~0.1 and the score would stop discriminating.
#
# P99.99 rather than P99.9 because P99.9 saturated too early: Paris (27,000/km2),
# Paris 11e (36,800) and the densest cell on Earth (46,400) all clipped to 1.0,
# and Lille at 9,838 scored 0.972 — indistinguishable from Paris despite being
# ~3x less dense. At P99.99 Lille reads 0.730 and only genuine megacity cores
# reach 1.0.
REFERENCE_QUANTILE = float(os.environ.get("POPH3_REF_QUANTILE", "0.9999"))

# Low anchor -> 0.0. Without it the index is anchored at zero inhabitants,
# which sounds right and is not: on a log scale the MEDIAN inhabited hex on
# Earth (~11/km2) then lands at 0.27, so empty countryside reads as a third of
# the way to Paris and the usable range collapses into 0.3-1.0.
#
# P90 rather than P50 because the score is read at THREE resolutions, and a
# res-5 cell (253 km2) averages a village into its surroundings: with a P50
# floor the same Creuse countryside scored 0.049 at res 7 but 0.420 at res 5,
# purely because the model got coarser. A P90 floor puts genuine countryside
# below the floor at every resolution, so it clips to 0 consistently.
#
# This does NOT remove the resolution effect for mid-size towns — a res-5 cell
# around Saint-Quentin really does average 3,014/km2 down to 319 — and no
# anchor can, because that part is true spatial averaging rather than
# calibration. It is arguably right anyway: a long corridor bypasses the town
# rather than crossing its centre.
FLOOR_QUANTILE = float(os.environ.get("POPH3_FLOOR_QUANTILE", "0.9"))

# Sanity bounds for the self-checks. World population is ~8.0e9; Kontur models
# it from buildings and land cover, so it will not match a census exactly, but
# an order-of-magnitude miss means the aggregation is wrong.
MIN_TOTAL_POPULATION = 7.0e9
MAX_TOTAL_POPULATION = 9.0e9


def log(msg: str = "") -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Raw input
# --------------------------------------------------------------------------- #
def ensure_raw() -> Path:
    """Local path to the decompressed .gpkg, fetching/decompressing as needed."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    gz_path = RAW_DIR / Path(SOURCE_URL).name
    gpkg_path = gz_path.with_suffix("")  # strip .gz

    if gpkg_path.exists():
        log(f"  using cached {gpkg_path} ({gpkg_path.stat().st_size / 1e9:.1f} GB)")
        return gpkg_path

    if not gz_path.exists():
        log(f"  downloading {SOURCE_URL}")
        log("  (2.4 GB — this is the slow part)")
        tmp = gz_path.with_suffix(".gz.part")
        urllib.request.urlretrieve(SOURCE_URL, tmp)
        tmp.rename(gz_path)
    log(f"  decompressing {gz_path.name} -> {gpkg_path.name}")
    tmp = gpkg_path.with_suffix(".part")
    with gzip.open(gz_path, "rb") as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
    tmp.rename(gpkg_path)
    log(f"  decompressed ({gpkg_path.stat().st_size / 1e9:.1f} GB)")
    return gpkg_path


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("INSTALL sqlite; LOAD sqlite")
    # The h3 community extension is needed HERE ONLY, offline. The service
    # uses the `h3` Python package at runtime and never loads this.
    con.execute("INSTALL h3 FROM community; LOAD h3")
    return con


def assert_source_shape(con: duckdb.DuckDBPyConnection, gpkg: Path) -> None:
    """Fail loudly if the GeoPackage is not shaped the way we expect.

    Kontur could rename a column or a layer in a future release; guessing
    would produce a silently empty or wrong table rather than an error.
    """
    tables = {
        r[0]
        for r in con.execute(
            f"SELECT name FROM sqlite_scan('{gpkg}', 'sqlite_master') WHERE type='table'"
        ).fetchall()
    }
    if GPKG_TABLE not in tables:
        sys.exit(f"FATAL: table '{GPKG_TABLE}' not in {gpkg}; found {sorted(tables)}")

    cols = {
        r[0]
        for r in con.execute(
            f"DESCRIBE SELECT * FROM sqlite_scan('{gpkg}', '{GPKG_TABLE}')"
        ).fetchall()
    }
    missing = {"h3", "population"} - cols
    if missing:
        sys.exit(f"FATAL: {GPKG_TABLE} is missing column(s) {sorted(missing)}; has {sorted(cols)}")
    log(f"  source shape OK: {GPKG_TABLE}({', '.join(sorted(cols))})")


def aggregate(con: duckdb.DuckDBPyConnection, gpkg: Path) -> pa.Table:
    """res-8 rows -> res-N cells, summing population. Geometry never touched."""
    con.execute(
        f"""
        CREATE TABLE agg AS
        SELECT
            h3_cell_to_parent(h3_string_to_h3(h3), {RESOLUTION}) AS cell,
            SUM(population)                                      AS population
        FROM sqlite_scan('{gpkg}', '{GPKG_TABLE}')
        WHERE h3 IS NOT NULL AND population IS NOT NULL
        GROUP BY 1
        """
    )
    src_rows = con.execute(
        f"SELECT count(*) FROM sqlite_scan('{gpkg}', '{GPKG_TABLE}')"
    ).fetchone()[0]
    agg_rows = con.execute("SELECT count(*) FROM agg").fetchone()[0]
    log(f"  {src_rows:,} res-8 rows -> {agg_rows:,} res-{RESOLUTION} cells")

    # Exact per-cell area rather than the resolution average: H3 cells vary a
    # few percent in area with latitude, and density is what we normalise on.
    return con.execute(
        """
        SELECT
            cell,
            CAST(population AS FLOAT)                              AS population,
            CAST(population / h3_cell_area(cell, 'km^2') AS FLOAT) AS density
        FROM agg
        ORDER BY cell
        """
    ).fetch_arrow_table()


def density_anchors(con: duckdb.DuckDBPyConnection) -> tuple[float, float]:
    """(floor_density, reference_density) — the 0.0 and 1.0 ends of the index.

    The whole distribution is printed, not just the two chosen values, because
    these are the numbers that decide whether the scores feel right — anyone
    retuning them needs to see the shape they are cutting.
    """
    qs = sorted({0.5, 0.9, 0.99, 0.999, 0.9999, FLOOR_QUANTILE, REFERENCE_QUANTILE})
    populated = (
        "(SELECT population / h3_cell_area(cell,'km^2') AS density "
        " FROM agg WHERE population > 0)"
    )
    row = con.execute(
        "SELECT "
        + ", ".join(f"quantile_cont(density, {q})" for q in qs)
        + f", max(density) FROM {populated}"
    ).fetchone()

    log("  density distribution over populated cells (inhabitants/km2):")
    for q, v in zip(qs, row):
        marker = ""
        if q == FLOOR_QUANTILE:
            marker = "  <- floor  (score 0.0)"
        if q == REFERENCE_QUANTILE:
            marker = "  <- reference (score 1.0)"
        log(f"    {'p' + format(q * 100, 'g'):>8s}  {v:12,.1f}{marker}")
    log(f"    {'max':>8s}  {row[-1]:12,.1f}")

    by_q = dict(zip(qs, row))
    return float(by_q[FLOOR_QUANTILE]), float(by_q[REFERENCE_QUANTILE])


# --------------------------------------------------------------------------- #
# Self-checks — a bad build must fail here, not in production
# --------------------------------------------------------------------------- #
def self_check(table: pa.Table, floor: float, ref: float) -> None:
    import h3
    import numpy as np

    def normalise(d: float) -> float:
        lo, hi = np.log1p(floor), np.log1p(ref)
        return float(np.clip((np.log1p(d) - lo) / (hi - lo), 0.0, 1.0))

    cells = table.column("cell").to_numpy()
    population = table.column("population").to_numpy()
    density = table.column("density").to_numpy()

    total = float(population.sum())
    log(f"  total population: {total / 1e9:.2f} B")
    if not MIN_TOTAL_POPULATION <= total <= MAX_TOTAL_POPULATION:
        sys.exit(
            f"FATAL: total population {total:,.0f} outside "
            f"[{MIN_TOTAL_POPULATION:,.0f}, {MAX_TOTAL_POPULATION:,.0f}] — "
            "the aggregation is wrong"
        )

    # searchsorted in the service requires this exact property.
    if not np.all(cells[1:] > cells[:-1]):
        sys.exit("FATAL: `cell` is not strictly increasing — searchsorted would misread it")
    log(f"  cell column strictly increasing and unique ({len(cells):,} rows)")

    def lookup(lat: float, lng: float) -> float:
        cell = h3.latlng_to_cell(lat, lng, RESOLUTION)
        idx = np.searchsorted(cells, np.uint64(h3.str_to_int(cell)))
        if idx >= len(cells) or cells[idx] != np.uint64(h3.str_to_int(cell)):
            return 0.0
        return float(density[idx])

    paris = lookup(48.8606, 2.3376)  # Louvre, Paris 1er
    log(f"  Paris 1er density: {paris:,.0f} /km2 (normalised {normalise(paris):.3f})")
    if paris < 10_000:
        sys.exit(f"FATAL: Paris 1er reads {paris:,.0f}/km2 — expected > 10,000")

    atlantic = lookup(30.0, -40.0)  # mid-Atlantic, must be absent
    log(f"  mid-Atlantic density: {atlantic:,.0f} /km2 (normalised {normalise(atlantic):.3f})")
    if atlantic != 0.0:
        sys.exit(f"FATAL: mid-Atlantic reads {atlantic}/km2 — expected no cell")

    # The calibration check the anchors exist for: sparse countryside must sit
    # near 0, not a third of the way to Paris.
    creuse = lookup(46.09, 1.87)  # rural Creuse, France
    log(f"  rural Creuse density: {creuse:,.0f} /km2 (normalised {normalise(creuse):.3f})")
    if normalise(creuse) > 0.25:
        sys.exit(
            f"FATAL: rural Creuse normalises to {normalise(creuse):.3f} — expected "
            "< 0.25. The floor anchor is too low and the index is compressed."
        )


# --------------------------------------------------------------------------- #
def main() -> None:
    t0 = time.time()
    log("=== build_population_h3 ===")
    log(f"resolution : {RESOLUTION}")
    log(f"output     : {OUT_PATH}")
    log()

    log("[1/5] raw input")
    gpkg = ensure_raw()

    log("[2/5] source shape")
    con = connect()
    assert_source_shape(con, gpkg)

    log(f"[3/5] aggregating res-8 -> res-{RESOLUTION}")
    t = time.time()
    table = aggregate(con, gpkg)
    log(f"  done in {time.time() - t:.0f}s")

    log("[4/5] density anchors")
    floor, ref = density_anchors(con)

    log("[5/5] self-checks")
    self_check(table, floor, ref)

    meta = {
        "resolution": RESOLUTION,
        "floor_density": floor,
        "reference_density": ref,
        "cell_count": table.num_rows,
        "total_population": float(table.column("population").to_numpy().sum()),
        "source": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    table = table.replace_schema_metadata(
        {"locusgen_population": json.dumps(meta)}
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, OUT_PATH, compression="zstd")

    log()
    log("=== SUMMARY ===")
    for key, value in meta.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            rendered = str(value)
        else:
            rendered = f"{value:,.1f}" if isinstance(value, float) else f"{value:,}"
        log(f"  {key:18s} {rendered}")
    log(f"  {'output size':18s} {OUT_PATH.stat().st_size / 1e6:,.1f} MB")
    log(f"  {'elapsed':18s} {time.time() - t0:.0f}s")
    log()
    log("Upload with:")
    log(f"  gcloud storage cp {OUT_PATH} \\")
    log("      gs://$GCS_BUCKET_NAME/open-data/population/population_h3.parquet")


if __name__ == "__main__":
    main()
