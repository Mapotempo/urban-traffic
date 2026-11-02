#!/usr/bin/env python3
"""
Build the H3 land-cover reference parquet behind the urban-traffic model
(`POST /traffic/speed-factor`, urban_traffic/engine.py).

WHY THIS EXISTS
    The traffic model's only spatial signal is population density, which
    measures where people SLEEP. It is blind to where they GO. Roissy CDG has
    ~181 inhabitants/km2, normalises to 0.000 and is therefore reported as
    free-flowing countryside at 08:00; Rungis, the largest freight generator
    in Ile-de-France, reads as a mild suburb. Population also cannot tell a
    villa suburb from an industrial estate at the same density — it ranked
    Le Vesinet (0.668) as WORSE than ZI Venissieux (0.707), which is backwards.

    Corine Land Cover knows what is actually on the ground. This script joins
    it to the H3 grid the model already walks, so the runtime pays nothing for
    it (see WHY OFFLINE below).

WHY OFFLINE, AND WHY THIS IS THE WHOLE POINT
    The raster is 46000 x 65000 int8 at 100 m — 3 GB decompressed. LocusGen
    keeps only a rasterio handle for it (app.py) and reads points on demand at
    a measured **14.9 us/point**. The traffic model's budget is 60M samples,
    so sampling the raster live would cost ~15 MINUTES per request. It is not
    a matter of optimising the read; the raster can never be on the hot path.

    Pre-binning to H3 moves the cost to build time and makes the runtime
    lookup free: the service already does one `np.searchsorted` per cell for
    population, and these columns ride on the SAME sorted `cell` array and the
    SAME index. Zero extra searches — which is why the output must be a UNION
    with the population cells, not a left join. An airport hex has no
    residents and is absent from Kontur; dropping it would discard exactly the
    case this exists to fix.

WHY RESOLUTION 8
    It is where both datasets are native. Kontur publishes at res 8, and a
    res-8 cell (0.737 km2) holds ~74 CLC pixels — enough for a stable
    composition vector. Res 9 would be false precision: the model walks a
    crow-fly line, and at 0.1 km2 that line starts sampling parks and rivers
    the real road goes around.

    The service derives res 7/6/5 from this table at load by summing pixel
    counts into parent cells, exactly as it already derives coarse population
    tables.

WHAT IS STORED, AND WHAT IS NOT
    Raw PIXEL COUNTS per bucket, not the weights or the derived scalars.

    Counts aggregate to a parent by plain summation, which is what makes the
    load-time derivation to res 7/6/5 trivially correct. Fractions would not:
    coarsening a mean of fractions needs child areas, and cells with no
    artificial pixels are absent from this table by design, so the denominator
    would be wrong. The service divides by the EXACT H3 cell area instead, so
    an absent cell contributes 0 with a correct denominator and needs no
    special case.

    Storing counts also keeps the weights (how congesting is an airport?)
    where they belong — in the service, tunable per request — instead of
    baking a calibration into a 3-minute build.

    Only the 11 artificial CLC classes are counted. Everything else (farmland,
    forest, water) contributes no traffic and no road friction; it is implied
    by `cell_area - artificial_area` and costs nothing to store.

OUTPUT SCHEMA
    cell                UBIGINT  H3 index at LCH3_RES, **sorted ascending**
    px_continuous       USMALLINT  111 continuous urban fabric
    px_discontinuous    USMALLINT  112 discontinuous urban fabric
    px_industrial       USMALLINT  121 industrial or commercial units
    px_road_rail        USMALLINT  122 road and rail networks and associated land
    px_port             USMALLINT  123 port areas
    px_airport          USMALLINT  124 airports
    px_urban_green      USMALLINT  141 green urban areas + 142 sport/leisure
    px_other_artificial USMALLINT  131 mineral extraction + 132 dump + 133 construction

    `cell` sorting is LOAD-BEARING: the service looks cells up with
    `np.searchsorted`, which is only correct on sorted input. The self-checks
    assert it.

    Parquet key-value metadata under `locusgen_land_cover` carries
    {resolution, buckets, pixel_area_km2, cell_count, artificial_km2, source,
    built_at}. `buckets` is the ORDERED bucket->CLC-codes mapping; the service
    asserts its own table matches, so a bucket cannot be renamed or reordered
    on one side only.

RUN
    myenv/bin/python scripts/build_land_cover_h3.py

    LCH3_BBOX="minlon,minlat,maxlon,maxlat" restricts the scan to a test
    region (a France-only build takes ~20 s instead of ~4 min) — for
    iterating on the script, never for a build you intend to upload.

THEN UPLOAD
    gcloud storage cp data/land_cover_h3.parquet \
        gs://$GCS_BUCKET_NAME/open-data/land-cover/land_cover_h3.parquet
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from pyproj import CRS, Transformer
from rasterio.windows import Window

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
SOURCE_NAME = "Copernicus Corine Land Cover 2018 (100 m)"
SOURCE_URL = "https://land.copernicus.eu/pan-european/corine-land-cover/clc2018"

RASTER_PATH = Path(
    os.environ.get(
        "LCH3_RASTER",
        Path(os.environ.get("GEOSPATIAL_CACHE_DIR", "/tmp/optim-geo-cache"))
        / "land-cover.tif",
    )
)
RASTER_GCS_PATH = "open-data/geospatial/land-cover.tif"

OUT_PATH = Path(
    os.environ.get(
        "LCH3_OUT",
        Path(__file__).resolve().parent.parent / "data" / "land_cover_h3.parquet",
    )
)
RESOLUTION = int(os.environ.get("LCH3_RES", "8"))

# Rows read per pass. The raster is tiled 128x128, so this must be a multiple
# of 128 or every strip re-reads a partial tile row. 1280 rows x 65000 cols is
# ~83 MB of int8 per strip — small enough to stay comfortably in cache-friendly
# territory, large enough that the 36 passes have no meaningful per-pass cost.
BLOCK_ROWS = int(os.environ.get("LCH3_BLOCK_ROWS", "1280"))

# ── buckets ─────────────────────────────────────────────────────────────────
# CLC grid codes (1-44), NOT the 111/112/121 nomenclature codes. This raster
# stores the grid code, which is what CLC_WEIGHTS in core/clustering.py already
# assumes.
#
# Order is part of the contract: it is written into the parquet metadata and
# the service asserts against it. Appending a bucket is safe; reordering or
# renaming one is a rebuild.
#
# The grouping is by TRAFFIC BEHAVIOUR, not by CLC's own hierarchy. Port and
# airport stay separate from `industrial` because they generate very different
# volumes; mineral extraction, dumps and construction sites are lumped because
# individually they are rare and behave alike (low, sporadic, heavy-vehicle).
BUCKETS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("continuous", (1,)),  # 111 continuous urban fabric
    ("discontinuous", (2,)),  # 112 discontinuous urban fabric
    ("industrial", (3,)),  # 121 industrial or commercial units
    ("road_rail", (4,)),  # 122 road and rail networks and associated land
    ("port", (5,)),  # 123 port areas
    ("airport", (6,)),  # 124 airports
    ("urban_green", (10, 11)),  # 141 green urban areas, 142 sport and leisure
    ("other_artificial", (7, 8, 9)),  # 131 mineral, 132 dump, 133 construction
)
BUCKET_NAMES = tuple(name for name, _ in BUCKETS)
N_BUCKETS = len(BUCKETS)

# CLC grid code -> bucket index, -1 for everything non-artificial. Sized 256 so
# it can be indexed by the raw raster values cast to uint8 with no bounds test.
CODE_TO_BUCKET = np.full(256, -1, dtype=np.int8)
for _index, (_name, _codes) in enumerate(BUCKETS):
    for _code in _codes:
        CODE_TO_BUCKET[_code] = _index

# Sanity bounds for the self-check. Artificial surfaces are ~4.3% of the CLC
# area (EEA39, ~5.9M km2 of land), i.e. roughly 250,000 km2. An order-of-
# magnitude miss means the masking or the reprojection is wrong.
MIN_ARTIFICIAL_KM2 = 150_000.0
MAX_ARTIFICIAL_KM2 = 400_000.0


def log(msg: str = "") -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Raw input
# --------------------------------------------------------------------------- #
def ensure_raster() -> Path:
    """Local path to the CLC GeoTIFF, downloading from GCS if absent.

    Same object LocusGen itself opens at startup, and the same cache
    directory — a dev machine that has run the API already has the file.
    """
    if RASTER_PATH.exists():
        log(f"  using {RASTER_PATH} ({RASTER_PATH.stat().st_size / 1e6:,.0f} MB)")
        return RASTER_PATH

    bucket = os.environ.get("GCS_BUCKET_NAME")
    if not bucket:
        sys.exit(
            f"FATAL: {RASTER_PATH} not found and GCS_BUCKET_NAME is unset — "
            "cannot download the land cover raster. Download the CLC 2018 100 m "
            f"GeoTIFF from {SOURCE_URL} (free Copernicus account) and point "
            "LCH3_RASTER at it."
        )

    from google.cloud import storage

    log(f"  downloading gs://{bucket}/{RASTER_GCS_PATH} -> {RASTER_PATH}")
    RASTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    storage.Client().bucket(bucket).blob(RASTER_GCS_PATH).download_to_filename(
        str(RASTER_PATH)
    )
    log(f"  downloaded ({RASTER_PATH.stat().st_size / 1e6:,.0f} MB)")
    return RASTER_PATH


def bbox_window(ds, bbox: str) -> Window:
    """Raster window covering a lon/lat bbox — test builds only."""
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox.split(","))
    forward = Transformer.from_crs(CRS("EPSG:4326"), ds.crs, always_xy=True)
    xs, ys = forward.transform(
        [min_lon, min_lon, max_lon, max_lon], [min_lat, max_lat, min_lat, max_lat]
    )
    # rowcol(), not ds.index(): the latter wraps every result in int() and so
    # only accepts scalars.
    rows, cols = rasterio.transform.rowcol(ds.transform, xs, ys)
    row_start = max(0, min(rows) // BLOCK_ROWS * BLOCK_ROWS)
    row_stop = min(ds.height, max(rows) + 1)
    col_start, col_stop = max(0, min(cols)), min(ds.width, max(cols) + 1)
    return Window(
        col_start, row_start, col_stop - col_start, row_stop - row_start
    )


# --------------------------------------------------------------------------- #
# Scan
# --------------------------------------------------------------------------- #
def scan(ds, region: Window) -> tuple[np.ndarray, np.ndarray]:
    """(h3 cell per artificial pixel, bucket index per artificial pixel).

    Only the ~3.4% of land pixels that carry an artificial class are
    reprojected. That filter is what makes the build minutes rather than
    hours: 3 billion pixels are read and masked with numpy, but only ~25
    million ever reach pyproj and h3.
    """
    from h3ronpy.vector import coordinates_to_cells

    to_wgs84 = Transformer.from_crs(ds.crs, CRS("EPSG:4326"), always_xy=True)
    transform = ds.transform

    cell_parts: list[np.ndarray] = []
    bucket_parts: list[np.ndarray] = []
    kept = 0
    scanned = 0
    n_strips = (region.height + BLOCK_ROWS - 1) // BLOCK_ROWS
    t0 = time.time()

    for strip in range(n_strips):
        row_off = region.row_off + strip * BLOCK_ROWS
        n_rows = min(BLOCK_ROWS, region.row_off + region.height - row_off)
        window = Window(region.col_off, row_off, region.width, n_rows)

        values = ds.read(1, window=window)
        scanned += values.size

        # int8 with 1..44 and -128 for nodata. Viewing as uint8 lets one
        # lookup table cover every possible value with no comparison chain.
        buckets = CODE_TO_BUCKET[values.view(np.uint8)]
        rows, cols = np.nonzero(buckets >= 0)
        if rows.size == 0:
            continue

        bucket_parts.append(buckets[rows, cols])

        # Pixel CENTRES, from the affine directly. rasterio.transform.xy() is
        # the readable spelling and is a Python loop — unusable at 25M points.
        col_f = (cols + region.col_off).astype(np.float64) + 0.5
        row_f = (rows + row_off).astype(np.float64) + 0.5
        x = transform.c + col_f * transform.a + row_f * transform.b
        y = transform.f + col_f * transform.d + row_f * transform.e

        lon, lat = to_wgs84.transform(x, y)
        cell_parts.append(
            np.asarray(coordinates_to_cells(lat, lon, RESOLUTION), dtype=np.uint64)
        )
        kept += rows.size

        if strip % 5 == 0 or strip == n_strips - 1:
            done = (strip + 1) / n_strips
            log(
                f"    strip {strip + 1:3d}/{n_strips}  "
                f"{scanned / 1e9:5.2f}B px scanned, {kept / 1e6:6.2f}M artificial  "
                f"({time.time() - t0:5.0f}s, ~{(time.time() - t0) / done - (time.time() - t0):3.0f}s left)"
            )

    if not cell_parts:
        sys.exit("FATAL: no artificial pixels found — check the raster and the bbox")
    return np.concatenate(cell_parts), np.concatenate(bucket_parts)


def aggregate(cells: np.ndarray, buckets: np.ndarray) -> pa.Table:
    """Per-pixel rows -> one row per cell with a pixel count per bucket."""
    unique, inverse = np.unique(cells, return_inverse=True)
    inverse = inverse.ravel()

    columns = {"cell": pa.array(unique, type=pa.uint64())}
    for index, name in enumerate(BUCKET_NAMES):
        counts = np.bincount(inverse[buckets == index], minlength=len(unique))
        # ~74 pixels fit in a res-8 cell, so uint16 has ~3 orders of magnitude
        # of headroom; it exists so a coarser LCH3_RES cannot silently wrap.
        if counts.max(initial=0) > np.iinfo(np.uint16).max:
            sys.exit(
                f"FATAL: bucket {name} overflows uint16 at res {RESOLUTION} "
                f"(max {counts.max():,}) — widen the column"
            )
        columns[f"px_{name}"] = pa.array(counts.astype(np.uint16))
    return pa.table(columns)


# --------------------------------------------------------------------------- #
# Self-checks — a bad build must fail here, not in production
# --------------------------------------------------------------------------- #
def self_check(table: pa.Table, pixel_area_km2: float, regional: bool) -> None:
    from h3.api import basic_int as h3

    cells = table.column("cell").to_numpy()
    counts = np.stack(
        [table.column(f"px_{name}").to_numpy() for name in BUCKET_NAMES], axis=1
    )

    if not np.all(cells[1:] > cells[:-1]):
        sys.exit("FATAL: `cell` is not strictly increasing — searchsorted would misread it")
    log(f"  cell column strictly increasing and unique ({len(cells):,} rows)")

    def composition(lat: float, lng: float) -> dict:
        cell = np.uint64(h3.latlng_to_cell(lat, lng, RESOLUTION))
        index = np.searchsorted(cells, cell)
        if index >= len(cells) or cells[index] != cell:
            return {}
        row = counts[index]
        total = row.sum()
        if not total:
            return {}
        return {
            BUCKET_NAMES[i]: row[i] / total
            for i in np.argsort(row)[::-1]
            if row[i] > 0
        }

    # Each of these is a place the population-only model gets wrong, so each is
    # a place the composition must be unambiguous. `dominant` is the bucket the
    # weights will key off; if it moves, the calibration moves with it.
    expected = [
        ("Roissy CDG", 49.0097, 2.5479, "airport"),
        ("Paris 11e", 48.8580, 2.3780, "continuous"),
        ("Le Vesinet", 48.8930, 2.1300, "discontinuous"),
        ("Rungis MIN", 48.7480, 2.3560, "industrial"),
        ("Port de Gennevilliers", 48.9350, 2.2960, "port"),
    ]
    for name, lat, lng, dominant in expected:
        got = composition(lat, lng)
        if not got:
            sys.exit(f"FATAL: {name} has no cell in the table — the scan missed it")
        top = next(iter(got))
        share = ", ".join(f"{k} {100 * v:.0f}%" for k, v in list(got.items())[:3])
        flag = "" if top == dominant else f"  <- expected {dominant}"
        log(f"  {name:24s} {share}{flag}")
        if top != dominant:
            sys.exit(
                f"FATAL: {name} reads as '{top}', expected '{dominant}' — the "
                "bucket mapping or the reprojection is wrong"
            )

    if regional:
        # Absence is as load-bearing as presence: the service reads a miss as
        # "no artificial cover", and a spurious cell there would put phantom
        # congestion in open country.
        for name, lat, lng in [("mid-Atlantic", 30.0, -40.0), ("rural Creuse", 46.09, 1.87)]:
            cell = np.uint64(h3.latlng_to_cell(lat, lng, RESOLUTION))
            index = np.searchsorted(cells, cell)
            if index < len(cells) and cells[index] == cell:
                sys.exit(f"FATAL: {name} has a cell — expected none")
            log(f"  {name:24s} absent, as expected")

        total_km2 = counts.sum() * pixel_area_km2
        log(f"  artificial surface: {total_km2:,.0f} km2")
        if not MIN_ARTIFICIAL_KM2 <= total_km2 <= MAX_ARTIFICIAL_KM2:
            sys.exit(
                f"FATAL: {total_km2:,.0f} km2 of artificial surface is outside "
                f"[{MIN_ARTIFICIAL_KM2:,.0f}, {MAX_ARTIFICIAL_KM2:,.0f}] — the "
                "scan is wrong"
            )


# --------------------------------------------------------------------------- #
def main() -> None:
    t0 = time.time()
    bbox = os.environ.get("LCH3_BBOX")

    log("=== build_land_cover_h3 ===")
    log(f"resolution : {RESOLUTION}")
    log(f"output     : {OUT_PATH}")
    if bbox:
        log(f"bbox       : {bbox}   (TEST BUILD — do not upload)")
    log()

    log("[1/5] raster")
    path = ensure_raster()
    ds = rasterio.open(str(path))
    pixel_area_km2 = abs(ds.transform.a * ds.transform.e) / 1e6
    log(
        f"  {ds.width:,} x {ds.height:,} px, {ds.res[0]:.0f} m, {ds.crs}, "
        f"pixel = {pixel_area_km2:.4f} km2"
    )

    region = bbox_window(ds, bbox) if bbox else Window(0, 0, ds.width, ds.height)

    log("[2/5] scanning for artificial pixels")
    cells, buckets = scan(ds, region)
    log(f"  {len(cells):,} artificial pixels -> {cells.nbytes / 1e6:,.0f} MB in flight")

    log(f"[3/5] aggregating to res-{RESOLUTION} cells")
    t = time.time()
    table = aggregate(cells, buckets)
    del cells, buckets
    log(f"  {table.num_rows:,} cells in {time.time() - t:.0f}s")

    log("[4/5] self-checks")
    self_check(table, pixel_area_km2, regional=not bbox)

    log("[5/5] writing")
    meta = {
        "resolution": RESOLUTION,
        "buckets": {name: list(codes) for name, codes in BUCKETS},
        "pixel_area_km2": pixel_area_km2,
        "cell_count": table.num_rows,
        "artificial_km2": float(
            sum(
                table.column(f"px_{name}").to_numpy().sum() for name in BUCKET_NAMES
            )
            * pixel_area_km2
        ),
        "source": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partial_bbox": bbox,
    }
    table = table.replace_schema_metadata({"locusgen_land_cover": json.dumps(meta)})

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, OUT_PATH, compression="zstd")

    log()
    log("=== SUMMARY ===")
    for key, value in meta.items():
        if isinstance(value, float):
            rendered = f"{value:,.4f}" if value < 1 else f"{value:,.0f}"
        elif isinstance(value, int):
            rendered = f"{value:,}"
        else:
            rendered = str(value)
        log(f"  {key:18s} {rendered}")
    log(f"  {'output size':18s} {OUT_PATH.stat().st_size / 1e6:,.1f} MB")
    log(f"  {'elapsed':18s} {time.time() - t0:.0f}s")
    if bbox:
        log()
        log("TEST BUILD (LCH3_BBOX was set) — not a complete table, do not upload.")
        return
    log()
    log("Upload with:")
    log(f"  gcloud storage cp {OUT_PATH} \\")
    log("      gs://$GCS_BUCKET_NAME/open-data/land-cover/land_cover_h3.parquet")


if __name__ == "__main__":
    main()
