"""Where the two reference tables come from.

The engine never decides this itself: it is handed parquet paths
(`engine.load_store`) or asks `resolve_source` for them (`engine.get_store_sync`,
the lazy singleton a server uses). Resolution order, per table:

1. An explicit path in the table's env var (`POPULATION_H3_PATH`,
   `LAND_COVER_H3_PATH`).
2. A local copy in the data directory (`URBAN_TRAFFIC_DATA_DIR`, default
   `<checkout>/data/`), unless a bucket is configured: the bucket wins, so that
   re-uploading a recalibrated table rolls it out without a rebuild.
3. A FRESHNESS-CHECKED cache of the GCS object under `GEOSPATIAL_CACHE_DIR`,
   downloaded when missing or stale (needs the `gcs` extra).

Consumers that need reproducibility rather than freshness (a benchmark
generator, say) should pin the bytes themselves: resolve the files their own
way, check their sha256, and call `engine.load_store(paths)` directly.

Settings are read from the environment at call time: `GCS_BUCKET_NAME`,
`GCS_PROJECT`, `GCS_CREDENTIALS_PATH`, `GEOSPATIAL_CACHE_DIR`.
"""

from __future__ import annotations

import logging as log
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class TableSpec:
    """One reference table: its file name, env override and bucket object."""

    name: str
    filename: str
    env_var: str
    gcs_object: str  # path inside the bucket


POPULATION = TableSpec(
    name="population",
    filename="population_h3.parquet",
    env_var="POPULATION_H3_PATH",
    gcs_object="open-data/population/population_h3.parquet",
)
LAND_COVER = TableSpec(
    name="land cover",
    filename="land_cover_h3.parquet",
    env_var="LAND_COVER_H3_PATH",
    gcs_object="open-data/land-cover/land_cover_h3.parquet",
)


def gcs_bucket() -> str:
    return os.getenv("GCS_BUCKET_NAME", "")


def data_dir() -> Path:
    """Local copies of the tables. A checkout convenience: it spares a
    developer the 64 MB download on every run."""
    override = os.getenv("URBAN_TRAFFIC_DATA_DIR")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parent.parent.parent / "data"


def cache_dir() -> Path:
    return Path(os.getenv("GEOSPATIAL_CACHE_DIR", "/tmp/optim-geo-cache"))


# --------------------------------------------------------------------------- #
# GCS
# --------------------------------------------------------------------------- #
def _storage_client():
    """A storage client that does NOT inherit the Pub/Sub credentials.

    GOOGLE_APPLICATION_CREDENTIALS is process-wide and may point at a service
    account holding no storage role, so a plain `storage.Client()` would
    authenticate as it and get a 403 on the tables. GCS_CREDENTIALS_PATH names
    the storage SA's own key file instead; without it we fall back to the
    ambient credentials, which is what a developer running `gcloud auth
    application-default login` expects.
    """
    from google.cloud import storage

    project = os.getenv("GCS_PROJECT", "")
    credentials = os.getenv("GCS_CREDENTIALS_PATH", "")
    kwargs = {"project": project} if project else {}
    if credentials:
        return storage.Client.from_service_account_json(credentials, **kwargs)
    return storage.Client(**kwargs)


def download_from_gcs(gcs_path: str, local_path: Path) -> None:
    """Download a GCS object to a local path, atomically.

    Via a `.part` file renamed on success, because a partial or failed
    download MUST NOT leave anything at `local_path`. `download_to_filename`
    creates the file before it fetches, so a missing blob (the table not
    uploaded yet) left a **0-byte parquet** behind — and the freshness check in
    `resolve_source` then reads "cache exists, remote md5 unavailable, keep
    the cache" and serves that stub on every subsequent start. The failure
    surfaces far from its cause: the store logs "not a parquet file", the
    endpoint degrades silently, and re-uploading the object does not clear it
    until someone deletes the stub by hand.
    """
    without_scheme = gcs_path[len("gs://") :]
    bucket_name, blob_path = without_scheme.split("/", 1)

    log.info(f"Downloading gs://{bucket_name}/{blob_path} → {local_path} ...")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    partial = local_path.with_suffix(local_path.suffix + ".part")

    client = _storage_client()
    try:
        client.bucket(bucket_name).blob(blob_path).download_to_filename(str(partial))
        partial.replace(local_path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    log.info(f"Download complete ({local_path.stat().st_size / 1_048_576:.1f} MB).")


def gcs_md5(gcs_path: str) -> Optional[str]:
    """Remote object's md5, or None if it cannot be read."""
    without_scheme = gcs_path[len("gs://") :]
    bucket_name, blob_path = without_scheme.split("/", 1)
    blob = _storage_client().bucket(bucket_name).get_blob(blob_path)
    return blob.md5_hash if blob is not None else None


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #
def resolve_source(spec: TableSpec) -> Path:
    """Local file to load: env override, then the local copy, then a
    FRESHNESS-CHECKED cache, then a GCS download.

    The cache is validated against the remote md5 rather than trusted because
    it exists. Rebuilding the table and re-uploading it is a routine
    recalibration, and a cache that never expires silently serves the old
    anchors forever — a restart does not help, which makes it look like the
    rebuild did nothing. In production /tmp is ephemeral so this rarely
    mattered; on a dev machine the cache is permanent and it always does.

    The check costs one HEAD per process start. If GCS is unreachable the
    cached copy is used anyway — stale data beats no service.
    """
    override = os.getenv(spec.env_var)
    if override and Path(override).exists():
        return Path(override)

    bucket = gcs_bucket()
    bundled = data_dir() / spec.filename
    if not bucket and bundled.exists():
        return bundled

    cache = cache_dir() / spec.filename
    gcs_path = f"gs://{bucket}/{spec.gcs_object}"
    stamp = cache.with_suffix(".md5")
    if cache.exists():
        if not bucket:
            return cache
        try:
            remote = gcs_md5(gcs_path)
            local = stamp.read_text().strip() if stamp.exists() else None
            if remote is None or remote == local:
                return cache
            log.warning(
                "%s H3 cache is stale (local %s, remote %s); re-downloading.",
                spec.name.capitalize(),
                local,
                remote,
            )
        except Exception as exc:  # network, auth, anything
            log.warning(
                "Could not check %s freshness (%s); using the cached copy.",
                spec.filename,
                exc,
            )
            return cache

    if not bucket:
        raise RuntimeError(
            f"No {spec.name} table: neither {spec.env_var}, nor a local copy at "
            f"{bundled}, nor GCS_BUCKET_NAME."
        )
    download_from_gcs(gcs_path, cache)
    try:
        remote = gcs_md5(gcs_path)
        if remote:
            stamp.write_text(remote)
    except Exception:
        # No stamp just means the next start re-downloads; not worth failing on.
        pass
    return cache
