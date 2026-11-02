"""Rush-hour speed factor for a crow-fly corridor.

Answers "if I leave at 07:30, how much slower than normal is this leg?" as a
factor in ]0, 1]: 1 = free-flow, 0.5 = twice the travel time, near 0 = gridlock
(which should essentially never happen). Backed by an H3 population table
(Kontur, CC BY 4.0 — see scripts/build_population_h3.py) held in RAM as sorted
numpy arrays, plus a land-cover table over Europe (Corine, see
urban_traffic/land_cover.py) merged onto the SAME arrays.

TWO SIGNALS, NOT ONE. Population density measures where people SLEEP, and on
its own it is blind in two ways that land cover fixes: places nobody lives but
everybody drives to (Roissy CDG read 181 inhabitants/km2 and was reported as
free-flowing countryside at 08:00), and places of equal density that do not
drive alike (a villa suburb outranked an industrial estate). `_susceptibility`
is where the two combine; `land_cover.py` explains the weights. Land cover
enters ONLY through the peak term, so every invariant below still holds, and
`clc_weight: 0` reproduces the population-only model bit for bit.

WHAT IS AND IS NOT MODELLED. The factor is the **rush-hour delta only**, not
"how urban is this route". wool's own speed model already makes short trips
slow (`v = 20 + 70*(1 - exp(-0.015*d_km))` — a 12 km trip free-flows at 31
km/h, a 480 km one at 90), so baseline urban slowness is already priced in
upstream. Crossing dense Lyon at 13:00 must therefore add **nothing**; the same
cells at 08:00 must add a lot. Congestion is `density x peak-ness at the time
you are actually there`, and both factors have to be present.

THE MATHS IS EXACT, NOT A HEURISTIC. Crossing cell i of length d_i at speed
`v * s_i` takes `d_i / (v * s_i)`, so

    total time      = sum(d_i / (v * s_i))
    normal time     = D / v
    speed_factor    = normal / total = D / sum(d_i / s_i)

which is the distance-weighted **harmonic mean of the per-cell speed factors**,
and `v` cancels out entirely. That is why 0.5 means exactly twice the travel
time. (An earlier revision of this module used a harmonic mean as a scoring
heuristic; here it falls out of the physics.)

THREE THINGS ARE COUNTER-INTUITIVE. In rough order of how much time they will
cost someone who changes them without reading.

1.  Arrival times are solved by ITERATION (`_solve_speed_factors`). When you
    reach a cell depends on how congested the earlier cells were, which
    depends on when you reached *them* — a forward dependency that cannot be
    vectorised as a single pass. So it is a fixed point: assume free flow,
    compute arrival times, recompute congestion, repeat. It converges in 2-3
    passes because a delay only moves you within, or out of, a peak window
    whose edges are ramps rather than steps.

2.  Resolution DROPS as the corridor gets longer (7 -> 6 -> 5, never below).
    Coarser looks worse and is better: the crow-fly line is a poor stand-in
    for the real road, and over 500 km a res-5 cell (~19 km across) still
    contains the road while a res-7 cell (~2.4 km) usually does not. Res 6/7
    tables are derived from the res-7 parquet at load time, each with its OWN
    density anchors — coarser cells average the peaks away, so res-7 anchors
    applied at res 5 would systematically under-read.

    It also RISES for short corridors, to res 8, but only inside the
    land-cover extent and only when land cover is on (FINE_BAND_KM). That is
    not a contradiction of the above: the fine band buys land-cover detail
    inside a town, where res 7 averages a centre into its outskirts, and its
    population density is still the res-7 parent's. Where there is no land
    cover to resolve it would double the samples to say nothing new.

3.  Normalisation is LOGARITHMIC between two anchors, per resolution
    (`ResolutionTable.normalize`). Population density is power-law
    distributed, so a linear scale puts every ordinary town at ~0.001. But a
    log scale anchored at ZERO inhabitants is wrong too, and less obviously:
    `log1p(11)/log1p(11900)` = 0.27, so the median inhabited hex on Earth
    would read a third of the way to Paris. Both ends are data-derived
    quantiles.

PERFORMANCE. The work is one batched pipeline per resolution group, not a loop
over paths: all samples for a chunk of corridors are built as one flat array,
converted to cells in one vectorised h3ronpy call, looked up with one
`searchsorted`, and reduced per corridor with `bincount`/`reduceat`. A
per-path Python loop cost ~100 us/path, which put a 1000x1000 matrix out of
reach. Dropping resolution on long corridors also cuts their sample counts by
~7x per level, so the expensive corridors get cheaper.

Three further measured wins, all bit-identical to the naive pipeline:

- OFF-PEAK SHORT-CIRCUIT (`_seconds_to_first_congestion`). A corridor whose
  free-flow duration cannot reach the next peak window (ramps included,
  weekday rules applied) keeps zero intensity at every sample, so free flow
  reproduces itself and IS the solver's fixed point — its factor is exactly 1
  with no walk at all. When the caller reads no density-derived field
  (`need_density=False`, the default matrix call) those corridors are not
  even sampled; a 13:00 city matrix drops from seconds to milliseconds. The
  budget refusal still prices the full walk FIRST, so whether a request is
  accepted never depends on its departure time.

- PARALLEL CHUNKS (`POPULATION_SOLVER_THREADS`, default min(4, cpus)). The
  hot kernels — h3ronpy's Rust conversion (~50% of runtime), searchsorted
  (~20%), the numpy passes — all release the GIL and scale near-linearly, so
  chunks run on a small thread pool. Blocks write disjoint slices of the
  output arrays. In-flight memory is one chunk's arrays PER worker; size the
  pool to the container's CPU quota, which `os.process_cpu_count()` cannot
  see.

- RUN COMPRESSION. At a 0.55-inradius step consecutive samples share a cell
  ~3x over, so density lookup and normalisation probe only run
  representatives (~31% of samples) and the result is repeated back over
  each run.
"""

from __future__ import annotations

import json
import logging as log
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pyarrow.parquet as pq

# Scalar h3, for single points and string formatting only.
from h3.api import basic_int as h3
# Vectorised lat/lng -> cell and cell -> parent. Verified to agree with the
# scalar API bit for bit; it takes whole arrays, which is what removes the
# per-path Python overhead.
from h3ronpy import cells_area_km2, change_resolution
from h3ronpy.vector import coordinates_to_cells

from urban_traffic import tables

# wool's free-flow trip model (wool.utils.haversine), which the calibration was
# measured against. Declared here so the package stands alone; optim-api's
# parity test asserts they still equal wool's, so the two cannot drift.
DISTANCE_FACTOR = 1.2  # crow-fly -> road distance
K = 0.015  # 1/km, how fast the trip speed rises with distance
VMAX = 90  # km/h, long haul
VMIN = 20  # km/h, short hop

EARTH_RADIUS_M = 6371000


def haversine_matrix(lat1, lon1, lat2, lon2):
    """Vectorized haversine. Inputs in RADIANS. Returns meters.

    Supports broadcasting: e.g. (n,1) vs (1,v) -> (n,v).

    Ported verbatim from LocusGen's core.vectorized_checks, which was the only
    symbol this module needed from it. Kept byte-identical on purpose: the
    speed factors are validated against HERE to three decimals, so a different
    earth radius would silently move every calibrated number.
    """
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return c * EARTH_RADIUS_M


ATTRIBUTION = "Kontur Population (CC BY 4.0)"

# Quantiles of per-cell density that normalise to 0.0 and 1.0. The base
# resolution's anchors come from the parquet metadata; these recompute the same
# quantiles for the DERIVED res 6/5 tables. **They must match the values in
# scripts/build_population_h3.py** — split anchors would make the same place
# score differently either side of a resolution band boundary.
#
# P90 (not P50) because genuine countryside must fall below the floor at every
# resolution: a res-5 cell averages villages into 253 km2, and a P50 floor made
# the same Creuse land read 0.049 at res 7 and 0.420 at res 5. P99.99 (not
# P99.9) because P99.9 saturated so early that Lille (9,838/km2) scored 0.972
# against Paris's 1.000 despite being 3x less dense.
FLOOR_QUANTILE = float(os.getenv("POPH3_FLOOR_QUANTILE", "0.9"))
REFERENCE_QUANTILE = float(os.getenv("POPH3_REF_QUANTILE", "0.9999"))

# ── resolution by corridor length ───────────────────────────────────────────
# (max crow-fly km, resolution). Never below 5: past that a cell spans ~65 km
# and stops describing anywhere in particular.
RESOLUTION_BANDS = ((150.0, 7), (500.0, 6), (float("inf"), 5))
MIN_RESOLUTION = 5

# ── fine band, for short urban corridors ────────────────────────────────────
# The bands above bottom out at res 7 (5.16 km2), which averages a town centre
# into its outskirts: Bourges reads friction 1.08 at res 7 and 1.30 over its
# actual centre. A 3 km trip crosses ~4 res-7 cells, so there is nothing to
# average over either.
#
# Res 8 and NOT res 9, for the same reason the coarse bands exist at all: the
# model walks a crow-fly line. At 0.74 km2 that line still mostly stays on the
# roads a short urban trip would use; at res 9 (0.1 km2) it starts sampling
# parks and rivers the real road goes around. Res 8 is also where BOTH sources
# are native — Kontur publishes res 8, and 74 CLC pixels fit in a cell.
#
# Only used where the land-cover table actually has cells: outside its extent
# there is nothing at res 8 the res-7 tables do not already say, and the finer
# step would buy 2x the samples for no new information.
FINE_RESOLUTION = 8
FINE_BAND_KM = float(os.getenv("POPULATION_FINE_BAND_KM", "20.0"))

# Land-cover buckets, mirrored from urban_traffic/land_cover.py so the hot path does
# not import it per block. land_cover asserts the same count against the
# parquet metadata, so a bucket cannot be added on one side only.
N_LC_BUCKETS = 8

# Sampling step as a fraction of the cell inradius. Below 1.0 no hexagon can be
# stepped over, so the crossed-cell sequence is always complete; the margin
# also gives the length weighting a few samples per cell to work with.
STEP_FRACTION_OF_INRADIUS = 0.55
MAX_SAMPLES_PER_PATH = 3000

# ── congestion model ────────────────────────────────────────────────────────
# The shape of congestion over the day, local wall-clock: (hour, intensity)
# knots, linearly interpolated and wrapping at midnight. Intensity is 0-1 and
# multiplies MAX_SLOWDOWN, so 1.0 marks the worst hour.
#
# MEASURED against HERE, not invented (optim-api scripts/validate_traffic_vs_here.py
# --profile): 40 intra-city corridors across Bordeaux, Paris, Lille and Lyon,
# every 2 hours, fitting `HERE slowdown = c(h) x susceptibility`.
#
# THIS REPLACED TWO RUSH-HOUR WINDOWS, AND THAT IS THE POINT. The old model
# applied congestion for 2h30 a day (07:30-09:00, 17:00-18:30) and exactly
# ZERO the rest of the time. Reality is a PLATEAU: c(h) never drops below
# 0.227 between 08:00 and 18:00, and the morning peak is only ~35% above
# midday rather than infinitely above it. A delivery planned at 10:00 was
# getting no congestion at all when it should get 80% of the peak — which for
# a fleet working 08:00-18:00 is most of the day, and a far bigger error than
# any weight in this file.
#
# The night values are clamped to 0 deliberately. Measured c(h) is slightly
# NEGATIVE from 00:00 to 04:00 (a corridor beats HERE's own free-flow) and
# 0.035 at 22:00 with a correlation of 0.00 — noise, not signal. Clamping
# also preserves a real zero window, which is the only thing the off-peak
# short-circuit can still exploit.
# KNOT SPACING IS NOT UNIFORM, deliberately. The curve is flat for eight hours
# and swings hard over the two around each peak, so the fit sampled HERE every
# 30 min from 06:00-09:30 and 16:00-18:30 and hourly elsewhere. A uniform
# 2-hourly grid (the first version of this) read 07:30 as 0.24 where it
# actually measures 0.281, and put the daily maximum at the wrong end of the
# day. Add knots freely — `np.interp` does not care about spacing, and the
# short-circuit derives its zero window from whatever knots are here.
#
# THE EVENING PEAK IS THE HIGHER ONE: 17:00 at c=0.326 against 08:30 at 0.313.
# So 1.0 sits at 17:00 and the morning tops out at 0.960. The two-window model
# this replaced assumed the morning was the reference; it is not.
DIURNAL_PROFILE = (
    (0.00, 0.000),
    (4.00, 0.000),
    (5.00, 0.000),   # c=-0.008, i.e. HERE beats its own free-flow: clamp to 0
    (6.00, 0.169),   # c=0.055
    (6.50, 0.390),   # c=0.127
    (7.00, 0.617),   # c=0.201
    (7.50, 0.862),   # c=0.281
    (8.00, 0.942),   # c=0.307
    (8.50, 0.960),   # c=0.313  <- morning maximum
    (9.00, 0.929),   # c=0.303
    (9.50, 0.819),   # c=0.267
    (10.00, 0.748),  # c=0.244
    (11.00, 0.718),  # c=0.234
    (12.00, 0.696),  # c=0.227  <- daytime floor, still 70% of the peak
    (13.00, 0.706),  # c=0.230
    (14.00, 0.745),  # c=0.243
    (15.00, 0.779),  # c=0.254
    (16.00, 0.920),  # c=0.300
    (16.50, 0.979),  # c=0.319
    (17.00, 1.000),  # c=0.326  <- daily maximum
    (17.50, 0.923),  # c=0.301
    (18.00, 0.825),  # c=0.269
    (18.50, 0.745),  # c=0.243
    (19.00, 0.635),  # c=0.207
    (20.00, 0.396),  # c=0.129
    (21.00, 0.230),  # c=0.075
    (22.00, 0.107),  # c=0.035, correlation 0.00 — noise, kept only for shape
    (23.00, 0.000),  # c=-0.010: the zero window is 23:00-05:00
)

# ── the caller's router already being slow ──────────────────────────────────
# Most tuned routing profiles bake in an AVERAGE congestion and never say so.
# Measured over 4,977 French trajectories (optim-api scripts/benchmark_traffic_routers.py):
# a tuned OSRM agrees with HERE on DISTANCE to 0.1% but returns durations
# 1.15-1.25x longer than a true free-flow, and on 83% of trajectories it is
# already slower than HERE *with* traffic. Multiplying that by a congestion
# factor bills the same slowdown twice — median error went 6.98 -> 9.40 min,
# worse than applying no model at all.
#
# So the factor carries the correction: divide the router's slowness out
# first, then apply congestion. Folding it in here rather than leaving it to
# the caller keeps `router_time / speed_factor` correct with no extra step,
# which is the whole shape of the integration.
#
# WHY A FLAT NUMBER AND NOT SOMETHING PROPORTIONAL TO DENSITY. The obvious
# theory is that the router's baked-in average tracks the same population
# signal this service models, so the correction should scale with
# susceptibility. It does not: regressing the router's own slowdown on our
# corridor susceptibility gives `0.041 * sus + 0.171` with a correlation of
# +0.037. **96% of it is a flat, uniform speed reduction.** A proportional
# form was built, measured against this, and removed. It would also have cost
# the off-peak short-circuit, since a corridor-dependent correction cannot be
# applied without walking the corridor — a flat one can.
ROUTER_BASELINE_DIVISOR = float(os.getenv("POPULATION_ROUTER_DIVISOR", "1.15"))

# Modes whose durations are ALREADY a true free-flow, or whose baseline this
# correction was never measured against. `here` in any spelling: HERE returns
# `baseDuration` as a genuine free-flow, so there is nothing to divide out.
# `truck`: heavy-vehicle profiles are slow for reasons that are not
# congestion — weight limits, gradients, mandatory routing — and the 1.15
# was fitted on cars, so applying it there would invent speed nobody has.
def baseline_divisor(router_mode: Optional[str]) -> float:
    """How much of the caller's duration is their own baked-in congestion."""
    mode = (router_mode or "car").strip().lower()
    if "here" in mode or mode == "truck":
        return 1.0
    return ROUTER_BASELINE_DIVISOR


def parse_diurnal_profile(raw, source: str = "profile") -> tuple:
    """`[[hour, intensity], ...]` or "6:0.18,8:1.0,..." -> validated knots.

    Shared by the env override and the per-request one so a profile cannot be
    accepted through one door and rejected at the other. Raises ValueError
    with the offending value; callers turn that into a 422 or a boot failure
    as appropriate — a malformed profile must never fall back to the default,
    since a curve that silently did nothing is the failure this endpoint
    refuses everywhere else.
    """
    if isinstance(raw, str):
        pairs = []
        for chunk in raw.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            hour, _, value = chunk.partition(":")
            if not _:
                raise ValueError(f"{source}: expected hour:intensity, got {chunk!r}")
            pairs.append((hour, value))
    else:
        pairs = []
        for item in raw:
            if len(item) != 2:
                raise ValueError(f"{source}: each knot must be [hour, intensity], got {item!r}")
            pairs.append((item[0], item[1]))

    knots = []
    for hour, value in pairs:
        try:
            hour, value = float(hour), float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{source}: {hour!r}:{value!r} is not numeric") from None
        if not 0.0 <= hour < 24.0:
            raise ValueError(f"{source}: hour {hour} must be in [0, 24)")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{source}: intensity {value} must be in [0, 1]")
        knots.append((hour, value))

    if len(knots) < 2:
        raise ValueError(f"{source}: need at least 2 knots, got {len(knots)}")
    knots.sort()
    hours = [h for h, _ in knots]
    if len(set(hours)) != len(hours):
        raise ValueError(f"{source}: duplicate hours in {hours}")
    if max(v for _, v in knots) <= 0.0:
        raise ValueError(f"{source}: every intensity is 0, the model would never congest")
    return tuple(knots)


_profile_env = os.getenv("POPULATION_DIURNAL_PROFILE")
if _profile_env:
    DIURNAL_PROFILE = parse_diurnal_profile(
        _profile_env, "POPULATION_DIURNAL_PROFILE"
    )

# Speed lost at maximum density at the profile's WORST hour (17:00), so
# s = 1 - 0.42 = 0.58 for a route entirely inside a dense city core then.
#
# MEASURED, not chosen. It was 0.60 by hand until
# optim-api scripts/validate_traffic_vs_here.py scored corridors across Bordeaux, Paris,
# Lille and Lyon against HERE's routing engine, which returns both the
# congested and the free-flow duration for a departure time — so
# `baseDuration/duration` is exactly this endpoint's speed_factor.
#
# WHY 0.42 AND NOT THE 0.326 THE HOUR-BY-HOUR FIT REPORTED. That fit measures
# `HERE slowdown = c(h) x susceptibility` against a susceptibility read at
# amplitude 1, and the amplitude does NOT pass linearly through the corridor:
# speed_factor is the distance-weighted HARMONIC mean of the per-cell factors,
# and the harmonic mean of `1 - k*s_i` is not `1 - k*mean(s_i)`. Substituting
# the raw c(h) left the model 27% too weak against HERE.
#
# So the amplitude is fitted with the REAL model in the loop and iterated to a
# fixed point — the same procedure that settled the two-window model at 0.37.
# Re-run optim-api scripts/validate_traffic_vs_here.py after any change here; when the
# reported `a` comes back at ~1.00 the calibration is self-consistent.
#
# The amplitude matters more than it looks: at 0.60 the platform's predicted
# travel time was 17% over at peak. The model tracked reality well (r = +0.71)
# but at the wrong amplitude.
MAX_SLOWDOWN = float(os.getenv("POPULATION_MAX_SLOWDOWN", "0.42"))

# How sharply congestion onsets with density. LINEAR by default, deliberately:
# low density at peak hour is LOW impact, not NO impact. Rural land normalises
# to ~0.10, which costs ~6% of speed linearly — small, visible, and right.
# Raising this toward 2.0 makes the same rural cell cost 0.6%, which reads as
# "no impact" and is wrong; it was tried and rejected. Dense cores sit at 1.0
# whatever the exponent, so this knob only reshapes the middle of the range.
DENSITY_EXPONENT = float(os.getenv("POPULATION_DENSITY_EXPONENT", "1.0"))
# Hard floor so the factor stays strictly inside ]0, 1] whatever the tuning.
MIN_SPEED_FACTOR = float(os.getenv("POPULATION_MIN_SPEED_FACTOR", "0.10"))
# Fixed-point passes for the arrival-time solve. 3 is empirically past
# convergence; the residual after 2 is already sub-second on a 700 km leg.
ARRIVAL_SOLVER_PASSES = int(os.getenv("POPULATION_ARRIVAL_PASSES", "3"))

# Thread pool for the chunk pipeline; 0 = auto (min(4, cpus)). The hot kernels
# release the GIL and scale ~3.4-3.7x at 4 threads. Set this to the CPU QUOTA
# in a container — process_cpu_count() reads the host and cannot see a Swarm
# `cpus:` limit — and remember peak memory is one in-flight chunk per worker.
POPULATION_SOLVER_THREADS = int(os.getenv("POPULATION_SOLVER_THREADS", "0"))


def _solver_threads() -> int:
    if POPULATION_SOLVER_THREADS > 0:
        return POPULATION_SOLVER_THREADS
    # os.process_cpu_count is 3.13+; cpu_count is the same number on older Pythons
    # outside a CPU-affinity mask.
    count = getattr(os, "process_cpu_count", os.cpu_count)()
    return max(1, min(4, count or 1))


# ONE pool for the whole process, shared by every request — deliberately not
# per-request. A lone request still gets every worker (full latency win), but
# N concurrent requests share the same workers instead of spawning N x 4
# threads: measured on 8 cores, 12 concurrent 500x500 solves ran 2x SLOWER
# with per-request pools than serial chunking (48 threads thrashing), and
# in-flight chunk memory is bounded at workers x CHUNK_SAMPLES for the whole
# process instead of growing with concurrency.
_solver_pool: Optional[ThreadPoolExecutor] = None
_solver_pool_lock = threading.Lock()


def _get_solver_pool() -> ThreadPoolExecutor:
    global _solver_pool
    if _solver_pool is None:
        with _solver_pool_lock:
            if _solver_pool is None:
                _solver_pool = ThreadPoolExecutor(
                    max_workers=_solver_threads(),
                    thread_name_prefix="traffic-chunk",
                )
    return _solver_pool

# ── request budgets ─────────────────────────────────────────────────────────
# The real cost is total corridor LENGTH, not pair count. The distance matrix
# is computed up front, so a request can be priced exactly and refused before
# any work happens.
MAX_PAIRS = int(os.getenv("POPULATION_MAX_PAIRS", "4000000"))
MAX_TOTAL_SAMPLES = int(os.getenv("POPULATION_MAX_SAMPLES", "60000000"))
MAX_DETAIL_PAIRS = int(os.getenv("POPULATION_MAX_DETAIL_PAIRS", "5000"))
CHUNK_SAMPLES = int(os.getenv("POPULATION_CHUNK_SAMPLES", "1000000"))

METRIC_FIELDS = (
    "speed_factor",
    "distance_km",
    "road_distance_km",
    "normal_duration_seconds",
    "congested_duration_seconds",
    "delay_seconds",
    "peak_exposure",
    "max_density_per_km2",
    "land_cover_activity",
)


class PopulationBudgetExceeded(Exception):
    """Request priced above budget. Carries the numbers, so the caller can say
    what was needed and what was allowed rather than just "too big"."""


@dataclass(frozen=True)
class TrafficParams:
    """The tunable half of the congestion model, overridable per request.

    Defaults come from the module constants above (themselves env-overridable),
    so a caller who sends nothing gets the deployment's configured behaviour.
    Frozen because it is read inside the solver loop and must not drift
    mid-solve.

    The response echoes the RESOLVED values, so a `model` block from any
    response can be pasted straight back into a request to reproduce it.
    """

    # (hour, intensity) knots, sorted, wrapping at midnight. A tuple of tuples
    # because this dataclass is frozen and read inside the solver loop.
    diurnal_profile: tuple = DIURNAL_PROFILE
    max_slowdown: float = MAX_SLOWDOWN
    min_speed_factor: float = MIN_SPEED_FACTOR
    density_exponent: float = DENSITY_EXPONENT
    # How much of the land-cover signal to apply, 0-1. It scales both
    # land-cover scalars toward their identity values, so **0 reproduces the
    # population-only model exactly**, bit for bit — which is what makes it the
    # A/B switch rather than an approximation of one. 1 is the calibration in
    # urban_traffic/land_cover.py. Values in between are a blend, mostly useful for
    # bisecting a disagreement about how strong the effect should be.
    clc_weight: float = 1.0
    # The caller's routing profile, deciding whether their duration needs the
    # baked-in-congestion correction divided out. See baseline_divisor().
    router_mode: str = "car"
    # Weekends are congestion-free by default. Real Saturday city traffic
    # exists but follows a broad midday hump, NOT the weekday curve fitted
    # here — enabling this reuses the weekday profile, which over-penalises
    # 08:00 and under-penalises 14:00. Turn it on only alongside a profile
    # that describes a weekend.
    weekend_peak: bool = False

    def as_dict(self) -> dict:
        return {
            "diurnal_profile": [list(knot) for knot in self.diurnal_profile],
            "max_slowdown": self.max_slowdown,
            "min_speed_factor": self.min_speed_factor,
            "density_exponent": self.density_exponent,
            "weekend_peak": self.weekend_peak,
            "clc_weight": self.clc_weight,
            "router_mode": self.router_mode,
            "router_baseline_divisor": baseline_divisor(self.router_mode),
        }


DEFAULT_PARAMS = TrafficParams()


# --------------------------------------------------------------------------- #
# Free-flow travel time (wool's model, vectorised)
# --------------------------------------------------------------------------- #
def road_distance_km(crow_km: np.ndarray) -> np.ndarray:
    """Crow-fly -> driving distance, wool's flat +20%."""
    return crow_km * DISTANCE_FACTOR


def free_flow_speed_kmh(road_km: np.ndarray) -> np.ndarray:
    """wool's trip-level speed curve: 20 km/h for a short hop, 90 for a haul.

    Note this is a property of the WHOLE trip, not of a segment — which is
    exactly why baseline urban slowness must not be re-applied per cell here
    (see the module docstring).
    """
    return VMIN + (VMAX - VMIN) * (1.0 - np.exp(-K * road_km))


def free_flow_seconds(road_km: np.ndarray) -> np.ndarray:
    speed = free_flow_speed_kmh(road_km)
    return np.where(road_km > 0, road_km / np.maximum(speed, 1e-9) * 3600.0, 0.0)


# --------------------------------------------------------------------------- #
# Rush hour
# --------------------------------------------------------------------------- #
def congestion_intensity(
    seconds_since_departure: np.ndarray,
    departure_seconds_of_day: float,
    departure_weekday: int,
    params: TrafficParams = DEFAULT_PARAMS,
) -> np.ndarray:
    """0..1 congestion intensity at each moment, local wall-clock.

    Linear interpolation over the diurnal profile's knots, wrapping at
    midnight (`np.interp(..., period=24)`). Piecewise linear rather than
    stepped for the same reason the old model ramped its window edges: a cliff
    would make the arrival-time solver oscillate around it instead of
    converging.

    Weekends return 0 throughout — modelling Saturday morning as a commuter
    peak would be worse than modelling no congestion at all.

    TIME IS TREATED AS LOCAL AT THE ORIGIN and simply carried forward. There
    is no timezone database here, so a corridor crossing a civil timezone
    boundary keeps the origin's clock. Fine for a fleet inside one country,
    which is what this serves; wrong for Lisbon -> Warsaw.
    """
    absolute = departure_seconds_of_day + seconds_since_departure
    day_offset = np.floor(absolute / 86400.0).astype(np.int64)
    hour = (absolute - day_offset * 86400.0) / 3600.0

    weekday = (departure_weekday + day_offset) % 7
    applies = (weekday < 5) | params.weekend_peak

    hours = np.array([knot[0] for knot in params.diurnal_profile])
    values = np.array([knot[1] for knot in params.diurnal_profile])
    intensity = np.interp(hour, hours, values, period=24.0)
    return np.where(applies, intensity, 0.0)


def _seconds_to_first_congestion(
    departure_seconds_of_day: float,
    departure_weekday: int,
    params: TrafficParams,
) -> float:
    """Seconds after departure at which intensity can first be > 0.

    The short-circuit hinges on this: a corridor whose free-flow duration
    never exceeds this threshold keeps zero intensity at every sample, so free
    flow reproduces itself and IS the fixed point the solver would converge
    to — its factor is exactly 1 with no walk at all.

    Exact by INTERPOLATION ALGEBRA rather than sampling. The profile is
    piecewise linear, so intensity is identically zero on a segment if and
    only if BOTH its knots are zero; anywhere else in that segment it is > 0.
    Walking the knots therefore settles it without evaluating anything in
    between, and a horizon landing exactly on a zero knot is still safe (the
    caller compares with a strict `>`).

    THE PROFILE SHRANK THIS DRAMATICALLY, on purpose. Under two rush-hour
    windows, a 13:00 departure could not reach congestion at all and a city
    matrix answered in milliseconds. Under a measured profile 13:00 IS
    congested, so it must be walked — the old answer was fast because it was
    wrong. What survives is the genuine zero window, 22:00 to 04:00 by
    default, plus weekends.

    Scans 9 day-offsets: with the weekday rule the longest congestion-free gap
    is a weekend plus two nights, so an applicable knot always exists well
    inside the scan; inf is only reachable through a pathological profile.
    """
    knots = params.diurnal_profile
    count = len(knots)
    for day_offset in range(9):
        weekday = (departure_weekday + day_offset) % 7
        if weekday >= 5 and not params.weekend_peak:
            continue
        day_base = day_offset * 86400.0 - departure_seconds_of_day
        for index, (hour, value) in enumerate(knots):
            start = day_base + hour * 3600.0
            next_hour, next_value = knots[(index + 1) % count]
            # Wrap the last segment across midnight rather than back to 00:00.
            span = (next_hour if next_hour > hour else next_hour + 24.0) - hour
            end = start + span * 3600.0
            if end <= 0.0:
                continue  # segment already behind us
            if value <= 0.0 and next_value <= 0.0:
                continue  # identically zero, cannot start congestion
            # Live segment. If departure sits inside it, congestion is already
            # possible; otherwise it begins at the segment's start.
            return max(0.0, start)
    return float("inf")


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #
@dataclass
class ResolutionTable:
    """One H3 resolution's population table, with its own density anchors.

    `cells` is sorted ascending and unique — `np.searchsorted` is only correct
    on sorted input.

    The land-cover columns (`lc_*`, from urban_traffic/land_cover.py) ride on THIS
    array and are read with the SAME index as density — that is the entire
    performance argument for pre-binning the raster to H3 offline. They are
    None when the land-cover table could not be loaded, and the solver then
    runs exactly as it did before it existed.
    """

    resolution: int
    cells: np.ndarray  # uint64, sorted ascending
    density: np.ndarray  # float32, inhabitants per km2
    floor_density: float  # normalises to 0.0
    reference_density: float  # normalises to 1.0
    lc_activity_q: Optional[np.ndarray] = None  # uint8, 0 = none
    lc_friction_q: Optional[np.ndarray] = None  # uint8, 128 = neutral
    lc_dominant: Optional[np.ndarray] = None  # uint8, index into BUCKET_NAMES

    def locate(self, probe: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(clipped index, hit mask) for each probed cell — ONE searchsorted.

        Every per-cell column is read through this, so a probe costs one
        binary search however many attributes are wanted. Clipping before
        indexing matters: a probe above every stored cell would index out of
        bounds, and it is a miss like any other.
        """
        probe = np.asarray(probe, dtype=np.uint64)
        idx = np.searchsorted(self.cells, probe)
        clipped = np.minimum(idx, len(self.cells) - 1)
        return clipped, self.cells[clipped] == probe

    def lookup_density(self, probe: np.ndarray) -> np.ndarray:
        """Density for each probed cell; 0 where absent.

        An absent cell is ocean, desert or empty forest — genuinely zero
        population, not an error and not missing data.
        """
        clipped, hit = self.locate(probe)
        return np.where(hit, self.density[clipped], 0.0)

    def lookup_land_cover(
        self, clipped: np.ndarray, hit: np.ndarray, clc_weight: float
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """(activity, friction) for cells already located, or (None, None).

        Takes the index from `locate` rather than the cells, because the whole
        point is that this costs no second search.

        `clc_weight` scales both toward their identity values (0 and 1), so at
        0 the caller gets arrays that leave the population term untouched bit
        for bit — `a + 0 - 0 == a` and `x * 1.0 == x` are exact in IEEE754.
        A cell absent from the land-cover table gets the same identity values,
        which is why no branch is needed for "outside Europe".
        """
        if self.lc_activity_q is None or clc_weight == 0.0:
            return None, None
        from urban_traffic.land_cover import (
            dequantise_activity,
            dequantise_friction,
        )

        activity = np.where(hit, dequantise_activity(self.lc_activity_q[clipped]), 0.0)
        friction = np.where(hit, dequantise_friction(self.lc_friction_q[clipped]), 1.0)
        if clc_weight != 1.0:
            activity = activity * clc_weight
            friction = 1.0 + (friction - 1.0) * clc_weight
        return activity, friction

    def normalize(self, density: np.ndarray) -> np.ndarray:
        """Density -> [0, 1], log-scaled between this resolution's anchors."""
        lo = math.log1p(self.floor_density)
        hi = math.log1p(self.reference_density)
        return np.clip((np.log1p(density) - lo) / (hi - lo), 0.0, 1.0)


@dataclass
class PopulationStore:
    base_resolution: int
    tables: dict  # {resolution: ResolutionTable}
    population: np.ndarray  # float32, base resolution, parallel to tables[base].cells

    def table_for(self, resolution: int) -> ResolutionTable:
        return self.tables[resolution]

    @property
    def base(self) -> ResolutionTable:
        return self.tables[self.base_resolution]


def resolution_for_distance(crow_km: float) -> int:
    for limit, resolution in RESOLUTION_BANDS:
        if crow_km < limit:
            return resolution
    return MIN_RESOLUTION


def _step_km_for(resolution: int) -> float:
    edge = h3.average_hexagon_edge_length(resolution, "km")
    inradius = edge * math.sqrt(3) / 2.0
    return inradius * STEP_FRACTION_OF_INRADIUS


def _derive_table(
    cells: np.ndarray, population: np.ndarray, resolution: int
) -> ResolutionTable:
    """Aggregate a finer table up to `resolution`, with fresh anchors.

    Anchors are recomputed per resolution rather than inherited: a res-5 cell
    averages ~50 res-7 cells, which flattens the tail the P99.9 sits in. Reusing
    the fine anchors would make every coarse corridor read as empty.
    """
    parents = np.asarray(change_resolution(cells, resolution), dtype=np.uint64)
    unique, inverse = np.unique(parents, return_inverse=True)
    summed = np.bincount(inverse, weights=population, minlength=len(unique))
    area = np.asarray(cells_area_km2(unique), dtype=np.float64)
    density = (summed / np.maximum(area, 1e-9)).astype(np.float32)

    populated = density[density > 0]
    return ResolutionTable(
        resolution=resolution,
        cells=unique,
        density=density,
        floor_density=float(np.quantile(populated, FLOOR_QUANTILE)),
        reference_density=float(np.quantile(populated, REFERENCE_QUANTILE)),
    )


def _merge_land_cover(
    table: ResolutionTable, layer: "object"
) -> ResolutionTable:
    """Carry one land-cover layer onto a population table's cell array.

    A UNION, not a left join. Kontur only publishes populated hexes, so an
    airport or a port — zero residents, enormous peak traffic — has no row at
    all, and joining onto the population cells would silently drop the very
    cells this feature exists for. Roissy CDG is the canonical case: it read
    181 inhabitants/km2, normalised to 0.000, and was reported as free-flowing
    countryside at 08:00.

    New cells enter with density 0, which is true: nobody lives at Roissy.
    """
    union = np.union1d(table.cells, layer.cells)

    idx = np.minimum(np.searchsorted(table.cells, union), len(table.cells) - 1)
    hit = table.cells[idx] == union
    density = np.where(hit, table.density[idx], 0.0).astype(np.float32)

    idx = np.minimum(np.searchsorted(layer.cells, union), len(layer.cells) - 1)
    hit = layer.cells[idx] == union
    return ResolutionTable(
        resolution=table.resolution,
        cells=union,
        density=density,
        floor_density=table.floor_density,
        reference_density=table.reference_density,
        # Identity values where the land-cover table has nothing: activity 0
        # and friction 1 leave the population term untouched bit for bit.
        lc_activity_q=np.where(hit, layer.activity_q[idx], 0).astype(np.uint8),
        lc_friction_q=np.where(hit, layer.friction_q[idx], 128).astype(np.uint8),
        lc_dominant=np.where(hit, layer.dominant[idx], 255).astype(np.uint8),
    )


def _build_fine_table(
    parent_table: ResolutionTable, layer: "object"
) -> Optional[ResolutionTable]:
    """The res-8 table for short urban corridors, or None.

    Its cell set is every res-8 child of a res-7 cell that carries land cover
    — NOT just the res-8 cells that carry it themselves. A park or a rail yard
    inside a city has no artificial pixels of its own, and a corridor crossing
    one must not read as open countryside for those samples.

    Population density is INHERITED from the res-7 parent, unchanged. The fine
    band adds land-cover detail, not population detail: the parquet is res 7,
    so there is no finer population to had. (Kontur is natively res 8, so a
    res-8 Europe population table is the obvious upgrade — it would sharpen
    this band further without changing anything else here.) The parent's
    density anchors ride along with its values for the same reason.
    """
    import pyarrow as pa
    from h3ronpy import change_resolution_list

    parents = np.asarray(
        np.unique(change_resolution(layer.cells, parent_table.resolution)),
        dtype=np.uint64,
    )
    if parents.size == 0:
        return None

    listed = pa.array(change_resolution_list(parents, FINE_RESOLUTION))
    children = np.asarray(listed.values, dtype=np.uint64)
    # Not a fixed 7 per parent: the 12 pentagons per resolution have 6
    # children, so reshaping would silently misalign everything after the
    # first one.
    lengths = np.diff(np.asarray(listed.offsets, dtype=np.int64))
    parent_of = np.repeat(np.arange(len(parents)), lengths)

    order = np.argsort(children, kind="stable")
    children = children[order]
    parent_of = parent_of[order]

    idx = np.minimum(
        np.searchsorted(parent_table.cells, parents[parent_of]),
        len(parent_table.cells) - 1,
    )
    hit = parent_table.cells[idx] == parents[parent_of]
    density = np.where(hit, parent_table.density[idx], 0.0).astype(np.float32)

    idx = np.minimum(np.searchsorted(layer.cells, children), len(layer.cells) - 1)
    hit = layer.cells[idx] == children
    return ResolutionTable(
        resolution=FINE_RESOLUTION,
        cells=children,
        density=density,
        floor_density=parent_table.floor_density,
        reference_density=parent_table.reference_density,
        lc_activity_q=np.where(hit, layer.activity_q[idx], 0).astype(np.uint8),
        lc_friction_q=np.where(hit, layer.friction_q[idx], 128).astype(np.uint8),
        lc_dominant=np.where(hit, layer.dominant[idx], 255).astype(np.uint8),
    )


def _attach_land_cover(tables: dict, base_resolution: int, store) -> None:
    """Fold a land-cover store into `tables`, in place. `store` None leaves the
    population-only tables, which is exactly what `clc_weight: 0` returns."""
    if store is None:
        return

    for resolution in list(tables):
        layer = store.layer_for(resolution)
        if layer is not None:
            tables[resolution] = _merge_land_cover(tables[resolution], layer)

    fine_layer = store.layer_for(FINE_RESOLUTION)
    if fine_layer is not None and base_resolution in tables:
        fine = _build_fine_table(tables[base_resolution], fine_layer)
        if fine is not None:
            tables[FINE_RESOLUTION] = fine


def load_store(
    population_path: str | Path, land_cover_path: str | Path | None = None
) -> PopulationStore:
    """Build a store from explicit parquet paths — no resolution, no fallback.

    For callers that pin their tables (and check their bytes) themselves: a
    missing or unreadable land-cover file raises here instead of degrading,
    because a silently population-only model is a different model. Pass
    `land_cover_path=None` to ask for the population-only one on purpose.
    """
    from urban_traffic import land_cover

    lc_store = None if land_cover_path is None else land_cover.load_store(land_cover_path)
    return _build_store(Path(population_path), lc_store)


def _load_store() -> PopulationStore:
    """The singleton's store: resolved tables, land cover best-effort.

    Best-effort by design for a server. The land-cover table covers Europe only
    and is an enrichment over a global population model, so a missing or
    unreadable file must degrade to the population-only numbers rather than
    take the endpoint down — and those numbers are exactly what `clc_weight: 0`
    returns anyway.
    """
    from urban_traffic import land_cover

    return _build_store(
        tables.resolve_source(tables.POPULATION), land_cover.try_get_store_sync()
    )


def _build_store(path: Path, lc_store) -> PopulationStore:
    t0 = time.time()
    table = pq.read_table(path, columns=["cell", "population", "density"])

    # The key is `locusgen_*` for historical reasons and MUST stay: it is read
    # from parquet files already built and uploaded to the bucket. Renaming it
    # rejects every existing file until the (25-minute) rebuild is re-run.
    raw_meta = (table.schema.metadata or {}).get(b"locusgen_population")
    if not raw_meta:
        raise RuntimeError(
            f"{path} carries no `locusgen_population` metadata; rebuild it with "
            "scripts/build_population_h3.py (the resolution and the density "
            "anchors live in there, they are not guessable from the rows)."
        )
    meta = json.loads(raw_meta)
    base_resolution = int(meta["resolution"])

    cells = table.column("cell").to_numpy().astype(np.uint64, copy=False)
    population = table.column("population").to_numpy().astype(np.float32, copy=False)
    density = table.column("density").to_numpy().astype(np.float32, copy=False)

    tables = {
        base_resolution: ResolutionTable(
            resolution=base_resolution,
            cells=cells,
            density=density,
            floor_density=float(meta.get("floor_density", 0.0)),
            reference_density=float(meta["reference_density"]),
        )
    }
    for resolution in range(base_resolution - 1, MIN_RESOLUTION - 1, -1):
        tables[resolution] = _derive_table(cells, population, resolution)

    _attach_land_cover(tables, base_resolution, lc_store)

    store = PopulationStore(
        base_resolution=base_resolution, tables=tables, population=population
    )
    summary = ", ".join(
        f"res{r}={len(t.cells):,}"
        + ("+lc" if t.lc_activity_q is not None else "")
        for r, t in sorted(tables.items(), reverse=True)
    )
    log.warning(f"Population H3 store loaded: {summary} in {time.time() - t0:.1f}s")
    return store


# Lazy singleton: built on first use (or by the startup warmup task) under a
# lock so concurrent first requests don't load the file twice.
_store: Optional[PopulationStore] = None
_load_lock = threading.Lock()


def get_store_sync() -> PopulationStore:
    global _store
    if _store is None:
        with _load_lock:
            if _store is None:
                _store = _load_store()
    return _store


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def _distance_matrix_km(sources: np.ndarray, destinations: np.ndarray) -> np.ndarray:
    """(n, m) great-circle kilometres. Reuses core.vectorized_checks."""
    # haversine_matrix takes RADIANS and returns METRES.
    return (
        haversine_matrix(
            np.radians(sources[:, 0])[:, None],
            np.radians(sources[:, 1])[:, None],
            np.radians(destinations[:, 0])[None, :],
            np.radians(destinations[:, 1])[None, :],
        )
        / 1000.0
    )


def _unit_vectors(lat: np.ndarray, lng: np.ndarray) -> np.ndarray:
    latr, lngr = np.radians(lat), np.radians(lng)
    coslat = np.cos(latr)
    return np.stack(
        [coslat * np.cos(lngr), coslat * np.sin(lngr), np.sin(latr)], axis=-1
    )


def _slerp_batch(
    v1: np.ndarray, v2: np.ndarray, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Great-circle interpolation for a flat batch of samples.

    Interpolating lat/lng linearly instead would bend the path off the great
    circle — badly at high latitude and across the antimeridian, which is
    exactly where a "straight line" is least intuitive.
    """
    dot = np.clip((v1 * v2).sum(axis=1), -1.0, 1.0)
    omega = np.arccos(dot)
    sin_omega = np.sin(omega)
    # Coincident endpoints: slerp degenerates (sin(omega) -> 0). Fall back to
    # v1, which is the correct answer for a zero-length corridor.
    degenerate = sin_omega < 1e-9
    safe = np.where(degenerate, 1.0, sin_omega)[:, None]
    points = (
        np.sin((1.0 - t) * omega)[:, None] * v1 + np.sin(t * omega)[:, None] * v2
    ) / safe
    points = np.where(degenerate[:, None], v1, points)

    lat = np.degrees(np.arcsin(np.clip(points[:, 2], -1.0, 1.0)))
    lng = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    return lat, lng


def _within_segment_index(counts: np.ndarray) -> np.ndarray:
    """0..k-1 within each segment, for segments of the given lengths.

    The standard flat-ragged-array trick: a global arange minus each element's
    segment start. Building this with a Python loop is what the batch design
    exists to avoid.
    """
    total = int(counts.sum())
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    return np.arange(total, dtype=np.int64) - starts


def _exclusive_cumsum_by_segment(
    values: np.ndarray, offsets: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """Running total within each segment, excluding the element itself."""
    inclusive = np.cumsum(values)
    before = np.repeat(inclusive[offsets] - values[offsets], counts)
    return inclusive - before - values


# --------------------------------------------------------------------------- #
# The solve
# --------------------------------------------------------------------------- #
@dataclass
class SpeedMatrices:
    """N x M results plus the stats describing how they were produced."""

    speed_factor: np.ndarray
    distance_km: np.ndarray
    road_distance_km: np.ndarray
    normal_duration_seconds: np.ndarray
    congested_duration_seconds: np.ndarray
    delay_seconds: np.ndarray
    peak_exposure: np.ndarray
    max_density_per_km2: np.ndarray
    land_cover_activity: np.ndarray
    resolution_used: np.ndarray
    cells_crossed: np.ndarray
    unique_cells_touched: int
    samples_used: int
    # [(i, j, [cell_id, ...], [speed_factor, ...])] when include_cells.
    per_pair_cells: Optional[list] = None
    # uint8 index into land_cover.BUCKET_NAMES, 255 = crossed no artificial
    # cover at all. Only computed when `need_land_cover_detail`, because a
    # million-corridor matrix would tally 9M counters to answer a question
    # nobody reads at that size.
    dominant_land_cover: Optional[np.ndarray] = None


def _dedupe_points(points: Sequence[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """(unique coordinates, index of each input into them).

    Exact coordinate identity only — lossless. VRP payloads repeat coordinates
    constantly (every service at one depot, every stop at one warehouse), and
    collapsing those costs nothing in accuracy.
    """
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    unique, inverse = np.unique(arr, axis=0, return_inverse=True)
    return unique, inverse.ravel()


def _susceptibility(
    norm: np.ndarray,
    activity: Optional[np.ndarray],
    friction: Optional[np.ndarray],
    params: TrafficParams,
) -> np.ndarray:
    """How congestible a sample is, in [0, 1], before rush hour is applied.

    Population density alone measures where people SLEEP. Land cover supplies
    the two things it cannot see (urban_traffic/land_cover.py):

        demand = pop (+) activity      trip generation population misses —
                                       an industrial estate or an airport
                                       fills roads at 08:00 with no residents

        sus    = friction * demand     street morphology — continuous urban
                                       fabric degrades a given demand far
                                       worse than a motorway corridor does

    (+) is the PROBABILISTIC OR, `a + b - a*b`, not a clipped sum. It saturates
    smoothly at 1 with no discontinuity for the fixed-point solver to oscillate
    around, it is monotone in both arguments, and — the property everything
    else leans on — it returns `a` EXACTLY when b is 0. With friction 1 that
    makes a cell with no artificial cover, or any cell outside the land-cover
    extent, reproduce the population-only model bit for bit, with no branch.

    Clipped to 1 AFTER friction, so `max_slowdown` still bounds the worst case:
    the calibration ceiling does not move, land cover only changes WHICH places
    reach it. Paris 11e was already at 0.400 and stays there.
    """
    demand = norm if activity is None else norm + activity - norm * activity

    # Superlinear in density — see DENSITY_EXPONENT. At the default exponent
    # of 1.0, np.power over tens of millions of samples is a transcendental
    # spelling of the identity — skip it (pow(x, 1.0) == x exactly).
    if params.density_exponent != 1.0:
        demand = np.power(demand, params.density_exponent)

    if friction is None:
        return demand
    return np.clip(friction * demand, 0.0, 1.0)


def _solve_speed_factors(
    norm: np.ndarray,
    activity: Optional[np.ndarray],
    friction: Optional[np.ndarray],
    step_road_km: np.ndarray,
    free_speed_kmh: np.ndarray,
    offsets: np.ndarray,
    counts: np.ndarray,
    departure_seconds_of_day: float,
    departure_weekday: int,
    params: TrafficParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed-point solve: per-sample speed factor, intensity, susceptibility.

    The susceptibility comes back unused by the default path, for callers that
    need the corridor's land-and-people term without the clock — recomputing
    it outside would duplicate the one expensive line in this function.

    When you reach a cell depends on how slow the earlier cells were, which
    depends on when you reached those — see module docstring, point 1. Each
    pass is fully vectorised; the loop is over passes, never over corridors.
    """
    # Hoisted out of the loop: susceptibility does not depend on arrival time,
    # so recomputing it per pass would be pure waste.
    susceptibility = _susceptibility(norm, activity, friction, params)

    speed_factor = np.ones_like(norm)
    peak = np.zeros_like(norm)
    for _ in range(ARRIVAL_SOLVER_PASSES):
        # Seconds spent on each sample's own step, at the current estimate.
        per_sample = step_road_km / (free_speed_kmh * speed_factor) * 3600.0
        elapsed = _exclusive_cumsum_by_segment(per_sample, offsets, counts)
        peak = congestion_intensity(
            elapsed, departure_seconds_of_day, departure_weekday, params
        )
        speed_factor = np.clip(
            1.0 - params.max_slowdown * susceptibility * peak,
            params.min_speed_factor,
            1.0,
        )
    return speed_factor, peak, susceptibility


def travel_speed_factors(
    store: PopulationStore,
    sources: Sequence[tuple[float, float]],
    destinations: Sequence[tuple[float, float]],
    departure: datetime,
    include_cells: bool = False,
    params: TrafficParams = DEFAULT_PARAMS,
    need_density: bool = True,
    need_land_cover_detail: bool = False,
) -> SpeedMatrices:
    """Rush-hour speed factor for every source x destination corridor.

    Corridors are directional and time-dependent: A->B at 07:30 is not B->A at
    07:30, and neither is A->B at 13:00.

    `need_density=False` declares the caller will not read
    `max_density_per_km2` / `cells_crossed` / the cell stats. Corridors that
    cannot reach a peak window are then not sampled at all — their factor is
    exactly 1 by the fixed-point argument in `_seconds_to_first_congestion` — and
    the stats report only what was actually walked. With `need_density=True`
    every corridor is still walked (the density metrics are time-independent);
    only the solver is skipped when no corridor can reach a peak.

    Raises PopulationBudgetExceeded before doing any work if the request
    prices above budget. The budget deliberately prices the FULL walk, before
    the short-circuit — whether a request is accepted must not depend on its
    departure time.
    """
    n, m = len(sources), len(destinations)
    pairs = n * m
    if pairs > MAX_PAIRS:
        raise PopulationBudgetExceeded(
            f"{n:,} sources x {m:,} destinations = {pairs:,} pairs, "
            f"limit is {MAX_PAIRS:,} — split the request"
        )

    departure_sod = (
        departure.hour * 3600 + departure.minute * 60 + departure.second
    )
    departure_weekday = departure.weekday()

    src, src_index = _dedupe_points(sources)
    dst, dst_index = _dedupe_points(destinations)
    crow = _distance_matrix_km(src, dst)
    crow_flat = crow.ravel()
    road_flat = road_distance_km(crow_flat)
    speed_flat = free_flow_speed_kmh(road_flat)
    normal_flat = free_flow_seconds(road_flat)

    # Resolution, and therefore sampling step, is per corridor.
    resolution_flat = np.full(crow_flat.shape, MIN_RESOLUTION, dtype=np.int64)
    for limit, resolution in reversed(RESOLUTION_BANDS):
        resolution_flat[crow_flat < limit] = resolution

    # Promote SHORT corridors to the fine band, but only where the fine table
    # actually has cells — it exists to carry land cover, and outside its
    # extent res 8 would double the sample count to say exactly what res 7
    # already says. Eligibility is per ENDPOINT (one lookup per distinct
    # point, not per pair), which also keeps a corridor that leaves the extent
    # halfway on the coarser, honest band.
    # Gated on clc_weight, not just on the table existing: the fine band is
    # there to resolve LAND COVER inside a town, and its population density is
    # its res-7 parent's either way. With land cover off it would double the
    # samples to say the same thing — and it would stop `clc_weight: 0` from
    # reproducing the population-only model exactly, which is its whole job.
    fine_table = store.tables.get(FINE_RESOLUTION) if params.clc_weight else None
    if fine_table is not None:
        short = crow_flat < FINE_BAND_KM
        if short.any():
            def _inside(points: np.ndarray) -> np.ndarray:
                cells = np.asarray(
                    coordinates_to_cells(points[:, 0], points[:, 1], FINE_RESOLUTION),
                    dtype=np.uint64,
                )
                _, hit = fine_table.locate(cells)
                return hit

            eligible = (_inside(src)[:, None] & _inside(dst)[None, :]).ravel()
            resolution_flat[short & eligible] = FINE_RESOLUTION

    step_by_resolution = {
        r: _step_km_for(r) for r in np.unique(resolution_flat).tolist()
    }
    step_flat = np.array(
        [step_by_resolution[int(r)] for r in resolution_flat], dtype=np.float64
    )
    counts_flat = np.minimum(
        (crow_flat / step_flat).astype(np.int64) + 1, MAX_SAMPLES_PER_PATH
    )
    total_samples = int(counts_flat.sum())

    if total_samples > MAX_TOTAL_SAMPLES:
        raise PopulationBudgetExceeded(
            f"{pairs:,} pairs ({counts_flat.size:,} distinct corridors) need "
            f"{total_samples:,} samples, budget is {MAX_TOTAL_SAMPLES:,} — "
            "reduce the pair count or split the request. Cost tracks total "
            "corridor length, not pair count."
        )

    n_src, n_dst = len(src), len(dst)
    src_vec = _unit_vectors(src[:, 0], src[:, 1])
    dst_vec = _unit_vectors(dst[:, 0], dst[:, 1])
    corridor_src = np.repeat(np.arange(n_src), n_dst)
    corridor_dst = np.tile(np.arange(n_dst), n_src)

    n_corridors = counts_flat.size
    out_speed = np.ones(n_corridors)
    out_peak = np.zeros(n_corridors)
    out_maxdens = np.zeros(n_corridors)
    out_activity = np.zeros(n_corridors)
    out_cells = np.zeros(n_corridors, dtype=np.int64)
    out_dominant = (
        np.full(n_corridors, 255, dtype=np.int64) if need_land_cover_detail else None
    )
    per_corridor_cells: dict = {} if include_cells else None

    # Off-peak short-circuit. A corridor whose free-flow duration stays under
    # `t_star` cannot put any sample inside a peak window, so its factor is
    # exactly 1 (fixed point — see _seconds_to_first_congestion). When the caller
    # reads no density-derived field those corridors are excluded from the
    # walk entirely; otherwise everything is walked for the density metrics
    # and only the solver is skipped when NO corridor can reach a peak.
    t_star = _seconds_to_first_congestion(departure_sod, departure_weekday, params)
    peak_possible = bool(normal_flat.size) and (
        t_star <= 0.0 or float(normal_flat.max()) > t_star
    )
    if need_density or include_cells or t_star <= 0.0:
        # Every corridor walks. t_star == 0 means departure is already inside
        # a window (ramps included): every corridor's first sample is at peak,
        # so nothing is skippable — filtering would only shift chunk
        # composition for zero gain.
        walk_flags = None
    else:
        walk_flags = normal_flat > t_star
        # Precision note: skipping corridors changes which samples share a
        # chunk, and the elapsed-time cumsum accumulates in chunk order, so a
        # WALKED corridor can differ from the walk-everything path by ~1 ulp
        # (~1e-15 relative) — the same sensitivity CHUNK_SAMPLES already has.
        # Skipped corridors are exact by construction; the route's rounding
        # absorbs the rest.

    def process_block(resolution: int, block: np.ndarray) -> tuple:
        """One chunk: sample, convert to cells, look up density, solve.

        Writes this block's slice of every output array — blocks are disjoint,
        so concurrent calls never touch the same elements — and returns what
        must be merged on the main thread: the touched cells and the
        per-corridor cell detail.
        """
        table = store.table_for(resolution)
        counts = counts_flat[block]
        n_segments = len(counts)
        offsets = np.cumsum(counts) - counts
        segment = np.repeat(np.arange(n_segments), counts)

        span = np.maximum(counts - 1, 1)
        t = _within_segment_index(counts) / np.repeat(span, counts)

        v1 = src_vec[corridor_src[block]][segment]
        v2 = dst_vec[corridor_dst[block]][segment]
        lat, lng = _slerp_batch(v1, v2, t)

        cells = np.asarray(
            coordinates_to_cells(lat, lng, resolution), dtype=np.uint64
        )

        # Run compression: at a 0.55-inradius step consecutive samples share a
        # cell ~3x over, so only run representatives are looked up and
        # normalised, and the result is repeated back over each run —
        # bit-identical to probing every sample, minus most of the
        # searchsorted cost. The mask doubles as the crossed-cell counter.
        first_in_run = np.empty(len(cells), dtype=bool)
        first_in_run[0] = True
        np.not_equal(cells[1:], cells[:-1], out=first_in_run[1:])
        first_in_run[offsets] = True
        rep_idx = np.flatnonzero(first_in_run)
        run_lengths = np.diff(rep_idx, append=len(cells))
        rep_cells = cells[rep_idx]
        # ONE searchsorted serves density AND land cover: they share this
        # table's cell array by construction (see _merge_land_cover). This is
        # the entire reason the CLC raster is pre-binned to H3 offline.
        located, rep_hit = table.locate(rep_cells)
        rep_density = np.where(rep_hit, table.density[located], 0.0)
        density = np.repeat(rep_density, run_lengths)

        rep_activity, rep_friction = table.lookup_land_cover(
            located, rep_hit, params.clc_weight
        )
        activity = (
            None if rep_activity is None else np.repeat(rep_activity, run_lengths)
        )
        friction = (
            None if rep_friction is None else np.repeat(rep_friction, run_lengths)
        )
        if rep_activity is not None:
            out_activity[block] = np.maximum.reduceat(activity, offsets)
        if out_dominant is not None and table.lc_dominant is not None:
            # The most-crossed ARTIFICIAL class, counted once per crossed cell
            # rather than per sample so a long straight through one cell does
            # not outvote three short ones. Unbuilt land gets its own slot and
            # is then dropped: "mostly farmland" is true of half of Europe and
            # answers nobody's question, whereas "this corridor is mostly
            # industrial" explains the number next to it.
            # 255 means "no artificial cover" and reaches here two ways: the
            # cell is absent from the population table, or it is present but
            # absent from the land-cover layer (most of the table — the merge
            # is a union). Both fold into the same unbuilt slot; letting 255
            # through would index a 256-wide tally per corridor.
            dominant = np.where(rep_hit, table.lc_dominant[located], 255)
            slot = np.where(dominant < N_LC_BUCKETS, dominant, N_LC_BUCKETS)
            width = N_LC_BUCKETS + 1
            tally = np.bincount(
                segment[first_in_run] * width + slot, minlength=n_segments * width
            ).reshape(n_segments, width)[:, :N_LC_BUCKETS]
            out_dominant[block] = np.where(
                tally.max(axis=1) > 0, tally.argmax(axis=1), 255
            )

        speed_factor = None
        if peak_possible:
            norm = np.repeat(table.normalize(rep_density), run_lengths)
            speed_factor, peak, _ = _solve_speed_factors(
                norm,
                activity,
                friction,
                # Road kilometres represented by one sample of this corridor.
                np.repeat(road_flat[block] / np.maximum(counts, 1), counts),
                np.repeat(speed_flat[block], counts),
                offsets,
                counts,
                departure_sod,
                departure_weekday,
                params,
            )
            # speed_factor = D / sum(d_i / s_i); with a constant step within a
            # corridor this is the plain harmonic mean of the per-sample
            # factors. See module docstring.
            inv = np.bincount(
                segment, weights=1.0 / speed_factor, minlength=n_segments
            )
            out_speed[block] = counts / np.maximum(inv, 1e-12)
            out_peak[block] = (
                np.bincount(segment, weights=peak, minlength=n_segments) / counts
            )
        # else: no corridor in this request reaches a peak window — free flow
        # is the fixed point, out_speed stays 1 and out_peak stays 0; the walk
        # ran only for the density metrics.

        out_maxdens[block] = np.maximum.reduceat(density, offsets)
        out_cells[block] = np.bincount(
            segment[first_in_run], minlength=n_segments
        ).astype(np.int64)

        detail = None
        if include_cells:
            detail = {}
            for local in range(n_segments):
                lo = int(offsets[local])
                hi = lo + int(counts[local])
                keep = first_in_run[lo:hi]
                factors = (
                    [round(float(v), 4) for v in speed_factor[lo:hi][keep]]
                    if speed_factor is not None
                    else [1.0] * int(np.count_nonzero(keep))
                )
                detail[int(block[local])] = (
                    [h3.int_to_str(int(c)) for c in cells[lo:hi][keep]],
                    factors,
                )
        return np.unique(rep_cells), detail

    # Corridors are grouped by resolution: each group probes a different table
    # and uses a different step, so they cannot share a batch.
    tasks: list = []
    for resolution in sorted(step_by_resolution):
        eligible = resolution_flat == resolution
        if walk_flags is not None:
            eligible &= walk_flags
        group = np.flatnonzero(eligible)
        if group.size == 0:
            continue

        # Chunk by SAMPLE count, not corridor count: one 3000-sample leg costs
        # as much as 150 short ones, so chunking by corridors would make peak
        # memory depend on the request's geography.
        position = 0
        while position < group.size:
            end = position + 1
            taken = int(counts_flat[group[position]])
            while (
                end < group.size and taken + counts_flat[group[end]] <= CHUNK_SAMPLES
            ):
                taken += int(counts_flat[group[end]])
                end += 1
            tasks.append((resolution, group[position:end]))
            position = end

    # The hot kernels — the Rust cell conversion, searchsorted, the vectorised
    # numpy passes — all release the GIL, so the shared pool turns a
    # multi-chunk request into genuine wall-clock parallelism. Single-chunk
    # requests skip the pool entirely.
    if len(tasks) > 1 and _solver_threads() > 1:
        outcomes = list(
            _get_solver_pool().map(lambda task: process_block(*task), tasks)
        )
    else:
        outcomes = [process_block(resolution, block) for resolution, block in tasks]

    touched_parts = []
    for touched_cells, detail in outcomes:
        touched_parts.append(touched_cells)
        if detail:
            per_corridor_cells.update(detail)
    unique_touched = (
        int(np.unique(np.concatenate(touched_parts)).size) if touched_parts else 0
    )
    samples_walked = (
        total_samples
        if walk_flags is None
        else int(counts_flat[walk_flags].sum())
    )

    # Divide out the congestion the caller's own router already applied. FLAT,
    # so it needs no corridor walk and survives the off-peak short-circuit —
    # a skipped corridor is still exactly `divisor`, not 1.
    #
    # This pushes the factor ABOVE 1 off-peak, which is the honest answer: at
    # 03:00 a router carrying a daytime average is pessimistic and the road is
    # faster than it claims. The ]0, 1] range only ever held against a true
    # free-flow baseline.
    divisor = baseline_divisor(params.router_mode)
    if divisor != 1.0:
        out_speed = out_speed * divisor

    # A zero-length corridor (a point against itself, common on a matrix
    # diagonal) has no travel to slow down, and nothing to correct either.
    # Left alone it would report the factor of its single cell — a confusing
    # thing to read next to a 0 s duration.
    out_speed = np.where(crow_flat > 0, out_speed, 1.0)
    congested_flat = normal_flat / np.maximum(out_speed, 1e-9)

    # Scatter the distinct-corridor results back over the full N x M matrix.
    corridor_of_pair = src_index[:, None] * n_dst + dst_index[None, :]

    def expand(flat: np.ndarray) -> np.ndarray:
        return flat[corridor_of_pair]

    cells_by_pair = None
    if per_corridor_cells is not None:
        cells_by_pair = [
            (i, j, *per_corridor_cells[int(corridor_of_pair[i, j])])
            for i in range(n)
            for j in range(m)
        ]

    return SpeedMatrices(
        speed_factor=expand(out_speed),
        distance_km=expand(crow_flat),
        road_distance_km=expand(road_flat),
        normal_duration_seconds=expand(normal_flat),
        congested_duration_seconds=expand(congested_flat),
        delay_seconds=expand(congested_flat - normal_flat),
        peak_exposure=expand(out_peak),
        max_density_per_km2=expand(out_maxdens),
        land_cover_activity=expand(out_activity),
        resolution_used=expand(resolution_flat),
        cells_crossed=expand(out_cells),
        unique_cells_touched=unique_touched,
        samples_used=samples_walked,
        per_pair_cells=cells_by_pair,
        dominant_land_cover=None if out_dominant is None else expand(out_dominant),
    )


def point_density(
    store: PopulationStore, lat: float, lng: float, resolution: Optional[int] = None
) -> dict:
    """Density and normalised density for a single point."""
    resolution = resolution or store.base_resolution
    table = store.table_for(resolution)
    cell = h3.latlng_to_cell(lat, lng, resolution)
    density = table.lookup_density(np.array([cell], dtype=np.uint64))
    return {
        "cell": h3.int_to_str(cell),
        "resolution": resolution,
        "density_per_km2": round(float(density[0]), 1),
        "normalized": round(float(table.normalize(density)[0]), 4),
        "floor_density": round(table.floor_density, 1),
        "reference_density": round(table.reference_density, 1),
        "attribution": ATTRIBUTION,
    }


def place_susceptibility(
    store: PopulationStore,
    lat: Sequence[float] | np.ndarray,
    lng: Sequence[float] | np.ndarray,
    params: TrafficParams = DEFAULT_PARAMS,
) -> np.ndarray:
    """How congestible each point is, in [0, 1] — the clock-free half of the model.

    For callers that route on a real road network and only need the per-place
    term: the speed factor of a stretch of road at a moment is then
    `clip(1 - max_slowdown * susceptibility * congestion_intensity(t),
    min_speed_factor, 1)`, which is what `travel_speed_factors` applies to each
    sample of a corridor.

    Reads exactly what a short corridor through the point reads: the fine
    res-8 table where its cell carries land cover (and land cover is on),
    otherwise the base res-7 table at the point's own res-7 cell. The two res-7
    cells can differ — H3 is not spatially nested, so the res-7 cell holding a
    point is not always the parent of the point's res-8 cell — which is why this
    mirrors the corridor's per-endpoint eligibility rather than taking the
    parent. `tests/test_place.py` checks the two agree.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lng = np.asarray(lng, dtype=np.float64)
    base = store.base
    cells = np.asarray(coordinates_to_cells(lat, lng, base.resolution), dtype=np.uint64)
    tables_ = np.zeros(len(lat), dtype=np.int64)  # 0 base, 1 fine

    fine_table = store.tables.get(FINE_RESOLUTION) if params.clc_weight else None
    if fine_table is not None:
        fine_cells = np.asarray(
            coordinates_to_cells(lat, lng, FINE_RESOLUTION), dtype=np.uint64
        )
        _, eligible = fine_table.locate(fine_cells)
        cells = np.where(eligible, fine_cells, cells)
        tables_ = eligible.astype(np.int64)

    out = np.zeros(len(lat), dtype=np.float64)
    for code, table in ((0, base), (1, fine_table)):
        mask = tables_ == code
        if table is None or not mask.any():
            continue
        located, hit = table.locate(cells[mask])
        density = np.where(hit, table.density[located], 0.0)
        activity, friction = table.lookup_land_cover(located, hit, params.clc_weight)
        out[mask] = _susceptibility(table.normalize(density), activity, friction, params)
    return out


def describe_departure(departure: datetime, seconds: float) -> str:
    """ISO timestamp `seconds` after departure — the arrival clock time."""
    return (departure + timedelta(seconds=float(seconds))).isoformat(timespec="seconds")
