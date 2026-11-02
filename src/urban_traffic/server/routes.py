"""Routes for the urban-traffic model.

Estimates how much slower than free-flow a crow-fly corridor is, given when
you leave. The model — and the several things about it that are
counter-intuitive — lives in urban_traffic/engine.py; read that module's
docstring before changing any number here.

Authentication is the deployment's business, not this module's: mount the
router with the deployment's own dependency, e.g.

    app.include_router(router, dependencies=[Depends(check_authorization([...]))])

`urban_traffic.server.app.create_app(dependencies=...)` does exactly that.
"""

import asyncio
from dataclasses import replace
from datetime import datetime
from typing import List, Literal, Optional

import numpy as np
import orjson
from fastapi import APIRouter, HTTPException, Response

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from urban_traffic.land_cover import (
    ATTRIBUTION as LAND_COVER_ATTRIBUTION,
    BUCKET_NAMES,
)
from urban_traffic.engine import (
    ATTRIBUTION,
    DEFAULT_PARAMS,
    MAX_DETAIL_PAIRS,
    METRIC_FIELDS,
    PopulationBudgetExceeded,
    TrafficParams,
    describe_departure,
    get_store_sync,
    parse_diurnal_profile,
    point_density,
    travel_speed_factors,
)

router = APIRouter(tags=["Traffic"])

# Legs are priced one corridor at a time (~0.3 ms each), so the ceiling is about
# response size and request latency, not the sampling budget: 5 000 legs is a
# very large multi-day plan and answers in ~1.5 s.
MAX_LEGS = 5000

# Decimals per metric, shared by BOTH response formats so the same request
# returns byte-identical numbers whichever shape it asked for.
ROUNDING = {
    "distance_km": 2,
    "delay_ratio": 3,
    "road_distance_km": 2,
    "normal_duration_seconds": 0,
    "congested_duration_seconds": 0,
    "delay_seconds": 0,
    "max_density_per_km2": 1,
}
DEFAULT_ROUNDING = 3


def _round(metric: str, value: float):
    decimals = ROUNDING.get(metric, DEFAULT_ROUNDING)
    return int(round(float(value))) if decimals == 0 else round(float(value), decimals)


def _delay(normal: float, congested: float) -> int:
    """Delay derived from the ROUNDED durations, not rounded independently.

    Rounding all three separately lets `delay != congested - normal` by a
    second, which reads as a bug to anyone checking the arithmetic.
    """
    return _round("congested_duration_seconds", congested) - _round(
        "normal_duration_seconds", normal
    )


def _seconds_matrix(arr) -> "np.ndarray":
    return np.rint(np.asarray(arr)).astype(np.int64)


def _matrix(result, metric: str) -> "np.ndarray":
    """One metric's full matrix, rounded, still numpy.

    Handing rounded arrays straight to orjson (OPT_SERIALIZE_NUMPY in `_json`)
    serialises ~13x faster than building Python lists and skips the
    intermediate-list blow-up (+317 MB on an 8-metric million-pair response).
    np.rint/np.round are round-half-even like Python's round; a tie can land
    one ulp away from the old list path, nothing more. delay_seconds is still
    derived from the ROUNDED durations (same rule as `_delay`) so
    `delay == congested - normal` holds exactly in the output.
    """
    if metric == "delay_seconds":
        return _seconds_matrix(result.congested_duration_seconds) - _seconds_matrix(
            result.normal_duration_seconds
        )
    decimals = ROUNDING.get(metric, DEFAULT_ROUNDING)
    arr = np.asarray(getattr(result, metric))
    return _seconds_matrix(arr) if decimals == 0 else np.round(arr, decimals)


def _json(payload: dict) -> Response:
    return Response(
        content=orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY),
        media_type="application/json",
    )


# ── request schemas ──────────────────────────────────────────────────────────

Metric = Literal[
    "speed_factor",
    "distance_km",
    "road_distance_km",
    "normal_duration_seconds",
    "congested_duration_seconds",
    "delay_seconds",
    "peak_exposure",
    "max_density_per_km2",
    "land_cover_activity",
]


class PathPoint(BaseModel):
    """One end of a corridor — wool's point shape: `id`, `lat`, `lon`.

    `lon` is the spelling used by wool and by everything downstream of it
    (`PointSchema` in core/dataframe_parsers.py, `PointResponse`, the DuckDB
    parsers), so a caller can hand us the points it already has. `lng` is
    accepted as an alias because the TypeScript side and this service's own
    depot-recommendation models spell it that way — rejecting it would just
    make callers translate for no reason.
    """

    model_config = ConfigDict(populate_by_name=True)

    id: Optional[str] = Field(
        default=None,
        description="Echoed back on the result. Defaults to the array index.",
        examples=["depot-lille"],
    )
    lat: float = Field(ge=-90, le=90, examples=[48.8566])
    lon: float = Field(
        ge=-180,
        le=180,
        validation_alias=AliasChoices("lon", "lng"),
        description="Longitude. `lng` is accepted as an alias.",
        examples=[2.3522],
    )


class SpeedFactorRequest(BaseModel):
    sources: List[PathPoint] = Field(
        min_length=1,
        description="Origins. Every source is scored against every destination.",
    )
    destinations: Optional[List[PathPoint]] = Field(
        default=None,
        description=(
            "Destinations. **Omit it (or send `null`/`[]`) to reuse `sources`**, "
            "which gives the square N x N matrix a VRP normally wants — every "
            "stop to every other stop. The diagonal is a zero-length corridor "
            "and returns a factor of 1.0."
        ),
    )
    departure_time: datetime = Field(
        description=(
            "When the vehicle leaves, ISO 8601, **local wall-clock time**. This "
            "is the whole point of the endpoint: the same corridor scores "
            "differently at 07:30 and at 13:00. The date matters too — weekends "
            "have no rush hour. There is no timezone database here, so the "
            "origin's clock is carried along the whole corridor; correct for a "
            "fleet inside one country, wrong for Lisbon to Warsaw."
        ),
        examples=["2026-07-27T07:30:00"],
    )
    format: Literal["detail", "matrix"] = Field(
        default="detail",
        description=(
            "`detail` returns one object per pair with every metric — readable, "
            f"capped at {MAX_DETAIL_PAIRS:,} pairs. `matrix` returns the id "
            "headers once plus a row-major array per requested metric, which is "
            "the only usable shape at thousands x thousands."
        ),
    )
    metrics: List[Metric] = Field(
        default_factory=lambda: ["speed_factor"],
        description=(
            "`matrix` format only: which matrices to serialise. Defaults to "
            "`speed_factor` alone — this is the lever that keeps a large "
            "response small."
        ),
    )
    include_cells: bool = Field(
        default=False,
        description=(
            "`detail` format only: add the crossed H3 cells and the speed factor "
            "in each. Verbose; for debugging a single corridor."
        ),
    )
    model: Optional["TrafficModel"] = Field(
        default=None,
        description=(
            "Override the congestion assumptions for this call. Every field is "
            "optional and falls back to the deployment default. The response "
            "echoes the resolved values, so a response's `model` block can be "
            "pasted back into a request to reproduce it."
        ),
    )

    @model_validator(mode="after")
    def _default_destinations_to_sources(self) -> "SpeedFactorRequest":
        """Missing/empty `destinations` means "the same points" — a square matrix.

        Resolved here rather than in the handler so `destinations` is non-empty
        for everything downstream: the endpoint, the budget pricing and the id
        echo can all take `len(...)` without a None check, and a caller
        building this model directly gets the same behaviour as one posting
        JSON.
        """
        if not self.destinations:
            self.destinations = self.sources
        return self


# ── response schemas ─────────────────────────────────────────────────────────
# Endpoints return pre-serialized orjson Responses (skipping FastAPI's
# validation/serialization pass), so these models exist for the OpenAPI doc —
# they are the public contract, keep them in sync with what the service emits.


class SpeedFactorResult(BaseModel):
    """One corridor, at the requested departure time."""

    source_id: str
    destination_id: str
    speed_factor: float = Field(
        description=(
            "The headline number. **Divide your router's duration by it**: "
            "0.5 = twice the travel time, 2.0 = half.\n\n"
            "It can exceed 1 whenever `router_mode` triggers the baked-in "
            "congestion correction (the default for `car`) — off-peak, a "
            "router carrying a daytime average is pessimistic and the honest "
            "answer is that the road is faster than it says. Against a TRUE "
            "free-flow baseline (`router_mode` containing `here`, or `truck`) "
            "it stays inside ]0, 1]."
        ),
        examples=[0.864],
    )
    distance_km: float = Field(description="Crow-fly distance")
    road_distance_km: float = Field(description="Estimated driving distance (crow-fly +20%)")
    normal_duration_seconds: int = Field(description="Free-flow travel time")
    congested_duration_seconds: int = Field(
        description="Travel time at the requested departure time"
    )
    delay_seconds: int = Field(description="congested minus normal")
    arrival_time: str = Field(
        description="Departure + congested duration, ISO 8601",
        examples=["2026-07-27T13:32:11"],
    )
    peak_exposure: float = Field(
        description="Share of the corridor travelled during rush hour, 0-1"
    )
    max_density_per_km2: float = Field(description="Densest cell crossed")
    land_cover_activity: float = Field(
        description=(
            "Peak trip-generation potential from LAND USE along the corridor, "
            "0-1 — the part population density cannot see. An airport or an "
            "industrial estate scores high with no residents at all; farmland "
            "and forest score 0. Europe only (Corine Land Cover); 0 everywhere "
            "else, which leaves the population-only answer untouched."
        ),
        examples=[0.592],
    )
    dominant_land_cover: Optional[str] = Field(
        default=None,
        description=(
            "Most-crossed built-up class, or null if the corridor crosses none. "
            "This is the explanation for the number beside it: a corridor at "
            "0.63 from an empty-looking area reads `airport`."
        ),
        examples=["airport"],
    )
    resolution: int = Field(
        description=(
            "H3 resolution used. Drops as the corridor lengthens (7 -> 6 -> 5) "
            "because a crow-fly line is a poorer stand-in for the real road the "
            "further it runs."
        )
    )
    cells_crossed: int
    cells: Optional[List[str]] = Field(
        default=None, description="Crossed H3 cell ids, in order (`include_cells` only)"
    )
    cell_speed_factors: Optional[List[float]] = Field(
        default=None,
        description="Speed factor in each crossed cell (`include_cells` only)",
    )


class TrafficModel(BaseModel):
    """The tunable assumptions behind the numbers.

    Accepted on the request (every field optional — anything omitted keeps the
    deployment default) and echoed back RESOLVED on the response, so a `model`
    block from any response can be pasted straight into a request to reproduce
    it exactly.
    """

    # The ONLY model in this codebase that forbids extras, deliberately.
    # Everywhere else an unknown field is harmless noise; here it is a tuning
    # knob that silently did nothing — `{"max_slowdow": 0.9}` would return a
    # perfectly normal 200 with untouched defaults, and the caller would
    # believe they had changed the model. Failing loudly is worth the
    # inconsistency.
    model_config = ConfigDict(extra="forbid")

    diurnal_profile: Optional[List[List[float]]] = Field(
        default=None,
        min_length=2,
        description=(
            "The shape of congestion over the day: `[[hour, intensity], ...]`, "
            "hour in `[0, 24)` and intensity in `[0, 1]`, linearly interpolated "
            "and wrapping at midnight. Intensity multiplies `max_slowdown`, so "
            "`1.0` marks the worst hour and `0.0` means free-flowing.\n\n"
            "**This replaced the old `morning_peak`/`evening_peak`/"
            "`ramp_minutes` windows.** Those applied congestion for 2h30 a day "
            "and exactly zero the rest of the time; measured against HERE, "
            "reality is a plateau that never drops below 0.74 of the morning "
            "peak between 08:00 and 18:00. A delivery planned at 10:00 used to "
            "get no congestion at all.\n\n"
            "Add knots to refine it — half-hours, a lunch dip, a local pattern. "
            "The default is fitted on French cities; anywhere else it is a "
            "guess, and this is the field that fixes that."
        ),
        examples=[[[0, 0], [6, 0.18], [8, 1.0], [12, 0.74], [16, 0.98], [20, 0.42], [22, 0]]],
    )
    max_slowdown: Optional[float] = Field(
        default=None,
        ge=0,
        lt=1,
        description=(
            "Speed lost at maximum density at the profile's worst hour — the "
            "amplitude the profile shape is multiplied by. The default 0.31 "
            "means a route entirely inside a dense core at 08:00 runs at 0.69. "
            "It is fitted, not chosen: corridors across four French cities "
            "scored against HERE's routing engine, which returns the congested "
            "and free-flow duration for a departure time."
        ),
        examples=[0.31],
    )
    min_speed_factor: Optional[float] = Field(
        default=None,
        gt=0,
        le=1,
        description="Hard floor on the returned factor, keeping it inside ]0, 1]",
        examples=[0.1],
    )
    density_exponent: Optional[float] = Field(
        default=None,
        gt=0,
        le=4,
        description=(
            "How sharply congestion onsets with density. 1.0 (linear) is the "
            "default and is deliberate: low density at rush hour is LOW impact, "
            "not NO impact. At 2.0 rural land costs 0.6% of speed instead of 6%, "
            "which reads as no impact at all."
        ),
        examples=[1.0],
    )
    weekend_peak: Optional[bool] = Field(
        default=None,
        description=(
            "Apply the peak windows on Saturday and Sunday too. Off by default. "
            "Real weekend city traffic exists but follows a broad midday hump, "
            "not commuter peaks — switching this on without also moving the "
            "windows penalises 08:00 and lets 14:00 through, which is backwards."
        ),
        examples=[False],
    )
    router_mode: Optional[str] = Field(
        default=None,
        description=(
            "The routing profile whose duration you will apply this factor to. "
            "Defaults to `car`.\n\n"
            "Most tuned profiles bake in an **average** congestion and never "
            "say so — measured over 4,977 French trajectories, a tuned OSRM "
            "agrees with HERE on distance to 0.1% but returns durations "
            "1.15-1.25x longer than a true free-flow, and on 83% of them it is "
            "already slower than HERE *with* traffic. So `car` divides that "
            "average out (`/1.15`) before applying congestion; without it, "
            "`router_time / speed_factor` counts the same slowdown twice and "
            "is **worse than applying no model at all**.\n\n"
            "The correction is skipped when the mode contains `here` (HERE's "
            "`baseDuration` is already a true free-flow) or is exactly `truck` "
            "(heavy-vehicle profiles are slow for reasons that are not "
            "congestion, and the 1.15 was fitted on cars).\n\n"
            "Consequence: with the correction on, **`speed_factor` exceeds 1 "
            "off-peak** — at 03:00 a router carrying a daytime average is "
            "pessimistic and the road really is faster than it says."
        ),
        examples=["car"],
    )
    clc_weight: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "How much of the Corine Land Cover signal to apply, 0-1. Land cover "
            "supplies what population density cannot see: trip generation with "
            "no residents (an airport, an industrial estate, a port) and street "
            "morphology (continuous urban fabric degrades far worse than a "
            "motorway corridor). **0 reproduces the population-only model "
            "exactly**, to the last bit, which makes this the A/B switch. 1 is "
            "the calibrated default. Europe only; elsewhere the value has no "
            "effect. At 0 short corridors also stay on the coarse H3 band, "
            "since the fine one exists only to resolve land cover."
        ),
        examples=[1.0],
    )

    def to_params(self) -> TrafficParams:
        """Overlay the provided fields onto the deployment defaults."""
        supplied = self.model_dump(exclude_none=True)
        if "diurnal_profile" in supplied:
            try:
                supplied["diurnal_profile"] = parse_diurnal_profile(
                    supplied["diurnal_profile"], "diurnal_profile"
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return replace(DEFAULT_PARAMS, **supplied)


# `SpeedFactorRequest.model` forward-references TrafficModel, which is defined
# below it (the request schemas read top-down, the model is a response shape
# too). Pydantic needs the reference resolved once both exist.
SpeedFactorRequest.model_rebuild()


class SpeedFactorStats(BaseModel):
    pairs: int
    unique_cells_touched: int
    samples_used: int = Field(
        description=(
            "Total points actually sampled. The request budget prices the "
            "worst case (every corridor walked) and is unaffected. 0 when no "
            "corridor could reach a peak window and no density metric was "
            "requested — every factor is then exactly 1 by construction and "
            "the walk was skipped."
        )
    )


class SpeedFactorDetailResponse(BaseModel):
    departure_time: str
    attribution: str = Field(examples=[ATTRIBUTION])
    model: TrafficModel
    format: Literal["detail"]
    results: List[SpeedFactorResult]
    stats: SpeedFactorStats


class SpeedFactorMatrixResponse(BaseModel):
    departure_time: str
    attribution: str
    model: TrafficModel
    format: Literal["matrix"]
    source_ids: List[str] = Field(description="Row order of every matrix")
    destination_ids: List[str] = Field(description="Column order of every matrix")
    matrices: dict = Field(
        description=(
            "One row-major `[len(sources)][len(destinations)]` array per requested "
            "metric. `speed_factor` is rounded to 3 decimals and durations to whole "
            "seconds — enough precision, and what keeps a million-cell response "
            "near 6 MB."
        ),
        examples=[{"speed_factor": [[0.864, 1.0]]}],
    )
    stats: SpeedFactorStats


class TrafficLeg(BaseModel):
    """One drive between two consecutive stops, at the time the vehicle leaves.

    A tour is a chain of these, each with its OWN departure time — which is why
    `/traffic/speed-factor` cannot answer it: that endpoint prices every corridor
    at one shared departure.
    """

    model_config = ConfigDict(populate_by_name=True)

    id: Optional[str] = Field(
        default=None,
        description="Echoed back on the result. Defaults to the array index.",
    )
    origin: PathPoint = Field(
        validation_alias=AliasChoices("from", "origin"),
        description="Where the vehicle leaves from. Spelled `from` on the wire.",
    )
    destination: PathPoint = Field(
        validation_alias=AliasChoices("to", "destination"),
        description="Where it arrives. Spelled `to` on the wire.",
    )
    departure_time: datetime = Field(
        description="When it leaves this leg's origin, ISO 8601 local wall-clock.",
        examples=["2026-07-27T07:30:00"],
    )


class LegsRequest(BaseModel):
    legs: List[TrafficLeg] = Field(min_length=1, max_length=MAX_LEGS)
    model: Optional[TrafficModel] = Field(
        default=None,
        description="Same override block as `/traffic/speed-factor`; echoed back resolved.",
    )


class LegImpact(BaseModel):
    id: str
    speed_factor: float = Field(
        description="]0, 1] — 1 = free-flowing, 0.5 = twice the travel time.",
        examples=[0.72],
    )
    distance_km: float = Field(description="Crow-fly distance")
    normal_duration_seconds: int
    congested_duration_seconds: int
    delay_seconds: int = Field(description="congested minus normal")
    peak_exposure: float = Field(description="Share of the leg driven at rush hour, 0-1")


class LegsSummary(BaseModel):
    """The whole plan as one number, for a KPI or a scenario comparison.

    `speed_factor` is the total free-flow time over the total congested time —
    the distance-weighted harmonic mean of the legs, which is the same aggregate
    the model already uses inside a single corridor. Averaging the per-leg
    factors instead would let a 200 m leg count as much as a 40 km one.
    """

    legs: int
    speed_factor: float
    worst_speed_factor: float = Field(description="The single most congested leg")
    normal_duration_seconds: int
    congested_duration_seconds: int
    delay_seconds: int
    delay_ratio: float = Field(
        description="Extra driving time as a share of free-flow: 0.12 = +12%",
        examples=[0.12],
    )


class LegsResponse(BaseModel):
    attribution: str
    model: TrafficModel
    legs: List[LegImpact]
    summary: LegsSummary


class PointDensityResponse(BaseModel):
    cell: str = Field(examples=["871fb4675ffffff"])
    resolution: int
    density_per_km2: float
    normalized: float = Field(
        description="0-1 on this resolution's own log scale; what the traffic model consumes"
    )
    floor_density: float
    reference_density: float
    attribution: str


# ── endpoints ────────────────────────────────────────────────────────────────


def _ids(points, prefix: str) -> List[str]:
    return [p.id if p.id is not None else f"{prefix}{i}" for i, p in enumerate(points)]


def _bucket_name(result, i: int, j: int) -> Optional[str]:
    """Land-cover class name for one corridor, or None.

    None covers two different things on purpose — the corridor crossed no
    built-up land, or the land-cover table is not loaded at all (it is Europe
    only, and a missing file degrades rather than fails). Both mean "no
    land-cover explanation for this number", which is what the field is for.
    """
    if result.dominant_land_cover is None:
        return None
    index = int(result.dominant_land_cover[i, j])
    return BUCKET_NAMES[index] if index < len(BUCKET_NAMES) else None





@router.post(
    "/traffic/speed-factor",
    response_model=SpeedFactorDetailResponse,
    responses={
        200: {
            "model": SpeedFactorMatrixResponse,
            "description": "When `format` is `matrix`",
        }
    },
)
async def speed_factor(
    body: SpeedFactorRequest,
) -> Response:
    """How much slower than free-flow is this corridor, leaving at this time?

    Returns a factor in ]0, 1]: **1 = normal speed, 0.5 = twice the travel
    time**. Multiply your normal duration by `1 / speed_factor`.

    Every source is scored against every destination. **Omit `destinations` to
    reuse `sources`**, which gives the square N x N matrix a VRP normally wants.

    The model walks the crow-fly line, and for each H3 cell it crosses asks two
    questions: how dense is it, and *what time is it when you get there* —
    which depends on how congested everything before it was, so arrival times
    are solved as a fixed point. Congestion needs **both** factors: dense city
    at 13:00 adds nothing, empty motorway at 08:00 adds nothing, dense city at
    08:00 adds a lot, and low density during rush hour adds a little.

    This is the rush-hour **delta only**. Baseline urban slowness is already
    priced into the underlying speed model (a 12 km trip free-flows at 31 km/h,
    a 480 km one at 90), so do not double-count it.

    Corridors are directional and time-dependent — A to B at 07:30, B to A at
    07:30 and A to B at 13:00 are three different answers.

    Population data: Kontur Population, CC BY 4.0.
    """
    n, m = len(body.sources), len(body.destinations)
    pairs = n * m
    if body.format == "detail" and pairs > MAX_DETAIL_PAIRS:
        raise HTTPException(
            status_code=413,
            detail=(
                f"{n:,} x {m:,} = {pairs:,} pairs is too many for `format: "
                f'"detail"` (limit {MAX_DETAIL_PAIRS:,}). Use `format: "matrix"`, '
                "which returns the ids once and a row-major array per metric."
            ),
        )

    metrics = list(dict.fromkeys(body.metrics)) or ["speed_factor"]
    unknown = [metric for metric in metrics if metric not in METRIC_FIELDS]
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown metric(s): {unknown}")

    source_ids = _ids(body.sources, "s")
    destination_ids = _ids(body.destinations, "d")
    sources = [(p.lat, p.lon) for p in body.sources]
    destinations = [(p.lat, p.lon) for p in body.destinations]
    departure = body.departure_time
    # Resolved OUTSIDE the worker thread so a bad override 422s directly
    # instead of surfacing as a 500 from inside asyncio.to_thread.
    params = (body.model or TrafficModel()).to_params()
    # Does the response read any density-derived field? `detail` always does
    # (max_density_per_km2 / cells_crossed sit in every result row); a matrix
    # call only if that metric was requested. When it does not, corridors
    # that cannot reach a peak window are not even sampled — the common
    # off-peak matrix call answers in milliseconds.
    need_density = (
        body.format == "detail"
        or "max_density_per_km2" in metrics
        or "land_cover_activity" in metrics
    )
    # Only `detail` carries the name, and it is capped at MAX_DETAIL_PAIRS, so
    # the per-corridor tally it costs is bounded by construction.
    need_land_cover_detail = body.format == "detail"

    def run() -> dict:
        store = get_store_sync()
        # Resolve clc_weight against what is actually LOADED, and solve with
        # the resolved value so the echo cannot drift from the behaviour.
        #
        # The land-cover table is Europe-only and degrades to absent — a
        # missing or unreadable file must not take the endpoint down. But
        # echoing back the requested 1.0 while nothing applied is the failure
        # this API refuses everywhere else (see TrafficModel's extra="forbid"):
        # the caller believes they turned something on, sees identical numbers
        # for 0 and 1, and has no way to tell a no-op apart from a no-effect.
        # The `model` block is documented as reproducible by pasting it back,
        # so it has to report what ran.
        effective = params
        if params.clc_weight and store.base.lc_activity_q is None:
            effective = replace(params, clc_weight=0.0)

        result = travel_speed_factors(
            store,
            sources,
            destinations,
            departure,
            include_cells=body.include_cells and body.format == "detail",
            params=effective,
            need_density=need_density,
            need_land_cover_detail=need_land_cover_detail,
        )
        # Attribution lists what actually fed THIS answer. Both licences
        # require it, so claiming land cover when it did not load would be a
        # false licence notice, not a harmless extra string.
        attribution = ATTRIBUTION
        if effective.clc_weight:
            attribution = f"{ATTRIBUTION}; {LAND_COVER_ATTRIBUTION}"
        head = {
            "departure_time": departure.isoformat(),
            "attribution": attribution,
            "model": effective.as_dict(),
            "format": body.format,
        }
        stats = {
            "pairs": pairs,
            "unique_cells_touched": result.unique_cells_touched,
            "samples_used": result.samples_used,
        }

        if body.format == "matrix":
            head["source_ids"] = source_ids
            head["destination_ids"] = destination_ids
            head["matrices"] = {metric: _matrix(result, metric) for metric in metrics}
            return {**head, "stats": stats}

        cells_by_pair = {}
        if result.per_pair_cells:
            cells_by_pair = {
                (i, j): (ids, factors) for i, j, ids, factors in result.per_pair_cells
            }
        results = []
        for i in range(n):
            for j in range(m):
                row = {
                    "source_id": source_ids[i],
                    "destination_id": destination_ids[j],
                    "speed_factor": _round("speed_factor", result.speed_factor[i, j]),
                    "distance_km": _round("distance_km", result.distance_km[i, j]),
                    "road_distance_km": _round(
                        "road_distance_km", result.road_distance_km[i, j]
                    ),
                    "normal_duration_seconds": _round(
                        "normal_duration_seconds", result.normal_duration_seconds[i, j]
                    ),
                    "congested_duration_seconds": _round(
                        "congested_duration_seconds",
                        result.congested_duration_seconds[i, j],
                    ),
                    "delay_seconds": _delay(
                        result.normal_duration_seconds[i, j],
                        result.congested_duration_seconds[i, j],
                    ),
                    "arrival_time": describe_departure(
                        departure, result.congested_duration_seconds[i, j]
                    ),
                    "peak_exposure": _round(
                        "peak_exposure", result.peak_exposure[i, j]
                    ),
                    "max_density_per_km2": _round(
                        "max_density_per_km2", result.max_density_per_km2[i, j]
                    ),
                    "land_cover_activity": _round(
                        "land_cover_activity", result.land_cover_activity[i, j]
                    ),
                    "dominant_land_cover": _bucket_name(result, i, j),
                    "resolution": int(result.resolution_used[i, j]),
                    "cells_crossed": int(result.cells_crossed[i, j]),
                }
                if (i, j) in cells_by_pair:
                    row["cells"], row["cell_speed_factors"] = cells_by_pair[(i, j)]
                results.append(row)
        return {**head, "results": results, "stats": stats}

    try:
        return _json(await asyncio.to_thread(run))
    except PopulationBudgetExceeded as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc


@router.post("/traffic/legs", response_model=LegsResponse)
async def traffic_legs(
    body: LegsRequest,
) -> Response:
    """How much traffic does each leg of a tour actually hit?

    `/traffic/speed-factor` prices every corridor at ONE departure time, which a
    tour does not have: leg 3 leaves when leg 2 arrived. This takes the legs with
    their own departure times and returns a factor per leg — enough to paint a
    route green-to-red — plus one `summary` for the whole plan.

    Cost is one corridor per leg (~0.3 ms each), not the N x N of a matrix call,
    so a 500-stop day answers in well under a second.

    Population data: Kontur Population, CC BY 4.0.
    """
    params = (body.model or TrafficModel()).to_params()
    legs = body.legs
    ids = [leg.id if leg.id is not None else f"l{i}" for i, leg in enumerate(legs)]

    def run() -> dict:
        store = get_store_sync()
        # Same resolve-against-what-is-loaded rule as /traffic/speed-factor: the
        # echoed model must describe what actually ran, not what was asked for.
        effective = params
        if params.clc_weight and store.base.lc_activity_q is None:
            effective = replace(params, clc_weight=0.0)

        rows = []
        total_normal = 0.0
        total_congested = 0.0
        # Seeded from the legs, not from 1.0: with the `car` baseline correction
        # every factor can sit ABOVE 1 off-peak, and a hardcoded 1.0 would then
        # report a worst leg that does not exist.
        worst = None
        for leg_id, leg in zip(ids, legs):
            result = travel_speed_factors(
                store,
                [(leg.origin.lat, leg.origin.lon)],
                [(leg.destination.lat, leg.destination.lon)],
                leg.departure_time,
                params=effective,
                # No density field is read back, so an off-peak leg short-circuits
                # to a factor of exactly 1 without being sampled at all.
                need_density=False,
            )
            normal = float(result.normal_duration_seconds[0, 0])
            congested = float(result.congested_duration_seconds[0, 0])
            factor = float(result.speed_factor[0, 0])
            total_normal += normal
            total_congested += congested
            worst = factor if worst is None else min(worst, factor)
            rows.append(
                {
                    "id": leg_id,
                    "speed_factor": _round("speed_factor", factor),
                    "distance_km": _round("distance_km", result.distance_km[0, 0]),
                    "normal_duration_seconds": _round("normal_duration_seconds", normal),
                    "congested_duration_seconds": _round(
                        "congested_duration_seconds", congested
                    ),
                    "delay_seconds": _delay(normal, congested),
                    "peak_exposure": _round(
                        "peak_exposure", result.peak_exposure[0, 0]
                    ),
                }
            )

        normal_total = _round("normal_duration_seconds", total_normal)
        congested_total = _round("congested_duration_seconds", total_congested)
        summary = {
            "legs": len(rows),
            "speed_factor": _round(
                "speed_factor", total_normal / total_congested if total_congested else 1.0
            ),
            "worst_speed_factor": _round("speed_factor", worst if worst is not None else 1.0),
            "normal_duration_seconds": normal_total,
            "congested_duration_seconds": congested_total,
            # Summed from the per-leg values so the detail adds up to the total.
            "delay_seconds": sum(row["delay_seconds"] for row in rows),
            "delay_ratio": _round(
                "delay_ratio",
                (total_congested - total_normal) / total_normal if total_normal else 0.0,
            ),
        }
        attribution = ATTRIBUTION
        if effective.clc_weight:
            attribution = f"{ATTRIBUTION}; {LAND_COVER_ATTRIBUTION}"
        return {
            "attribution": attribution,
            "model": effective.as_dict(),
            "legs": rows,
            "summary": summary,
        }

    try:
        return _json(await asyncio.to_thread(run))
    except PopulationBudgetExceeded as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc


@router.get("/traffic/density-at", response_model=PointDensityResponse)
async def density_at(
    lat: float,
    lon: Optional[float] = None,
    lng: Optional[float] = None,
    resolution: Optional[int] = None,
) -> Response:
    """Population density of the H3 cell containing a point.

    The input the traffic model consumes, exposed on its own — the quickest way
    to confirm the reference table is loaded and calibrated. `resolution`
    defaults to the table's base (7); pass 5 or 6 to see what a long corridor
    would read.

    Longitude is `lon` (wool's spelling); `lng` is accepted as an alias. A
    query parameter cannot carry two names the way a body field can, so both
    are declared and exactly one must be supplied.
    """
    longitude = lon if lon is not None else lng
    if longitude is None:
        raise HTTPException(status_code=422, detail="lon (or lng) is required")
    if abs(lat) > 90 or abs(longitude) > 180:
        raise HTTPException(
            status_code=422, detail="lat must be within ±90 and lon within ±180"
        )
    store = get_store_sync()
    if resolution is not None and resolution not in store.tables:
        raise HTTPException(
            status_code=422, detail=f"resolution must be one of {sorted(store.tables)}"
        )

    def run() -> dict:
        return point_density(store, lat, longitude, resolution)

    return _json(await asyncio.to_thread(run))
