"""Urban traffic API — the speed-factor model, served on its own.

Answers "if I leave at 07:30, how much slower than free-flow is this leg?" as a
factor in ]0, 1]: 1 = normal, 0.5 = twice the travel time. Multiply a normal
duration by 1 / speed_factor.

    POST /traffic/speed-factor   N x M corridor matrix at one departure time
    POST /traffic/legs           one factor per leg of a solved plan, + summary
    GET  /traffic/density-at     population density under one point

The model itself lives in `urban_traffic/engine.py`; read that module's docstring
before changing anything, three of its properties are counter-intuitive (arrival
times are solved by iteration, resolution DROPS as corridors lengthen, and time
is local wall-clock at the origin).

WHY A LIBRARY FIRST. The factor multiplies a *baseline*, and only the caller
knows which one: applied to a router that already bakes congestion into its
free-flow, an absolute factor double-counts and makes the prediction worse than
doing nothing. So the callers that matter import the engine in-process — an
optimiser building time-dependent matrices calls `engine.travel_speed_factors`,
a benchmark generator working on a road graph calls `engine.place_susceptibility`
— and never go through this HTTP app. The app exists for callers that cannot.

MEMORY. Size containers against ~880 MB RESIDENT per worker, not the 246 MB the
two reference tables retain (Kontur population + Corine land cover, merged onto
shared arrays). The gap is real and it does not come back: `_derive_table` and
`_merge_land_cover` run unions, sorts and searchsorteds over 9M-cell arrays, and
the ~600 MB of glibc heap that fragments around the retained tables is never
returned to the OS — malloc_trim(0) reclaims about 150 MB of it. Measured on
Linux/glibc with the production tables; an earlier revision of this docstring
quoted the retained figure, and a 2 GB container sized on it OOM-killed its
workers under ordinary traffic.

The store is a lazy module-level singleton built on first use, so a worker never
asked for traffic never pays for it — but EVERY route here loads it, including a
single-point /traffic/density-at, so in practice every worker that sees any
request pays in full. That is why this app runs one gunicorn worker: a second one
buys a duplicate store and no throughput.

PER-REQUEST MEMORY IS NOT BOUNDED. MAX_PAIRS and MAX_TOTAL_SAMPLES in
urban_traffic/engine.py price CPU, not RSS. On top of the store, a solve costs
~250 MB per in-flight chunk (POPULATION_SOLVER_THREADS of them at once) plus the
output matrices, which are ~1.6 GB at the 4M-pair ceiling. Pin the thread count
per deployment — the auto default cannot see a container CPU quota.
"""

from typing import Sequence

from fastapi import FastAPI
from fastapi.params import Depends
from fastapi.responses import ORJSONResponse

from urban_traffic.server.routes import router as traffic_router


def create_app(
    *, dependencies: Sequence[Depends] = (), title: str = "Urban Traffic API", **fastapi_kwargs
) -> FastAPI:
    """A FastAPI app serving the traffic routes.

    `dependencies` run on every route — that is where a deployment plugs its
    authentication in. Anything else (root path, middlewares, tracing) is the
    deployment's to add on the returned app.
    """
    app = FastAPI(title=title, default_response_class=ORJSONResponse, **fastapi_kwargs)
    app.include_router(traffic_router, dependencies=list(dependencies))
    return app


# `uvicorn urban_traffic.server.app:traffic_app` — unauthenticated, for
# local use and for deployments that authenticate upstream.
traffic_app = create_app()
