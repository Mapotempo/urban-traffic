"""Urban traffic speed-factor model on H3 population density and land cover.

Deliberately EMPTY of re-exports: the engine runs in processes with no web
stack (an optimiser worker, a benchmark generator), and re-exporting the HTTP
app here would make `import urban_traffic.engine` pull in FastAPI.

    from urban_traffic.engine import load_store, place_susceptibility  # library
    from urban_traffic.engine import get_store_sync, travel_speed_factors
    from urban_traffic.server.app import create_app                   # HTTP
"""

__version__ = "0.1.0"
