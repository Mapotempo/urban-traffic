"""The HTTP surface mounts, answers, and runs the deployment's dependencies."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi import Depends, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from urban_traffic import engine  # noqa: E402
from urban_traffic.server.app import create_app  # noqa: E402

from conftest import CENTRE  # noqa: E402


@pytest.fixture
def served_tables(synthetic_paths, monkeypatch):
    """Point the server's lazy singleton at the synthetic tables."""
    monkeypatch.setenv("POPULATION_H3_PATH", str(synthetic_paths["population"]))
    monkeypatch.setenv("LAND_COVER_H3_PATH", str(synthetic_paths["land_cover"]))
    monkeypatch.delenv("GCS_BUCKET_NAME", raising=False)
    monkeypatch.setattr(engine, "_store", None)
    from urban_traffic import land_cover

    monkeypatch.setattr(land_cover, "_store", None)
    yield
    monkeypatch.setattr(engine, "_store", None)
    monkeypatch.setattr(land_cover, "_store", None)


def test_density_at_answers(served_tables) -> None:
    client = TestClient(create_app())
    response = client.get("/traffic/density-at", params={"lat": CENTRE[0], "lon": CENTRE[1]})
    assert response.status_code == 200
    assert "density_per_km2" in response.json()


def test_injected_dependency_guards_every_route(served_tables) -> None:
    def deny() -> None:
        raise HTTPException(status_code=401, detail="no key")

    client = TestClient(create_app(dependencies=[Depends(deny)]))
    assert client.get("/traffic/density-at", params={"lat": CENTRE[0], "lon": CENTRE[1]}).status_code == 401
    assert client.post("/traffic/speed-factor", json={}).status_code == 401
    assert client.post("/traffic/legs", json={}).status_code == 401
