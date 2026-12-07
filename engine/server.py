"""
HTTP API over the fleet engine. The web app's agent tools and its dashboard
both call these endpoints.

    cd engine && python -m uvicorn server:app --port 8002
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from engine import SIGNAL_GROUPS, get_engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_engine()  # load flights, fit signatures + detector (cached on disk)
    yield


app = FastAPI(title="Flight log engine", lifespan=lifespan)


def _guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class FlightQuery(BaseModel):
    hardware: str | None = None
    subsystem: str | None = None
    sort_by: str = "peak_score"
    descending: bool = True
    limit: int = Field(default=20, ge=1, le=100)


class SignalQuery(BaseModel):
    flight: str
    groups: list[str] = Field(default_factory=lambda: ["vibration"], description=f"any of {SIGNAL_GROUPS}")
    t0: float | None = None
    t1: float | None = None
    max_points: int = Field(default=500, ge=50, le=3000)


class EventQuery(BaseModel):
    subsystem: str | None = None
    min_score: float | None = None
    hardware: str | None = None
    limit: int = Field(default=20, ge=1, le=100)


class SimilarQuery(BaseModel):
    event_id: str
    limit: int = Field(default=8, ge=1, le=30)


@app.get("/health")
def health():
    e = get_engine()
    return {"ok": True, "flights": len(e.flights), "events": len(e.events)}


@app.get("/fleet")
def fleet():
    return get_engine().fleet_summary()


@app.post("/flights")
def flights(q: FlightQuery):
    return _guard(get_engine().list_flights, q.hardware, q.subsystem, q.sort_by, q.descending, q.limit)


@app.get("/flight/{flight_id}")
def flight(flight_id: str):
    return _guard(get_engine().flight, flight_id)


@app.post("/signals")
def signals(q: SignalQuery):
    return _guard(get_engine().signals, q.flight, q.groups, q.t0, q.t1, q.max_points)


@app.post("/events")
def events(q: EventQuery):
    return _guard(get_engine().search_events, q.subsystem, q.min_score, q.hardware, q.limit)


@app.get("/explain/{event_id}")
def explain(event_id: str):
    return _guard(get_engine().explain, event_id)


@app.post("/similar")
def similar(q: SimilarQuery):
    return _guard(get_engine().similar, q.event_id, q.limit)


@app.get("/signatures")
def signatures():
    return get_engine().signatures()


@app.get("/benchmark")
def benchmark():
    b = get_engine().benchmark
    if b is None:
        raise HTTPException(status_code=404, detail="No benchmark yet. Run: python benchmark.py")
    return b
