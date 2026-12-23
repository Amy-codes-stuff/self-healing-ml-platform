"""Send a chosen share of traffic to the canary model and the rest to the stable one."""
import os
import random
import secrets
import time
from contextlib import asynccontextmanager
from typing import Annotated

import httpx2
from fastapi import FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

MAX_BODY = 10_000
# Connecting inside the cluster takes a few ms, so give up on a dead pod quickly.
TIMEOUT = httpx2.Timeout(3, connect=0.25)


TRACKS = ("stable", "canary")
SECONDS = (.005, .01, .015, .02, .03, .04, .05, .075, .1, .15, .2, .25, .3, .4, .5, 1, 2, 3)


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter("router_requests", "Answers sent to users", ["code"], registry=self.registry)
        self.attempts = Counter("router_attempts", "Calls to each model: ok, rejected (4xx) or error",
                                ["track", "outcome"], registry=self.registry)
        self.seconds = Histogram("router_attempt_seconds", "Time taken by each call to a model",
                                 ["track"], buckets=SECONDS, registry=self.registry)
        self.canary_percent = Gauge("router_canary_percent", "Share of traffic meant for the canary",
                                    registry=self.registry)
        # Start every series at zero, so the first error shows up as an increase.
        for code in ("200", "502"):
            self.requests.labels(code)
        for track in TRACKS:
            self.seconds.labels(track)
            for outcome in ("ok", "rejected", "error"):
                self.attempts.labels(track, outcome)


class Split(BaseModel):
    canary_percent: Annotated[int, Field(ge=0, le=100, strict=True)]


def create_app(urls=None, token=None, transport=None, pick=lambda: random.random() * 100):
    urls = urls or {track: os.getenv(f"{track.upper()}_URL", f"http://intent-{track}")
                    for track in TRACKS}
    token = token if token is not None else os.getenv("ADMIN_TOKEN", "")
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app):
        # The split lives in memory, so a restarted router sends everything to stable.
        app.state.canary_percent = 0
        async with httpx2.AsyncClient(transport=transport, timeout=TIMEOUT) as client:
            app.state.client = client
            yield

    app = FastAPI(title="Model router", lifespan=lifespan)

    def check_token(given):
        if not token:
            raise HTTPException(503, "ADMIN_TOKEN is not set")
        if not secrets.compare_digest(given.encode(), token.encode()):
            raise HTTPException(401, "wrong or missing X-Admin-Token")

    async def call(track, body):
        """Return the model's response, or None if it failed."""
        started = time.perf_counter()
        try:
            response = await app.state.client.post(
                urls[track] + "/predict", content=body, headers={"Content-Type": "application/json"})
        except httpx2.TransportError:
            response = None
        metrics.seconds.labels(track).observe(time.perf_counter() - started)
        if response is None or response.status_code >= 500:
            metrics.attempts.labels(track, "error").inc()
            return None
        metrics.attempts.labels(track, "ok" if response.status_code < 400 else "rejected").inc()
        return response

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/metrics")
    async def get_metrics():
        return Response(generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.post("/predict")
    async def predict(request: Request):
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY:
                metrics.requests.labels("413").inc()
                raise HTTPException(413, "message is too large")
        first = "canary" if pick() < app.state.canary_percent else "stable"
        # Predictions change nothing, so it is safe to retry a failed one on stable.
        for track in (first, "stable"):
            response = await call(track, bytes(body))
            if response is not None:
                metrics.requests.labels(str(response.status_code)).inc()
                return Response(response.content, response.status_code, media_type="application/json",
                                headers={"X-First-Track": first, "X-Served-By": track})
        metrics.requests.labels("502").inc()
        raise HTTPException(502, "no model could answer")

    @app.get("/split")
    async def get_split(x_admin_token: Annotated[str, Header()] = "") -> Split:
        check_token(x_admin_token)
        return Split(canary_percent=app.state.canary_percent)

    @app.put("/split")
    async def set_split(split: Split, x_admin_token: Annotated[str, Header()] = "") -> Split:
        check_token(x_admin_token)
        app.state.canary_percent = split.canary_percent
        metrics.canary_percent.set(split.canary_percent)
        return split

    return app


app = create_app()
