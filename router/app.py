"""Send a chosen share of traffic to the canary model and the rest to the stable one."""
import os
import random
import secrets
from contextlib import asynccontextmanager
from typing import Annotated

import httpx2
from fastapi import FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

MAX_BODY = 10_000
# Connecting inside the cluster takes a few ms, so give up on a dead pod quickly.
TIMEOUT = httpx2.Timeout(3, connect=0.25)


class Split(BaseModel):
    canary_percent: Annotated[int, Field(ge=0, le=100, strict=True)]


def create_app(urls=None, token=None, transport=None, pick=lambda: random.random() * 100):
    urls = urls or {track: os.getenv(f"{track.upper()}_URL", f"http://intent-{track}")
                    for track in ("stable", "canary")}
    token = token if token is not None else os.getenv("ADMIN_TOKEN", "")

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
        try:
            response = await app.state.client.post(
                urls[track] + "/predict", content=body, headers={"Content-Type": "application/json"})
        except httpx2.TransportError:
            return None
        return None if response.status_code >= 500 else response

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/predict")
    async def predict(request: Request):
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY:
                raise HTTPException(413, "message is too large")
        first = "canary" if pick() < app.state.canary_percent else "stable"
        # Predictions change nothing, so it is safe to retry a failed one on stable.
        for track in (first, "stable"):
            response = await call(track, bytes(body))
            if response is not None:
                return Response(response.content, response.status_code, media_type="application/json",
                                headers={"X-First-Track": first, "X-Served-By": track})
        raise HTTPException(502, "no model could answer")

    @app.get("/split")
    async def get_split(x_admin_token: Annotated[str, Header()] = "") -> Split:
        check_token(x_admin_token)
        return Split(canary_percent=app.state.canary_percent)

    @app.put("/split")
    async def set_split(split: Split, x_admin_token: Annotated[str, Header()] = "") -> Split:
        check_token(x_admin_token)
        app.state.canary_percent = split.canary_percent
        return split

    return app


app = create_app()
