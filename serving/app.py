"""HTTP API for the intent model."""
import os
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, StringConstraints

from serving.model import IntentModel


class Message(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    intent: str
    confidence: float
    model_version: str


def create_app(model=None, version=None):
    @asynccontextmanager
    async def lifespan(app):
        # Load before accepting traffic, so a broken model never reports healthy.
        app.state.model = model or IntentModel(os.getenv("MODEL_PATH", "models/distilbert-onnx/int8.onnx"))
        app.state.version = version or os.getenv("MODEL_VERSION", "dev")
        app.state.model.predict("warm up")
        yield

    app = FastAPI(title="Banking intent service", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "model_version": request.app.state.version}

    @app.post("/predict")
    def predict(message: Message, request: Request) -> Prediction:
        intent, confidence = request.app.state.model.predict(message.text)
        return Prediction(intent=intent, confidence=round(confidence, 4),
                          model_version=request.app.state.version)

    return app


app = create_app()
