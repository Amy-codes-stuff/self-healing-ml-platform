"""Versions that are broken on purpose, to check that the controller rolls them back."""
import os
import random
import time

from serving.app import create_app
from serving.model import IntentModel

FAULT = os.environ["FAULT"]


class FaultyModel(IntentModel):
    def __init__(self, path):
        super().__init__(path)
        self.started = time.monotonic()
        if FAULT == "wrong":
            self.labels[:5] = self.labels[1:5] + self.labels[:1]

    def predict(self, text):
        if FAULT == "slow":
            time.sleep(0.08)
        # Healthy at first, like a memory leak, so only live monitoring can catch it.
        if FAULT == "late" and time.monotonic() - self.started > 100 and random.random() < 0.2:
            raise RuntimeError("fault injected for testing")
        return super().predict(text)


app = create_app(FaultyModel(os.environ["MODEL_PATH"]))
