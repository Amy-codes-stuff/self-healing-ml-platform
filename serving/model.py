"""Run the ONNX intent model without PyTorch."""
import json
import os
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MAX_LENGTH = 96


class IntentModel:
    """Expects config.json and tokenizer.json beside the .onnx file."""

    def __init__(self, path, threads=None):
        path = Path(path)
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        self.labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]
        self.tokenizer = Tokenizer.from_file(str(path.parent / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(MAX_LENGTH)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or int(os.getenv("MODEL_THREADS", "2"))
        # Parallel runs fight over the same CPUs, so extra requests wait their turn.
        self.slots = threading.BoundedSemaphore(int(os.getenv("MODEL_CONCURRENCY", "1")))
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def predict(self, text):
        encoded = self.tokenizer.encode(text)
        inputs = {
            "input_ids": np.array([encoded.ids], dtype=np.int64),
            "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
        }
        with self.slots:
            logits = self.session.run(["logits"], inputs)[0][0]
        scores = np.exp(logits - logits.max())
        scores /= scores.sum()
        best = int(scores.argmax())
        return self.labels[best], float(scores[best])
