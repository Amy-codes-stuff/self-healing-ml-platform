"""Score the saved models on one split and measure how certain the difference is."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from serving.model import IntentModel
from training.data import OUT, SEED, read_rows

BASELINE = Path("models/baseline.joblib")
DISTILBERT = Path("models/distilbert")
INT8 = Path("models/distilbert-onnx/int8.onnx")
RESULTS = Path("results")


@torch.inference_mode()
def predict_distilbert(texts):
    tokenizer = AutoTokenizer.from_pretrained(DISTILBERT)
    model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT).eval()
    predicted = []
    for i in range(0, len(texts), 64):
        inputs = tokenizer(texts[i:i + 64], padding=True, truncation=True,
                           max_length=96, return_tensors="pt")
        predicted += [model.config.id2label[j] for j in model(**inputs).logits.argmax(-1).tolist()]
    return predicted


def macro_f1(expected, predicted):
    return f1_score(expected, predicted, average="macro", zero_division=0)


def gain_interval(expected, first, second, rounds=1000):
    """95% bootstrap interval for the macro-F1 gain of second over first."""
    _, codes = np.unique(np.concatenate([expected, first, second]), return_inverse=True)
    expected, first, second = codes.reshape(3, -1)
    rng = np.random.default_rng(SEED)
    gains = []
    for _ in range(rounds):
        i = rng.integers(0, len(expected), len(expected))
        gains.append(macro_f1(expected[i], second[i]) - macro_f1(expected[i], first[i]))
    return [round(float(x), 4) for x in np.percentile(gains, [2.5, 97.5])]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    split = parser.parse_args().split
    texts, expected = map(list, zip(*read_rows(OUT / f"{split}.csv")))
    int8 = IntentModel(INT8)
    predicted = {
        "baseline": list(joblib.load(BASELINE).predict(texts)),
        "distilbert": predict_distilbert(texts),
        "distilbert_int8": [int8.predict(text)[0] for text in texts],
    }
    expected_array = np.array(expected)
    right = {name: np.array(p) == expected_array for name, p in predicted.items()}
    result = {
        "split": split,
        "messages": len(texts),
        "models": {name: {"macro_f1": round(macro_f1(expected, p), 4),
                          "accuracy": round(accuracy_score(expected, p), 4),
                          "wrong": int((~right[name]).sum())} for name, p in predicted.items()},
        "macro_f1_gain_95ci": gain_interval(expected, predicted["baseline"], predicted["distilbert"]),
        "only_baseline_right": int((right["baseline"] & ~right["distilbert"]).sum()),
        "only_distilbert_right": int((right["distilbert"] & ~right["baseline"]).sum()),
        "model_sha256": {"baseline": sha256(BASELINE),
                         "distilbert": sha256(DISTILBERT / "model.safetensors"),
                         "distilbert_int8": sha256(INT8)},
    }
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(result, indent=2)
    (RESULTS / f"comparison_{split}.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
