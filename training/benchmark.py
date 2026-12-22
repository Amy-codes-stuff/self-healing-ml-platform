"""Compare PyTorch, ONNX and INT8 on accuracy, size and one-message latency (tuning set)."""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from serving.model import MAX_LENGTH, IntentModel
from training.data import OUT, read_rows

THREADS = 2
MAX_F1_LOSS = 0.005
ONNX = Path("models/distilbert-onnx")
SOURCE = Path("models/distilbert")
BASELINE = Path("models/baseline.joblib")


def pytorch_predictor():
    torch.set_num_threads(THREADS)
    tokenizer = AutoTokenizer.from_pretrained(SOURCE)
    model = AutoModelForSequenceClassification.from_pretrained(SOURCE).eval()

    @torch.inference_mode()
    def predict(text):
        inputs = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        return model.config.id2label[int(model(**inputs).logits.argmax())]
    return predict


def main():
    baseline = joblib.load(BASELINE)
    fp32, int8 = (IntentModel(ONNX / f"{n}.onnx", THREADS) for n in ("fp32", "int8"))
    predictors = {
        "tfidf_baseline": (lambda t: str(baseline.predict([t])[0]), BASELINE),
        "pytorch": (pytorch_predictor(), SOURCE / "model.safetensors"),
        "onnx_fp32": (lambda t: fp32.predict(t)[0], ONNX / "fp32.onnx"),
        "onnx_int8": (lambda t: int8.predict(t)[0], ONNX / "int8.onnx"),
    }
    texts, expected = zip(*read_rows(OUT / "val.csv"))
    for predict, _ in predictors.values():
        for text in texts[:20]:
            predict(text)

    names = list(predictors)
    predicted, times = {n: [] for n in names}, {n: [] for n in names}
    for i, text in enumerate(texts):
        # Rotate the order so no version always runs first.
        for name in names[i % len(names):] + names[:i % len(names)]:
            started = time.perf_counter()
            predicted[name].append(predictors[name][0](text))
            times[name].append((time.perf_counter() - started) * 1000)

    models = {}
    for name in names:
        p50, p95 = np.percentile(times[name], [50, 95])
        models[name] = {
            "size_mb": round(predictors[name][1].stat().st_size / 1e6, 1),
            "p50_ms": round(float(p50), 2), "p95_ms": round(float(p95), 2),
            "macro_f1": round(f1_score(expected, predicted[name], average="macro"), 4),
            "accuracy": round(accuracy_score(expected, predicted[name]), 4),
            "same_as_pytorch": round(float(np.mean(np.array(predicted[name]) == np.array(predicted["pytorch"]))), 4),
        }
    loss = models["pytorch"]["macro_f1"] - models["onnx_int8"]["macro_f1"]
    result = {"split": "val", "messages": len(texts), "threads": THREADS, "models": models,
              "int8_macro_f1_loss": round(loss, 4), "max_allowed_loss": MAX_F1_LOSS,
              "int8_accepted": loss <= MAX_F1_LOSS}
    text = json.dumps(result, indent=2)
    Path("results/serving_benchmark.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
