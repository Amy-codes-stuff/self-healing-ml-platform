"""Decide whether a model is good enough to release. Exits with 1 if it is blocked."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from serving.model import IntentModel
from training.data import OUT, read_rows


def decide(measured, limits):
    """Return the reasons to block a model; an empty list means it passes."""
    reasons = []
    if measured["messages"] < limits["min_messages"]:
        reasons.append(f"only {measured['messages']} messages scored, need {limits['min_messages']}")
    # "not >=" also blocks a score that is NaN.
    if not measured["macro_f1"] >= limits["min_macro_f1"]:
        reasons.append(f"macro-F1 {measured['macro_f1']} is below {limits['min_macro_f1']}")
    if not measured["p95_ms"] <= limits["max_p95_ms"]:
        reasons.append(f"p95 {measured['p95_ms']} ms is above {limits['max_p95_ms']} ms")
    return reasons


def measure(model, rows):
    model.predict("warm up")
    predicted, times = [], []
    for text, _ in rows:
        started = time.perf_counter()
        predicted.append(model.predict(text)[0])
        times.append((time.perf_counter() - started) * 1000)
    expected = [label for _, label in rows]
    return {
        "messages": len(rows),
        "macro_f1": round(float(f1_score(expected, predicted, average="macro", zero_division=0)), 4),
        "p95_ms": round(float(np.percentile(times, 95)), 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/release"))
    model_dir = parser.parse_args().model_dir
    limits = json.loads(Path("quality_gate.json").read_text(encoding="utf-8"))
    measured = measure(IntentModel(model_dir / "int8.onnx"), read_rows(OUT / "val.csv"))
    reasons = decide(measured, limits)
    verdict = "BLOCKED" if reasons else "PASSED"
    lines = [
        f"### Quality gate: {verdict}", "",
        "| Check | Result | Limit |", "|---|---:|---:|",
        f"| Macro-F1 | {measured['macro_f1']} | at least {limits['min_macro_f1']} |",
        f"| p95 latency | {measured['p95_ms']} ms | at most {limits['max_p95_ms']} ms |",
        f"| Messages scored | {measured['messages']} | at least {limits['min_messages']} |", "",
        *[f"- {reason}" for reason in reasons],
    ]
    print("\n".join(lines))
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    if os.getenv("GITHUB_ACTIONS"):
        # Annotations show the result without opening the logs.
        print(f"::{'error' if reasons else 'notice'} title=Quality gate {verdict}::"
              f"macro-F1 {measured['macro_f1']}, p95 {measured['p95_ms']} ms")
    raise SystemExit(1 if reasons else 0)


if __name__ == "__main__":
    main()
