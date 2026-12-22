"""Train the TF-IDF + logistic regression baseline and track it in MLflow."""
import argparse
from pathlib import Path

import joblib
import mlflow
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from training.data import OUT, read_rows

MODEL = Path("models/baseline.joblib")


def load(name):
    texts, labels = zip(*read_rows(OUT / f"{name}.csv"))
    return list(texts), list(labels)


def score(model, name):
    texts, labels = load(name)
    predicted = model.predict(texts)
    return {
        f"{name}_macro_f1": f1_score(labels, predicted, average="macro"),
        f"{name}_accuracy": accuracy_score(labels, predicted),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true",
                        help="score the saved model on the test set; do this once, after tuning")
    args = parser.parse_args()
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("banking77")

    if args.final:
        with mlflow.start_run(run_name="baseline-final"):
            metrics = score(joblib.load(MODEL), "test")
            mlflow.log_metrics(metrics)
        print(metrics)
        return

    texts, labels = load("train")
    best_f1, best_model = -1.0, None
    for alpha in (1.0, 0.3, 0.1, 0.03):
        with mlflow.start_run(run_name=f"baseline-alpha{alpha}"):
            model = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                LogisticRegression(alpha=alpha, max_iter=1000),
            ).fit(texts, labels)
            metrics = score(model, "val")
            mlflow.log_param("alpha", alpha)
            mlflow.log_metrics(metrics)
        print(f"alpha={alpha}: {metrics}")
        if metrics["val_macro_f1"] > best_f1:
            best_f1, best_model = metrics["val_macro_f1"], model
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL)
    print(f"saved {MODEL} (val macro-F1 {best_f1:.3f})")


if __name__ == "__main__":
    main()
