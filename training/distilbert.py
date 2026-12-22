"""Fine-tune DistilBERT on Banking77 and track it in MLflow."""
import argparse
import random
import time
from pathlib import Path

import mlflow
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from training.data import OUT, SEED, read_rows

BASE = "distilbert-base-uncased"
MODEL = Path("models/distilbert")
MAX_LENGTH = 96


def batches(rows, size, tokenizer, label_ids, shuffle=False):
    rows = list(rows)
    if shuffle:
        random.shuffle(rows)
    for i in range(0, len(rows), size):
        texts, labels = zip(*rows[i:i + size])
        inputs = tokenizer(list(texts), padding=True, truncation=True,
                           max_length=MAX_LENGTH, return_tensors="pt")
        yield inputs, torch.tensor([label_ids[label] for label in labels])


@torch.inference_mode()
def score(model, tokenizer, rows, name, device):
    model.eval()
    expected, predicted = [], []
    for inputs, labels in batches(rows, 64, tokenizer, model.config.label2id):
        logits = model(**inputs.to(device)).logits
        predicted += logits.argmax(-1).tolist()
        expected += labels.tolist()
    return {
        f"{name}_macro_f1": f1_score(expected, predicted, average="macro"),
        f"{name}_accuracy": accuracy_score(expected, predicted),
    }


def train(args, device):
    random.seed(SEED)
    torch.manual_seed(SEED)
    train_rows, val_rows = (read_rows(OUT / f"{name}.csv") for name in ("train", "val"))
    if args.limit:
        train_rows = train_rows[:args.limit]
    names = sorted({label for _, label in val_rows})
    label_ids = {name: i for i, name in enumerate(names)}

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(names), label2id=label_ids,
        id2label=dict(enumerate(names)), dtype=torch.float32,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * -(-len(train_rows) // args.batch_size)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    with mlflow.start_run(run_name="smoke" if args.limit else "distilbert"):
        mlflow.log_params({"base": BASE, "epochs": args.epochs, "lr": args.lr,
                           "batch_size": args.batch_size, "train_rows": len(train_rows)})
        for epoch in range(1, args.epochs + 1):
            model.train()
            started, total = time.time(), 0.0
            for inputs, labels in batches(train_rows, args.batch_size, tokenizer,
                                          label_ids, shuffle=True):
                with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                    loss = model(**inputs.to(device), labels=labels.to(device)).loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                # A lower scale means the optimizer step was skipped.
                if scaler.get_scale() >= old_scale:
                    schedule.step()
                optimizer.zero_grad(set_to_none=True)
                total += loss.item() * len(labels)
            metrics = score(model, tokenizer, val_rows, "val", device)
            metrics["train_loss"] = total / len(train_rows)
            mlflow.log_metrics(metrics, step=epoch)
            print(f"epoch {epoch} ({time.time() - started:.0f}s): {metrics}", flush=True)
            if metrics["val_macro_f1"] > best_f1:
                best_f1 = metrics["val_macro_f1"]
                if not args.limit:
                    model.save_pretrained(MODEL)
                    tokenizer.save_pretrained(MODEL)
        mlflow.log_metric("best_val_macro_f1", best_f1)
    if device == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print(f"best val macro-F1: {best_f1:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="quick check on this many rows; saves no model")
    parser.add_argument("--final", action="store_true",
                        help="score the saved model on the test set; do this once, after tuning")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("banking77")
    if not args.final:
        train(args, device)
        return
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    with mlflow.start_run(run_name="distilbert-final"):
        metrics = score(model, tokenizer, read_rows(OUT / "test.csv"), "test", device)
        mlflow.log_metrics(metrics)
    print(metrics)


if __name__ == "__main__":
    main()
