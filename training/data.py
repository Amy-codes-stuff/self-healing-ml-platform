"""Clean Banking77 and split it without leaking messages between splits."""
import csv
import random
from collections import defaultdict
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")
SEED = 42


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [(" ".join(r["text"].split()), r["category"].strip()) for r in csv.DictReader(f)]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "category"])
        writer.writerows(rows)


def clean(rows, exclude=()):
    """Drop blanks, repeats, messages with conflicting labels, and excluded messages."""
    labels = defaultdict(set)
    for text, label in rows:
        labels[text.casefold()].add(label)
    seen = {text.casefold() for text, _ in exclude}
    kept = []
    for text, label in rows:
        key = text.casefold()
        if text and label and key not in seen and len(labels[key]) == 1:
            seen.add(key)
            kept.append((text, label))
    return kept


def split(rows, val=0.1, replay=0.1, seed=SEED):
    """Split each intent separately so every split contains every intent."""
    groups = defaultdict(list)
    for row in rows:
        groups[row[1]].append(row)
    rng = random.Random(seed)
    out = {"train": [], "val": [], "replay": []}
    for label in sorted(groups):
        group = groups[label]
        if len(group) < 3:
            raise ValueError(f"{label!r} needs at least 3 messages, found {len(group)}")
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val))
        n_replay = max(1, round(len(group) * replay))
        out["val"] += group[:n_val]
        out["replay"] += group[n_val:n_val + n_replay]
        out["train"] += group[n_val + n_replay:]
    for part in out.values():
        rng.shuffle(part)
    return out


def main():
    # The official test set stays as published; overlaps are removed from training.
    test = read_rows(RAW / "test.csv")
    raw_train = read_rows(RAW / "train.csv")
    train = clean(raw_train, exclude=test)
    parts = {**split(train), "test": test}
    for name, rows in parts.items():
        write_rows(OUT / f"{name}.csv", rows)
        print(f"{name}: {len(rows)} messages, {len({r[1] for r in rows})} intents")
    print(f"removed from training: {len(raw_train) - len(train)}")


if __name__ == "__main__":
    main()
