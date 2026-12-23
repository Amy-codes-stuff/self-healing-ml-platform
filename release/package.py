"""Zip a model for a GitHub Release and record it in model.json."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from release.fetch import FILES

SOURCE = Path("models/distilbert-onnx")
REPO = "https://github.com/Amy-codes-stuff/self-healing-ml-platform"


def break_labels(config, count=5):
    """Mix up a few intents: a realistic mistake that still loads and answers normally."""
    labels = config["id2label"]
    names = [labels[str(i)] for i in range(count)]
    for i in range(count):
        labels[str(i)] = names[(i + 1) % count]
    config["label2id"] = {name: int(i) for i, name in labels.items()}
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, help="for example v1")
    parser.add_argument("--broken", action="store_true",
                        help="mix up 5 intents, to test that the quality gate blocks the model")
    parser.add_argument("--tag", help="release tag; defaults to model-<version>")
    args = parser.parse_args()
    contents = {name: (SOURCE / name).read_bytes() for name in FILES}
    if args.broken:
        contents["config.json"] = json.dumps(break_labels(json.loads(contents["config.json"])), indent=2).encode()
    path = Path("dist") / f"intent-model-{args.version}.zip"
    path.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, data in contents.items():
            # A fixed date keeps the checksum the same for the same model.
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            z.writestr(info, data, zipfile.ZIP_DEFLATED)
    model = {"version": args.version,
             "url": f"{REPO}/releases/download/{args.tag or 'model-' + args.version}/{path.name}",
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    Path("model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(f"{path} ({path.stat().st_size / 1e6:.1f} MB)\n{json.dumps(model, indent=2)}")


if __name__ == "__main__":
    main()
