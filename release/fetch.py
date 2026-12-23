"""Download the model named in model.json and check that it is the exact file we released."""
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

FILES = ("int8.onnx", "config.json", "tokenizer.json")


def unpack(data, sha256, out):
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha256:
        raise ValueError(f"checksum mismatch: expected {sha256}, got {actual}")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in FILES:
            (out / name).write_bytes(z.read(name))


def main():
    model = json.loads(Path("model.json").read_text(encoding="utf-8"))
    with urllib.request.urlopen(model["url"], timeout=60) as response:
        unpack(response.read(), model["sha256"], Path("models/release"))
    print(f"fetched model {model['version']}")


if __name__ == "__main__":
    main()
