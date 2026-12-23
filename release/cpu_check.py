"""Check that the model gives the same answers on an older CPU, emulated with QEMU.

INT8 maths can overflow on CPUs without VNNI instructions, so a model can score well
on one machine and fail on another. Needs the qemu-user package.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from serving.model import IntentModel
from training.data import OUT, read_rows

MESSAGES, WORKERS, MIN_SAME = 40, 2, 38


def answers(path, worker=0, workers=1):
    model = IntentModel(path, threads=1)
    return [model.predict(text)[0] for text, _ in read_rows(OUT / "val.csv")[:MESSAGES][worker::workers]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/release/int8.onnx"))
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        args.out.write_text(json.dumps(answers(args.model, args.worker, WORKERS)), encoding="utf-8")
        return

    here, older = answers(args.model), [None] * MESSAGES
    with tempfile.TemporaryDirectory() as folder:
        outs = [Path(folder) / f"{i}.json" for i in range(WORKERS)]
        python = str(Path(sys.executable).resolve())
        jobs = [subprocess.Popen(["qemu-x86_64", "-cpu", "Haswell", python, "-m", "release.cpu_check",
                                  "--model", str(args.model), "--worker", str(i), "--out", str(out)],
                                 stderr=subprocess.PIPE, text=True) for i, out in enumerate(outs)]
        for job in jobs:
            _, errors = job.communicate(timeout=600)
            if job.returncode:
                raise SystemExit(f"emulated run failed:\n{errors[-2000:]}")
        for i, out in enumerate(outs):
            older[i::WORKERS] = json.loads(out.read_text(encoding="utf-8"))
    same = sum(a == b for a, b in zip(here, older))
    print(f"older CPU gives the same answer for {same} of {MESSAGES} messages (need {MIN_SAME})")
    raise SystemExit(0 if same >= MIN_SAME else 1)


if __name__ == "__main__":
    main()
