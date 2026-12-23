"""Release a model version on the local cluster: python scripts/start_release.py v5

Exits with 0 if it was released and 1 if it was rolled back. It needs live traffic to judge.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

from cluster import KUBECTL, kubectl

JOB = Path(__file__).resolve().parents[1] / "k8s/release/job.yaml"


def outcome():
    """Return Complete or Failed, or None if there is no finished release."""
    text = kubectl("get", "job", "release", "--ignore-not-found", "-o", "json")
    if not text:
        return None
    conditions = json.loads(text).get("status", {}).get("conditions", [])
    return next((c["type"] for c in conditions
                 if c["type"] in ("Complete", "Failed") and c["status"] == "True"), "Running")


def start(version):
    if outcome() == "Running":
        raise SystemExit("a release is already running")
    kubectl("delete", "job", "release", "--ignore-not-found")
    kubectl("create", "-f", "-", input=JOB.read_text(encoding="utf-8").replace("[VERSION]", json.dumps([version])))


def follow():
    """Print the controller's log until it finishes, then return True if the version was released."""
    while subprocess.run([*KUBECTL, "logs", "-f", "job/release"], stderr=subprocess.DEVNULL).returncode:
        if outcome() != "Running":
            break
        time.sleep(1)
    while (result := outcome()) == "Running":
        time.sleep(1)
    return result == "Complete"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    start(sys.argv[1])
    released = follow()
    if released:
        print(f"Now set the image in k8s/stable.yaml to intent-service:{sys.argv[1]}, "
              "or the next kubectl apply will undo this release.")
    raise SystemExit(0 if released else 1)
