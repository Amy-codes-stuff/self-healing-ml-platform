"""Break parts of the platform during real releases, and count what users notice.

Start with v3 as stable. Ends with v5 released.
"""
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import start_release
from cluster import KUBECTL, kubectl

NODE = ["docker", "exec", "desktop-control-plane"]
STABLE, CANARY, ROUTER = "app=intent,track=stable", "app=intent,track=canary", "app=router"
LOAD_POD = {
    "apiVersion": "v1", "kind": "Pod", "metadata": {"name": "load"},
    "spec": {
        "restartPolicy": "Never", "automountServiceAccountToken": False, "terminationGracePeriodSeconds": 1,
        "securityContext": {"runAsNonRoot": True, "runAsUser": 10001, "seccompProfile": {"type": "RuntimeDefault"}},
        "containers": [{"name": "load", "image": "release-controller:v3", "command": ["sleep", "3600"],
                        "securityContext": {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}}]}}


def on_node(*args):
    return subprocess.run([*NODE, *args], check=True, capture_output=True, text=True).stdout


def crash(label, everything=False):
    """Kill the program inside a random pod, or all of them, with no chance to finish its work."""
    pods = kubectl("get", "pods", "-l", label, "--field-selector=status.phase=Running",
                   "-o", "jsonpath={.items[*].metadata.name}").split()
    for pod in pods if everything else [random.choice(pods)]:
        container = on_node("crictl", "ps", "-q", "--label", f"io.kubernetes.pod.name={pod}").split()[0]
        on_node("kill", "-9", str(json.loads(on_node("crictl", "inspect", container))["info"]["pid"]))


def scale(name, replicas):
    kubectl("scale", f"deploy/{name}", f"--replicas={replicas}")


class Load:
    """Messages sent from inside the cluster, so crashing a router does not cut the test's own connection."""

    def __enter__(self):
        kubectl("delete", "pod", "load", "--ignore-not-found")
        kubectl("create", "-f", "-", input=json.dumps(LOAD_POD))
        kubectl("wait", "--for=condition=ready", "pod/load", "--timeout=60s")
        code = Path(__file__).with_name("inside_load.py").read_text(encoding="utf-8")
        self.process = subprocess.Popen([*KUBECTL, "exec", "-i", "load", "--", "python", "-u", "-c", code],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.process.stdout.readline()
        self.records = []
        return self

    def __exit__(self, *_):
        self.records = json.loads(self.process.communicate("\n", timeout=60)[0])
        kubectl("delete", "pod", "load", "--wait=false")


def wait_for_log(text, timeout=150):
    deadline = time.time() + timeout
    while time.time() < deadline:
        log = subprocess.run([*KUBECTL, "logs", "job/release"], capture_output=True, text=True).stdout
        if text in log:
            return
        time.sleep(0.5)
    raise SystemExit(f"the release never logged: {text}")


# Name, version, expected to be released, text expected in the log, and what to break at which stage.
SCENARIOS = [
    ("new version crashes", "v5", False, "error rate is",
     [("sending 50%", lambda: crash(CANARY, everything=True))]),
    ("Prometheus stops", "v5", False, "cannot judge without monitoring",
     [("sending 10%", lambda: scale("prometheus", 0))]),
    ("version cannot start", "v99-missing", False, "was not ready", []),
    ("a router, then a stable pod crash", "v5", True, "RELEASED",
     [("sending 10%", lambda: crash(ROUTER)), ("sending 50%", lambda: crash(STABLE))]),
]


def main():
    only = sys.argv[1:]
    rows, all_right = [], True
    for name, version, should_release, reason, breaks in SCENARIOS:
        if only and not any(word in name for word in only):
            continue
        print(f"\n=== {name}", flush=True)
        for deployment in ("router", "intent-stable", "prometheus"):
            kubectl("rollout", "status", f"deploy/{deployment}", "--timeout=180s")
        # Two readings are needed before the controller can use Prometheus.
        time.sleep(12)
        with Load() as load:
            start_release.start(version)
            for text, action in breaks:
                wait_for_log(text)
                time.sleep(4)
                action()
                print(f"broken after '{text}'", flush=True)
            released = start_release.follow()
            log = kubectl("logs", "job/release")
            time.sleep(3)
        scale("prometheus", 1)
        failed = sum(not r["ok"] for r in load.records)
        first = Counter(r["first_error"] for r in load.records if r["first_error"])
        right = released == should_release and reason in log and "FAILED:" not in log
        all_right &= right and not failed
        rows.append((name, "released" if released else "rolled back", len(load.records), first.total(), failed,
                     max(r["ms"] for r in load.records), dict(first), right))
    print(f"\n{'failure':36}{'result':>12}{'requests':>10}{'failed first try':>18}"
          f"{'failed after retries':>22}{'max ms':>8}")
    for name, result, requests, first, failed, slowest, errors, right in rows:
        print(f"{name:36}{result:>12}{requests:>10}{first:>18}{failed:>22}{slowest:>8.0f}  {errors or ''}"
              f"{'' if right else '  UNEXPECTED'}")
    raise SystemExit(0 if all_right else 1)


if __name__ == "__main__":
    main()
