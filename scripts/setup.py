"""Build everything and start it on Docker Desktop's Kubernetes: python scripts/setup.py

Needs Docker Desktop with Kubernetes turned on. Safe to run again.
"""
import json
import re
import secrets
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = "docker-desktop"
FAULTS = ("wrong", "slow", "late")


def run(*args, **kwargs):
    return subprocess.run(args, check=True, cwd=ROOT, text=True, **kwargs)


def kubectl(*args, **kwargs):
    return run("kubectl", "--context", CONTEXT, *args, **kwargs)


def image(path):
    """The image named in a Kubernetes file, so tags are written in one place only."""
    return re.search(r"image: (\S+)", (ROOT / path).read_text(encoding="utf-8")).group(1)


def build(tag, dockerfile, **args):
    print(f"building {tag}", flush=True)
    options = [f"--build-arg={name}={value}" for name, value in args.items()]
    run("docker", "build", "-q", "-f", dockerfile, *options, "-t", tag, ".", stdout=subprocess.DEVNULL)


def main():
    try:
        run("docker", "info", capture_output=True)
        kubectl("get", "nodes", capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("Start Docker Desktop and turn on Kubernetes in its settings, then try again.") from None

    run(sys.executable, "-m", "training.data")
    run(sys.executable, "-m", "release.fetch")
    build(image("k8s/router.yaml"), "Dockerfile.router")
    build(image("k8s/release/job.yaml"), "Dockerfile.controller")
    # The same model under three labels, so releases can be practised without training new ones.
    for version in ("v3", "v4", "v5"):
        build(f"intent-service:{version}", "Dockerfile.serve", MODEL_DIR="models/release", MODEL_VERSION=version)
    for fault in FAULTS:
        build(f"intent-service:v6-{fault}", "Dockerfile.faulty", FAULT=fault)

    kubectl("apply", "-f", "k8s/namespace.yaml")
    found = kubectl("-n", "ml-platform", "get", "secret", "router-admin", "--ignore-not-found", "-o", "name",
                    capture_output=True).stdout
    if not found:
        secret = {"apiVersion": "v1", "kind": "Secret", "metadata": {"name": "router-admin", "namespace": "ml-platform"},
                  "stringData": {"token": secrets.token_hex(32)}}
        kubectl("create", "-f", "-", input=json.dumps(secret))
    kubectl("apply", "-k", "k8s")
    kubectl("apply", "-k", "k8s/monitoring")
    for name in ("router", "intent-stable", "intent-canary", "prometheus", "grafana"):
        kubectl("-n", "ml-platform", "rollout", "status", f"deploy/{name}", "--timeout=300s")
    print("""
Ready. To watch a bad version being rolled back, run these in two terminals:

  kubectl -n ml-platform port-forward service/grafana 3030:3000    then open http://127.0.0.1:3030
  python scripts/release_test.py v6-late=back

To pause everything and free the memory:

  kubectl -n ml-platform scale deploy --all --replicas=0""")


if __name__ == "__main__":
    main()
