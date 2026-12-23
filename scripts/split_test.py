"""Change the traffic split under steady load, stop the canary, restart stable, and count failures.

Uses the local docker-desktop cluster. Ends with all traffic on stable.
"""
import base64
import http.client
import json
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.data import OUT, read_rows  # noqa: E402

KUBECTL = ["kubectl", "--context", "docker-desktop", "-n", "ml-platform"]
PORT, CLIENTS = 8020, 4
# Name, canary percent, seconds, and an optional kubectl command to run mid-traffic.
STAGES = [
    ("0%", 0, 8, None),
    ("10%", 10, 8, None),
    ("50%", 50, 8, None),
    ("100%", 100, 8, None),
    ("50%, canary stopped", 50, 12, ("scale", "deploy/intent-canary", "--replicas=0")),
    ("0%, stable restarted", 0, 25, ("rollout", "restart", "deploy/intent-stable")),
]


def kubectl(*args):
    return subprocess.run([*KUBECTL, *args], check=True, capture_output=True, text=True).stdout


def call(connection, method, path, body, headers):
    connection.request(method, path, json.dumps(body), {"Content-Type": "application/json", **headers})
    response = connection.getresponse()
    return response.status, dict(response.getheaders()), json.loads(response.read())


def connect():
    return http.client.HTTPConnection("127.0.0.1", PORT, timeout=15)


def set_split(token, percent):
    status, _, body = call(connect(), "PUT", "/split", {"canary_percent": percent}, {"X-Admin-Token": token})
    if status != 200:
        raise RuntimeError(f"could not change the split: HTTP {status} {body}")


def main():
    token = base64.b64decode(kubectl("get", "secret", "router-admin", "-o", "jsonpath={.data.token}")).decode()
    texts = [text for text, _ in read_rows(OUT / "val.csv")]
    stage, stop, records = [0], threading.Event(), []

    def client(offset):
        connection, i = connect(), offset
        while not stop.is_set():
            current, started = stage[0], time.perf_counter()
            try:
                status, headers, body = call(connection, "POST", "/predict", {"text": texts[i % len(texts)]}, {})
                headers = {k.lower(): v for k, v in headers.items()}
                result = (status == 200, headers.get("x-first-track"), headers.get("x-served-by"),
                          body.get("model_version"))
            except Exception as error:
                result = (False, None, None, repr(error))
                connection.close()
            records.append((current, *result, (time.perf_counter() - started) * 1000))
            i += CLIENTS
            time.sleep(0.05)

    forward = subprocess.Popen([*KUBECTL, "port-forward", "service/router", f"{PORT}:80"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        forward.stdout.readline()
        threading.Thread(target=lambda: [None for _ in forward.stdout], daemon=True).start()
        set_split(token, 0)
        threads = [threading.Thread(target=client, args=(i,)) for i in range(CLIENTS)]
        for thread in threads:
            thread.start()
        try:
            for i, (_, percent, seconds, command) in enumerate(STAGES):
                set_split(token, percent)
                stage[0] = i
                if command:
                    kubectl(*command)
                time.sleep(seconds)
        finally:
            stop.set()
            for thread in threads:
                thread.join()
            set_split(token, 0)
            kubectl("scale", "deploy/intent-canary", "--replicas=1")
    finally:
        forward.terminate()

    print(f"{'split':22}{'requests':>9}{'failed':>8}{'sent to canary':>16}{'fell back':>11}{'p95 ms':>8}{'max ms':>8}  versions")
    for i, (name, *_) in enumerate(STAGES):
        rows = [r for r in records if r[0] == i]
        times = sorted(r[5] for r in rows)
        sent = sum(r[2] == "canary" for r in rows)
        fell_back = sum(r[2] == "canary" and r[3] == "stable" for r in rows)
        failed = sum(not r[1] for r in rows)
        print(f"{name:22}{len(rows):>9}{failed:>8}{sent / len(rows):>15.1%} {fell_back:>11}"
              f"{times[int(len(times) * .95)]:>8.0f}{times[-1]:>8.0f}  {dict(Counter(r[4] for r in rows))}")
    failures = [r for r in records if not r[1]]
    print(f"total: {len(records)} requests, {len(failures)} failed")
    if failures:
        print("first failure:", failures[0])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
