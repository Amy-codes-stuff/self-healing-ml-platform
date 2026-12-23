"""Shared helpers for scripts that use the local docker-desktop cluster."""
import base64
import functools
import http.client
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.data import OUT, read_rows  # noqa: E402

KUBECTL = ["kubectl", "--context", "docker-desktop", "-n", "ml-platform"]
PORT, CLIENTS = 8020, 4


def kubectl(*args, **kwargs):
    return subprocess.run([*KUBECTL, *args], check=True, capture_output=True, text=True, **kwargs).stdout


def connect():
    return http.client.HTTPConnection("127.0.0.1", PORT, timeout=15)


def call(connection, method, path, body, headers):
    connection.request(method, path, json.dumps(body), {"Content-Type": "application/json", **headers})
    response = connection.getresponse()
    return response.status, dict(response.getheaders()), json.loads(response.read())


@functools.cache
def admin():
    token = kubectl("get", "secret", "router-admin", "-o", "jsonpath={.data.token}")
    return {"X-Admin-Token": base64.b64decode(token).decode()}


def split(method, body=None):
    status, _, answer = call(connect(), method, "/split", body, admin())
    if status != 200:
        raise RuntimeError(f"{method} /split failed: HTTP {status} {answer}")
    return answer["canary_percent"]


def get_split():
    return split("GET")


def set_split(percent):
    split("PUT", {"canary_percent": percent})


class Traffic:
    """Steady messages from a few clients, for as long as the `with` block runs."""

    def __init__(self):
        self.stage, self.records, self.stop = 0, [], threading.Event()
        self.texts = [text for text, _ in read_rows(OUT / "val.csv")]

    def __enter__(self):
        self.forward = subprocess.Popen([*KUBECTL, "port-forward", "service/router", f"{PORT}:80"],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.forward.stdout.readline()
        threading.Thread(target=lambda: [None for _ in self.forward.stdout], daemon=True).start()
        self.threads = [threading.Thread(target=self.client, args=(i,)) for i in range(CLIENTS)]
        for thread in self.threads:
            thread.start()
        return self

    def pause(self):
        self.stop.set()
        for thread in self.threads:
            thread.join()

    def __exit__(self, *_):
        self.pause()
        self.forward.terminate()

    def client(self, offset):
        connection, i = connect(), offset
        while not self.stop.is_set():
            stage, started = self.stage, time.perf_counter()
            row = {"stage": stage, "ok": False, "sent_to": None, "served_by": None}
            try:
                status, headers, body = call(connection, "POST", "/predict",
                                             {"text": self.texts[i % len(self.texts)]}, {})
                headers = {k.lower(): v for k, v in headers.items()}
                row.update(ok=status == 200, sent_to=headers.get("x-first-track"),
                           served_by=headers.get("x-served-by"), version=body.get("model_version"))
            except Exception as error:
                row["version"] = repr(error)
                connection.close()
            self.records.append({**row, "ms": (time.perf_counter() - started) * 1000})
            i += CLIENTS
            time.sleep(0.05)
