"""The outside systems the controller talks to."""
import math
import os
import socket
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2

from controller.judge import Stats

ACCOUNT = Path("/var/run/secrets/kubernetes.io/serviceaccount")


class MonitoringError(Exception):
    pass


def retry(call, tries=3, wait=1):
    for attempt in range(tries):
        try:
            return call()
        except httpx2.HTTPError:
            if attempt == tries - 1:
                raise
            time.sleep(wait)


class Kube:
    """Changes only the two model Deployments, which is all its permissions allow."""

    def __init__(self):
        host, port = os.environ["KUBERNETES_SERVICE_HOST"], os.environ["KUBERNETES_SERVICE_PORT"]
        namespace = (ACCOUNT / "namespace").read_text()
        self.http = httpx2.Client(
            base_url=f"https://{host}:{port}/apis/apps/v1/namespaces/{namespace}/deployments",
            verify=ssl.create_default_context(cafile=str(ACCOUNT / "ca.crt")),
            headers={"Authorization": "Bearer " + (ACCOUNT / "token").read_text()}, timeout=10)

    def _send(self, method, name, **kwargs):
        def call():
            response = self.http.request(method, f"/{name}", **kwargs)
            response.raise_for_status()
            return response.json()
        return retry(call)

    def get(self, name):
        """Return the image, the number of copies, and whether the latest change is fully running."""
        d = self._send("GET", name)
        replicas, status = d["spec"]["replicas"], d.get("status", {})
        ready = (status.get("observedGeneration", 0) >= d["metadata"]["generation"]
                 and all(status.get(k, 0) == replicas
                         for k in ("replicas", "updatedReplicas", "availableReplicas")))
        return d["spec"]["template"]["spec"]["containers"][0]["image"], replicas, ready

    def set(self, name, image=None, replicas=None):
        spec = {}
        if replicas is not None:
            spec["replicas"] = replicas
        if image:
            spec["template"] = {"spec": {"containers": [{"name": "model", "image": image}]}}
        self._send("PATCH", name, json={"spec": spec},
                   headers={"Content-Type": "application/strategic-merge-patch+json"})


class Router:
    """Sets the split on every router, because each keeps its own copy."""

    def __init__(self):
        self.host = os.getenv("ROUTERS_HOST", "routers")
        self.http = httpx2.Client(timeout=2, headers={"X-Admin-Token": os.environ["ADMIN_TOKEN"]})

    def addresses(self):
        """Look the routers up each time, because pods come and go."""
        return {info[4][0] for info in socket.getaddrinfo(self.host, 8000, socket.AF_INET)}

    def set_split(self, percent, ttl=None, tries=3, wait=1):
        body = {"canary_percent": percent, **({"ttl_seconds": ttl} if ttl else {})}
        accepted, problem = set(), None
        for attempt in range(tries):
            if attempt:
                time.sleep(wait)
            try:
                missing = self.addresses() - accepted
            except OSError as error:
                problem = error
                continue
            for address in missing:
                try:
                    self.http.put(f"http://{address}:8000/split", json=body).raise_for_status()
                    accepted.add(address)
                except httpx2.HTTPError as error:
                    problem = error
            if accepted and missing <= accepted:
                return
        # Missing one router is safe: it restarts at 0%, or its old split expires.
        if not accepted:
            raise RuntimeError(f"no router accepted the split: {problem!r}")


class Prometheus:
    def __init__(self):
        self.http = httpx2.Client(base_url=os.getenv("PROMETHEUS_URL", "http://prometheus:9090"), timeout=5)

    def _query(self, query):
        try:
            response = self.http.get("/api/v1/query", params={"query": query})
            response.raise_for_status()
            return response.json()["data"]["result"]
        except (httpx2.HTTPError, ValueError, KeyError) as error:
            raise MonitoringError(f"Prometheus did not answer: {error!r}") from error

    def stats(self, seconds):
        """Return stable's and the canary's numbers for the last few seconds."""
        # Old samples stay readable for a while, so check the router is being read right now.
        up = self._query('sum(up{app="router"})')
        if not up or float(up[0]["value"][1]) < 1:
            raise MonitoringError("Prometheus cannot read the router")
        counts, p95 = {}, {}
        for row in self._query(f"sum by (track, outcome) (increase(router_attempts_total[{seconds}s]))"):
            counts[row["metric"]["track"], row["metric"]["outcome"]] = float(row["value"][1])
        for row in self._query("histogram_quantile(0.95, sum by (track, le) "
                               f"(increase(router_attempt_seconds_bucket[{seconds}s])))"):
            value = float(row["value"][1])
            p95[row["metric"]["track"]] = None if math.isnan(value) else value * 1000
        try:
            return tuple(Stats(sum(counts[track, o] for o in ("ok", "rejected", "error")),
                               counts[track, "error"], p95.get(track)) for track in ("stable", "canary"))
        except KeyError as error:
            raise MonitoringError(f"no data for {error}") from error


class Models:
    """Calls each version directly, so these checks never mix with users' traffic."""

    def __init__(self):
        self.http = httpx2.Client(timeout=5)

    def version(self, track):
        try:
            return self.http.get(f"http://intent-{track}/health").raise_for_status().json()["model_version"]
        except httpx2.HTTPError:
            return None

    def answers(self, track, texts):
        def ask(text):
            try:
                response = self.http.post(f"http://intent-{track}/predict", json={"text": text})
                return response.raise_for_status().json()["intent"]
            except httpx2.HTTPError:
                return None
        with ThreadPoolExecutor(4) as pool:
            return list(pool.map(ask, texts))
