"""Release a model version step by step, or roll it back.

Exits with 0 if the version was released and 1 if it was rolled back.
"""
import argparse
import csv
import json
import re
import signal
import time
from pathlib import Path

from controller import judge
from controller.clients import Kube, Models, MonitoringError, Prometheus, Router

STABLE, CANARY = "intent-stable", "intent-canary"
POLL = 5
# If the controller dies, the router sends everything back to stable after this long.
SPLIT_TTL = 30
START_TIMEOUT = 120
# Prometheus needs at least two samples, taken 5 seconds apart.
FIRST_LOOK = 15
MONITORING_TRIES = 3


class Stop(Exception):
    """A reason to roll back."""


class Release:
    def __init__(self, version, policy, labelled, kube, router, prometheus, models,
                 clock=time.monotonic, sleep=time.sleep, log=print):
        self.version, self.image = version, f"intent-service:{version}"
        self.policy, self.labelled = policy, labelled
        self.kube, self.router, self.prometheus, self.models = kube, router, prometheus, models
        self.clock, self.sleep = clock, sleep
        self.started, self.print = clock(), log
        self.stable_p95 = None
        self.rolling_back = False

    def log(self, message):
        self.print(f"[{self.clock() - self.started:4.0f}s] {message}", flush=True)

    def run(self):
        old_image, replicas, _ = self.kube.get(STABLE)
        if old_image == self.image:
            raise SystemExit(f"{self.version} is already the stable version")
        self.log(f"releasing {self.image} to replace {old_image}, in stages of "
                 + ", ".join(f"{s['percent']}% for {s['min_seconds']}s" for s in self.policy["stages"]))
        try:
            self.router.set_split(0)
            self.start_canary(replicas)
            self.check_labelled()
            for stage in self.policy["stages"]:
                self.run_stage(stage["percent"], stage["min_seconds"])
            self.promote()
        except Exception as error:
            # Any surprise is treated as a failed release, never as a pass.
            self.roll_back(old_image, str(error) if isinstance(error, Stop) else repr(error))
            return False
        return True

    def wait_for(self, name, is_done, renew=None):
        deadline = self.clock() + START_TIMEOUT
        while not is_done():
            if self.clock() > deadline:
                raise Stop(f"{name} was not ready after {START_TIMEOUT}s")
            self.sleep(POLL)
            if renew:
                self.router.set_split(renew, SPLIT_TTL)

    def start_canary(self, replicas):
        # The same number of copies as stable makes response times comparable.
        self.kube.set(CANARY, self.image, replicas)
        self.wait_for(CANARY, lambda: self.kube.get(CANARY)[2])
        self.wait_for(CANARY, lambda: self.models.version("canary") == self.version)
        self.log(f"{self.version} is running with {replicas} copies and no user traffic")

    def check_labelled(self):
        texts, expected = zip(*self.labelled)
        stable, canary = (self.models.answers(track, texts) for track in ("stable", "canary"))
        for name, answers in (("stable", stable), (self.version, canary)):
            failed = answers.count(None) / len(answers)
            if failed > self.policy["max_failed_labelled"]:
                raise Stop(f"{name} could not answer {failed:.1%} of the labelled messages")
        stable_right, canary_right = judge.accuracy(expected, stable, canary)
        self.log(f"accuracy on {len(texts)} labelled messages: "
                 f"stable {stable_right:.1%}, {self.version} {canary_right:.1%}")
        self.stop_if(judge.check_accuracy(stable_right, canary_right, self.policy))

    def run_stage(self, percent, min_seconds):
        policy, misses, started = self.policy, 0, self.clock()
        self.router.set_split(percent, SPLIT_TTL)
        self.log(f"sending {percent}% of traffic to {self.version}")
        while True:
            self.sleep(POLL)
            self.router.set_split(percent, SPLIT_TTL)
            elapsed = self.clock() - started
            if elapsed < FIRST_LOOK:
                continue
            try:
                stable, canary = self.prometheus.stats(int(elapsed))
                # Judge errors on recent traffic, so a new fault is not hidden by a healthy start.
                recent = self.prometheus.stats(min(int(elapsed), policy["error_window_seconds"]))
                misses = 0
            except MonitoringError as error:
                misses += 1
                if misses >= MONITORING_TRIES:
                    raise Stop(f"cannot judge without monitoring: {error}") from error
                continue
            # At 100%, stable gets no traffic, so keep its last good measurement.
            if stable.requests >= policy["min_requests"] and stable.p95_ms is not None:
                self.stable_p95 = stable.p95_ms
            self.stop_if(judge.check_errors(*recent, policy))
            if elapsed >= min_seconds and canary.requests >= policy["min_requests"]:
                self.stop_if(judge.check_latency(self.stable_p95, canary.p95_ms, policy))
                self.log(f"{percent}% looks good: {canary.requests:.0f} requests, "
                         f"{canary.error_rate:.1%} errors, p95 {canary.p95_ms:.0f} ms "
                         f"(stable {self.stable_p95:.0f} ms)")
                return
            if elapsed >= policy["max_seconds"]:
                raise Stop(f"only {canary.requests:.0f} requests in {elapsed:.0f}s, too few to judge")

    def promote(self):
        self.log(f"making {self.version} the stable version")
        last = self.policy["stages"][-1]["percent"]
        self.kube.set(STABLE, self.image)
        self.wait_for(STABLE, lambda: self.kube.get(STABLE)[2], renew=last)
        self.router.set_split(0)
        self.kube.set(CANARY, replicas=0)
        self.log(f"RELEASED {self.version}")

    def roll_back(self, old_image, reason):
        self.rolling_back = True
        self.log(f"ROLLING BACK {self.version}: {reason}")

        def restore_stable():
            if self.kube.get(STABLE)[0] != old_image:
                self.kube.set(STABLE, old_image)

        # Users first. Each step runs even if the one before it failed.
        for name, step in (("send all traffic to stable", lambda: self.router.set_split(0)),
                           ("restore the stable version", restore_stable),
                           ("stop the new version", lambda: self.kube.set(CANARY, replicas=0))):
            try:
                step()
                self.log(f"done: {name}")
            except Exception as error:
                self.log(f"FAILED: {name}: {error!r}")

    def stop_if(self, problem):
        if problem:
            raise Stop(problem)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("version", help="for example v5")
    version = parser.parse_args().version
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,40}", version):
        raise SystemExit("invalid version")

    with open("replay.csv", encoding="utf-8", newline="") as f:
        labelled = [(row["text"], row["category"]) for row in csv.DictReader(f)]
    policy = json.loads(Path("release_policy.json").read_text(encoding="utf-8"))
    release = Release(version, policy, labelled, Kube(), Router(), Prometheus(), Models())

    def stop(*_):
        # A rollback that has started must finish.
        if not release.rolling_back:
            raise Stop("the controller was told to stop")

    signal.signal(signal.SIGTERM, stop)
    raise SystemExit(0 if release.run() else 1)


if __name__ == "__main__":
    main()
