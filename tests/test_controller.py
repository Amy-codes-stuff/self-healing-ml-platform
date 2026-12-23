import json
from pathlib import Path

import httpx2
import pytest

from controller import judge
from controller.clients import Kube, MonitoringError, Prometheus, Router
from controller.judge import Stats
from controller.release import CANARY, STABLE, Release

POLICY = json.loads(Path("release_policy.json").read_text(encoding="utf-8"))
LABELLED = [(f"message {i}", "lost_card") for i in range(100)]
GOOD = (Stats(900, 0, 50), Stats(200, 0, 52))


class World:
    """A pretend cluster, router, Prometheus and pair of models."""

    def __init__(self, stats=GOOD, canary_right=100, never_ready=None, router_fails_at=None):
        self.now, self.splits, self.changes, self.lines = 0, [], [], []
        self.images, self.copies = {STABLE: "intent-service:v1", CANARY: "intent-service:v0"}, {STABLE: 2, CANARY: 0}
        self._stats, self.canary_right = stats, canary_right
        self.never_ready, self.router_fails_at = never_ready, router_fails_at

    def sleep(self, seconds):
        self.now += seconds

    # Kubernetes
    def get(self, name):
        ready = (name, self.images[name]) != self.never_ready
        return self.images[name], self.copies[name], ready

    def set(self, name, image=None, replicas=None):
        self.changes.append((name, image, replicas))
        if image:
            self.images[name] = image
        if replicas is not None:
            self.copies[name] = replicas

    # Router
    def set_split(self, percent, ttl=None):
        assert percent == 0 or ttl, "a canary split must always expire"
        if self.router_fails_at is not None and self.now >= self.router_fails_at:
            raise httpx2.ConnectError("router is down")
        self.splits.append(percent)

    # Prometheus
    def stats(self, seconds):
        self.window = seconds
        found = self._stats(self) if callable(self._stats) else self._stats
        if isinstance(found, Exception):
            raise found
        return found

    # Models
    def version(self, track):
        return self.images[f"intent-{track}"].split(":")[1]

    def answers(self, track, texts):
        right = self.canary_right if track == "canary" else len(texts)
        return ["lost_card"] * right + ["wrong"] * (len(texts) - right)

    def release(self):
        return Release("v2", POLICY, LABELLED, self, self, self, self, lambda: self.now, self.sleep,
                       lambda line, flush: self.lines.append(line)).run()

    def assert_rolled_back(self, reason):
        assert self.images[STABLE] == "intent-service:v1"
        assert self.copies == {STABLE: 2, CANARY: 0}
        assert self.splits[-1] == 0
        assert any("ROLLING BACK" in line and reason in line for line in self.lines), self.lines


def test_good_version_moves_through_every_stage():
    world = World()
    assert world.release() is True
    assert list(dict.fromkeys(world.splits)) == [0, 10, 50, 100]
    assert world.splits[-1] == 0
    assert world.images[STABLE] == "intent-service:v2"
    assert world.copies == {STABLE: 2, CANARY: 0}


def test_wrong_answers_are_blocked_before_users_see_them():
    world = World(canary_right=93)
    assert world.release() is False
    assert set(world.splits) == {0}
    world.assert_rolled_back("accuracy fell")


@pytest.mark.parametrize("canary, reason", [
    (Stats(200, 20, 50), "error rate"),
    (Stats(200, 0, 140), "p95 is 140 ms"),
    (Stats(200, 0, None), "no response time"),
    (Stats(5, 0, 50), "too few to judge"),
])
def test_bad_live_numbers_roll_back(canary, reason):
    world = World((GOOD[0], canary))
    assert world.release() is False
    assert max(world.splits) == 10
    world.assert_rolled_back(reason)


def test_fault_that_appears_later_is_still_caught():
    world = World(lambda w: (GOOD[0], Stats(200, 40, 50)) if w.splits[-1] == 50 else GOOD)
    assert world.release() is False
    assert max(world.splits) == 50
    world.assert_rolled_back("error rate")


def test_new_fault_is_not_hidden_by_a_healthy_start():
    def stats(w):
        # The whole stage averages 0.8% errors, but the last 30 seconds are far worse.
        late = w.splits[-1] == 100 and w.now >= stage_100.setdefault("start", w.now) + 45
        return (Stats(0, 0, None), Stats(900, 60 if w.window <= 30 else 7, 50)) if late else GOOD

    stage_100 = {}
    world = World(stats)
    assert world.release() is False
    world.assert_rolled_back("error rate is 6.7%")


def test_full_traffic_is_compared_with_the_last_stable_numbers():
    slow = lambda w: (Stats(0, 0, None), Stats(900, 0, 200)) if w.splits[-1] == 100 else GOOD  # noqa: E731
    world = World(slow)
    assert world.release() is False
    world.assert_rolled_back("p95 is 200 ms, against 50 ms")


def test_lost_monitoring_rolls_back_but_one_missed_reading_does_not():
    world = World(MonitoringError("no answer"))
    assert world.release() is False
    world.assert_rolled_back("cannot judge without monitoring")
    world = World(lambda w: MonitoringError("blip") if w.now % 15 == 0 else GOOD)
    assert world.release() is True


def test_new_version_that_never_starts_gets_no_traffic():
    world = World(never_ready=(CANARY, "intent-service:v2"))
    assert world.release() is False
    assert set(world.splits) == {0}
    world.assert_rolled_back("was not ready")


def test_failed_promotion_restores_the_old_version():
    world = World(never_ready=(STABLE, "intent-service:v2"))
    assert world.release() is False
    assert (STABLE, "intent-service:v2", None) in world.changes
    world.assert_rolled_back("was not ready")


def test_rollback_continues_when_the_router_is_down():
    world = World(router_fails_at=30)
    assert world.release() is False
    assert world.images[STABLE] == "intent-service:v1"
    assert world.copies[CANARY] == 0
    assert any("FAILED: send all traffic to stable" in line for line in world.lines)


def test_unexpected_error_is_a_failed_release():
    world = World(ValueError("surprise"))
    assert world.release() is False
    world.assert_rolled_back("surprise")


def test_releasing_the_current_version_changes_nothing():
    world = World()
    world.images[STABLE] = "intent-service:v2"
    with pytest.raises(SystemExit):
        world.release()
    assert not world.changes and not world.splits


def test_rules_allow_small_differences():
    stable = Stats(1000, 0, 50)
    assert judge.accuracy(["a", "b"], ["a", "b"], ["a", None]) == (1.0, 0.5)
    assert judge.check_accuracy(0.92, 0.90, POLICY) is None
    assert judge.check_accuracy(0.92, 0.89, POLICY)
    assert judge.check_accuracy(0.92, float("nan"), POLICY)
    assert judge.check_errors(stable, Stats(100, 2, 50), POLICY) is None
    assert judge.check_errors(stable, Stats(100, 3, 50), POLICY)
    assert judge.check_errors(Stats(1000, 50, 50), Stats(100, 5, 50), POLICY) is None
    assert judge.check_latency(1, 3, POLICY) is None
    assert judge.check_latency(200, 240, POLICY) is None
    assert judge.check_latency(50, 80, POLICY)


def prometheus(up="1", p95="0.05"):
    def answer(request):
        query = request.url.params["query"]
        rows = [({}, up)]
        if "attempts_total" in query:
            rows = [({"track": t, "outcome": o}, "4") for t in ("stable", "canary") for o in ("ok", "rejected", "error")]
        elif "bucket" in query:
            rows = [({"track": t}, p95) for t in ("stable", "canary")]
        return httpx2.Response(200, json={"data": {"result": [{"metric": m, "value": [0, v]} for m, v in rows]}})

    client = Prometheus()
    client.http = httpx2.Client(base_url="http://prometheus", transport=httpx2.MockTransport(answer))
    return client


def test_prometheus_numbers_are_read_correctly():
    assert prometheus().stats(20) == (Stats(12, 4, 50), Stats(12, 4, 50))
    assert prometheus(p95="NaN").stats(20)[1].p95_ms is None
    with pytest.raises(MonitoringError):
        prometheus(up="0").stats(20)


@pytest.mark.parametrize("changes, ready", [
    ({}, True), ({"observedGeneration": 2}, False), ({"updatedReplicas": 1}, False),
    ({"availableReplicas": 1}, False), ({"replicas": 3}, False),
])
def test_deployment_is_ready_only_when_fully_updated(changes, ready):
    status = {"observedGeneration": 3, "replicas": 2, "updatedReplicas": 2, "availableReplicas": 2, **changes}
    body = {"metadata": {"generation": 3}, "status": status,
            "spec": {"replicas": 2, "template": {"spec": {"containers": [{"image": "intent-service:v1"}]}}}}
    kube = Kube.__new__(Kube)
    kube.http = httpx2.Client(base_url="http://k8s", transport=httpx2.MockTransport(
        lambda request: httpx2.Response(200, json=body)))
    assert kube.get(STABLE) == ("intent-service:v1", 2, ready)


def routers(monkeypatch, alive, listed=("10.0.0.1", "10.0.0.2")):
    """A Router client, and the splits that each pretend router received."""
    received = {}

    def answer(request):
        if request.url.host not in alive:
            raise httpx2.ConnectError("refused")
        received[request.url.host] = json.loads(request.content)
        return httpx2.Response(200)

    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    client = Router()
    client.addresses = lambda: set(listed)
    client.http = httpx2.Client(transport=httpx2.MockTransport(answer))
    return client, received


def test_split_is_set_on_every_router(monkeypatch):
    client, received = routers(monkeypatch, {"10.0.0.1", "10.0.0.2"})
    client.set_split(50, 30)
    assert received == dict.fromkeys(("10.0.0.1", "10.0.0.2"), {"canary_percent": 50, "ttl_seconds": 30})


def test_one_crashed_router_does_not_stop_a_release(monkeypatch):
    client, received = routers(monkeypatch, {"10.0.0.2"})
    client.set_split(50, 30, wait=0)
    assert list(received) == ["10.0.0.2"]


@pytest.mark.parametrize("listed", [("10.0.0.1",), ()])
def test_no_working_router_is_an_error(monkeypatch, listed):
    client, _ = routers(monkeypatch, set(), listed)
    with pytest.raises(RuntimeError, match="no router accepted"):
        client.set_split(0, wait=0)
