import httpx2
import pytest
from fastapi.testclient import TestClient

from router.app import create_app

URLS = {"stable": "http://stable", "canary": "http://canary"}
ADMIN = {"X-Admin-Token": "secret"}


def client(broken=(), pick=lambda: 0, status=200, token="secret", clock=lambda: 0):
    calls = []

    def models(request):
        track = request.url.host
        calls.append(track)
        if (track, "down") in broken:
            raise httpx2.ConnectError("down")
        code = 500 if (track, "error") in broken else status
        return httpx2.Response(code, json={"model_version": track})

    test_client = TestClient(create_app(URLS, token, httpx2.MockTransport(models), pick, clock))
    test_client.calls = calls
    return test_client


def set_split(c, percent, headers=ADMIN):
    return c.put("/split", json={"canary_percent": percent}, headers=headers)


def test_everything_goes_to_stable_until_told_otherwise():
    with client() as c:
        assert c.post("/predict", json={}).json() == {"model_version": "stable"}


def test_split_sends_the_chosen_share_to_the_canary():
    picks = iter(range(100))
    with client(pick=lambda: next(picks)) as c:
        assert set_split(c, 10).status_code == 200
        served = [c.post("/predict", json={}).headers["X-Served-By"] for _ in range(100)]
    assert served.count("canary") == 10


@pytest.mark.parametrize("problem", ["down", "error"])
def test_failed_canary_falls_back_to_stable(problem):
    with client(broken={("canary", problem)}) as c:
        set_split(c, 100)
        response = c.post("/predict", json={})
        assert response.status_code == 200
        assert response.headers["X-First-Track"] == "canary"
        assert response.headers["X-Served-By"] == "stable"
        assert c.calls == ["canary", "stable"]


def test_stable_failure_never_reaches_the_canary():
    with client(broken={("stable", "down")}) as c:
        assert c.post("/predict", json={}).status_code == 502
        assert set(c.calls) == {"stable"}


def test_bad_input_is_returned_without_a_retry():
    with client(status=422) as c:
        assert c.post("/predict", json={}).status_code == 422
        assert c.calls == ["stable"]


def test_large_messages_are_rejected():
    with client() as c:
        assert c.post("/predict", content=b"x" * 10_001).status_code == 413
        assert c.calls == []


def test_split_needs_the_token():
    with client() as c:
        assert set_split(c, 50, headers={}).status_code == 401
        assert set_split(c, 50, headers={"X-Admin-Token": "wrong"}).status_code == 401
        assert c.get("/split", headers=ADMIN).json() == {"canary_percent": 0}
    with client(token="") as c:
        assert set_split(c, 50, headers={"X-Admin-Token": ""}).status_code == 503


@pytest.mark.parametrize("percent", [-1, 101, 5.5, "10", None])
def test_invalid_split_is_rejected(percent):
    with client() as c:
        assert set_split(c, percent).status_code == 422


def metric(c, line):
    """Read one value from /metrics."""
    return next(float(row.split()[-1]) for row in c.get("/metrics").text.splitlines()
                if row.startswith(line + " "))


def test_metrics_blame_the_canary_but_not_the_users_request():
    with client(broken={("canary", "down")}) as c:
        assert metric(c, 'router_attempts_total{outcome="error",track="canary"}') == 0
        set_split(c, 100)
        c.post("/predict", json={})
        assert metric(c, "router_canary_percent") == 100
        assert metric(c, 'router_attempts_total{outcome="error",track="canary"}') == 1
        assert metric(c, 'router_attempts_total{outcome="ok",track="stable"}') == 1
        assert metric(c, 'router_requests_total{code="200"}') == 1
        assert metric(c, 'router_requests_total{code="502"}') == 0
        assert metric(c, 'router_attempt_seconds_count{track="canary"}') == 1


def test_metrics_count_failed_and_rejected_requests():
    with client(broken={("stable", "error")}) as c:
        c.post("/predict", json={})
        assert metric(c, 'router_requests_total{code="502"}') == 1
        assert metric(c, 'router_attempts_total{outcome="error",track="stable"}') == 2
    with client(status=422) as c:
        c.post("/predict", json={})
        assert metric(c, 'router_attempts_total{outcome="rejected",track="stable"}') == 1
        assert metric(c, 'router_attempts_total{outcome="error",track="stable"}') == 0


def test_split_expires_unless_renewed():
    now = [0]
    with client(clock=lambda: now[0]) as c:
        def track():
            return c.post("/predict", json={}).headers["X-Served-By"]

        renew = {"json": {"canary_percent": 100, "ttl_seconds": 30}, "headers": ADMIN}
        c.put("/split", **renew)
        now[0] = 29
        assert track() == "canary"
        c.put("/split", **renew)
        now[0] = 58
        assert track() == "canary"
        now[0] = 59
        assert track() == "stable"
        assert metric(c, "router_canary_percent") == 0
        set_split(c, 100)
        now[0] = 10_000
        assert track() == "canary"


def flaky_stable(failures, error):
    """A router whose stable model fails a few times and then answers."""
    calls = []

    def model(request):
        calls.append(request.url.host)
        if len(calls) <= failures:
            raise error("problem")
        return httpx2.Response(200, json={})

    return TestClient(create_app(URLS, "secret", httpx2.MockTransport(model), clock=lambda: 0)), calls


def test_keeps_trying_while_a_crashed_pod_refuses_connections():
    c, calls = flaky_stable(4, httpx2.ConnectError)
    with c:
        assert c.post("/predict", json={}).status_code == 200
    assert len(calls) == 5
    c, calls = flaky_stable(99, httpx2.ConnectError)
    with c:
        assert c.post("/predict", json={}).status_code == 502
    assert len(calls) == 6


def test_slow_model_is_tried_only_twice():
    c, calls = flaky_stable(99, httpx2.ReadTimeout)
    with c:
        assert c.post("/predict", json={}).status_code == 502
    assert len(calls) == 2
