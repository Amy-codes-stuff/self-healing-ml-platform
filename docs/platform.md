# The platform: traffic splitting and monitoring

[Back to the README](../README.md)

## Splitting traffic

```mermaid
flowchart LR
    C[Client] --> R[Router, 2 pods]
    R -->|90%| S[Stable model, 2 pods]
    R -->|10%| N[Canary model, 1 pod]
    N -. if it fails, retry .-> S
```

The router sends a chosen share of messages to the new (canary) version. If the canary fails, the message is retried on the stable version. Each of the two routers keeps the split in memory, so a restarted one sends everything to stable.

`split_test.py` changes the split while 4 clients send messages. One run on a laptop, with the v1 model:

| Stage | Requests | Failed | Sent to canary | Slowest |
|---|---:|---:|---:|---:|
| 0% | 407 | 0 | 0% | 69 ms |
| 10% | 399 | 0 | 7.8% | 76 ms |
| 50% | 406 | 0 | 54.4% | 90 ms |
| 100% | 399 | 0 | 100% | 77 ms |
| 50%, canary stopped | 427 | 0 | 51.1% (79 retried on stable) | 312 ms |
| 0%, stable restarted | 1,312 | 0 | 0% | 88 ms |

With the router's first 3-second connection timeout, stopping the canary made the slowest request take 3,049 ms. Lowering it to 0.25 seconds cut that to 312 ms.

Both versions here are the same model under different labels (now `v3` and `v4`), because the test is about moving traffic. To change the split by hand, send `PUT /split` with `{"canary_percent": 10}` and the `X-Admin-Token` header.

## Monitoring

![Grafana dashboard comparing the stable and canary versions](dashboard.png)

*One `split_test.py` run of 3,347 requests. When the canary (orange) is stopped, its error rate reaches 100%, but no request fails for users because the router retries on stable.*

Prometheus collects metrics every 5 seconds, and Grafana shows them.

| Metric | Source | What it shows |
|---|---|---|
| `router_requests_total` | Router | Answers sent to users, by HTTP code |
| `router_attempts_total` | Router | Calls to each version: ok, rejected or error |
| `router_attempt_seconds` | Router | Time taken by each version |
| `router_canary_percent` | Router | The current split |
| `model_confidence`, `model_info` | Model | Prediction confidence and running version |

- **Why the router measures errors:** a model that has crashed cannot report its own failures.
- **Accuracy check:** Prometheus's totals matched the test script's own counts exactly (3,372 requests in that run).
- **Confidence is not accuracy:** a wrong model can still be confident. Live accuracy needs labelled messages, which the [release controller](releases.md) replays.
- Grafana is view-only and has no admin account. The dashboard is defined in [`k8s/monitoring/dashboard.json`](../k8s/monitoring/dashboard.json).
