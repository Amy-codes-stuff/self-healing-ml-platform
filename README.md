# Self-Healing ML Deployment Platform

[![CI](https://github.com/Amy-codes-stuff/self-healing-ml-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Amy-codes-stuff/self-healing-ml-platform/actions/workflows/ci.yml)

Releases new versions of a machine learning model a little at a time, and rolls back bad ones by itself.

The model is a fine-tuned DistilBERT that sorts bank customer messages into 77 intents, such as "lost card" or "refund not showing up". The platform around it runs on Kubernetes.

![A bad version takes over traffic, starts failing, and is rolled back automatically](docs/rollback.gif)

*A real release, sped up. The new version (orange) passes every check at first, then starts failing once it has all the traffic. The controller sends everyone back to the old version (blue), and no user request fails.*

## Results

| | |
|---|---|
| **Bad releases caught** | 3 of 3: one with wrong answers, one slow, one that started failing late |
| **Failed user requests during those releases and a good one** | 0 of 19,346 |
| **Failed requests while crashing pods and stopping Prometheus** | 0 of 21,896 after retries (6 failed on the first try) |
| **Model quality** | 0.920 macro-F1 against 0.882 for a TF-IDF baseline: 32% fewer mistakes on 3,080 test messages |
| **Model size and speed** | 75% smaller and 72% lower p95 latency after INT8 quantization, with the same test score |

Everything was measured on one laptop, with simulated users and faults added on purpose.

## How it works

```mermaid
flowchart LR
    U[Users] --> R[Router, 2 pods]
    C[Release controller] -->|sets the split| R
    R -->|"10%, 50%, 100%"| N[New version]
    R --> S[Stable version]
    N -. "failed? retry" .-> S
    R -->|errors and speed| P[Prometheus]
    P -.->|safe to continue?| C
```

1. **Before a release**, GitHub Actions scores the model and blocks it if it is too inaccurate, too slow, or gives different answers on an older CPU.
2. **Before any user sees it**, the controller compares both versions on 1,000 labelled messages. A wrong model can be fast, error-free and confident, so live metrics alone would miss it.
3. **At each step**, it compares errors and response times on live traffic. If the new version is worse, or there isn't enough data to judge, it rolls back.
4. **If the controller itself dies**, the traffic split expires, and everyone is back on the old version within 30 seconds.

## Problems found along the way

- **The same model gave wrong answers on a different CPU.** The quality gate failed on a model that hadn't changed. Emulating an older CPU reproduced it: without VNNI instructions, sums of 8-bit weights overflow. The model now uses 7-bit weights, and CI checks it on an emulated older CPU. [More](docs/model.md#a-bug-the-gate-caught-right-on-one-cpu-wrong-on-another)
- **The controller nearly released a bad version.** A fault that began late was averaged away by the healthy traffic before it. Errors are now judged on the last 30 seconds only, and the final step lasts longer. [More](docs/releases.md#design-choices)
- **The router was a single point of failure.** Crashing it cut everyone off for 5.6 to 16.6 seconds. With two routers, that fell to about 1 second of partial failures, which clients cover by retrying. [More](docs/releases.md#what-the-tests-changed)

## Try it

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) with Kubernetes turned on, Python 3.12 or newer, and about 6 GB of memory for Docker. No Python packages or cloud account are needed.

```powershell
git clone https://github.com/Amy-codes-stuff/self-healing-ml-platform.git
cd self-healing-ml-platform
python scripts/setup.py
```

Then open the dashboard in one terminal, and release a bad version in another:

```powershell
kubectl -n ml-platform port-forward service/grafana 3030:3000
```

```powershell
python scripts/release_test.py v6-late=back
```

Watch it at http://127.0.0.1:3030. To remove everything, run `kubectl delete namespace ml-platform`.

## Find your way around

| Folder | What's in it | Read more |
|---|---|---|
| [`training/`](training), [`serving/`](serving), [`release/`](release) | Model training, the API, and the CI quality gate | [The model](docs/model.md) |
| [`router/`](router), [`k8s/`](k8s) | Traffic splitting, Kubernetes files and the dashboard | [The platform](docs/platform.md) |
| [`controller/`](controller), [`scripts/`](scripts) | Automatic release and rollback, and the failure tests | [Releases](docs/releases.md) |
| [`tests/`](tests) | 62 unit tests, run on every push | |

## Limits

- It has only run on a local cluster, not in production or in the cloud.
- Releases are started with a script. CI checks the model but doesn't deploy it.
- Nothing watches a version after its release is finished, so a fault that first appears later isn't rolled back.
- The steps take minutes to suit a demo. Real ones would take hours.

**Built with** Python, PyTorch, Hugging Face Transformers, ONNX Runtime, FastAPI, Docker, Kubernetes, Prometheus, Grafana, MLflow and GitHub Actions.

Data: [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI, CC BY 4.0.
