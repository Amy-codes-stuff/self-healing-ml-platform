# Self-Healing ML Deployment Platform

[![CI](https://github.com/Amy-codes-stuff/self-healing-ml-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Amy-codes-stuff/self-healing-ml-platform/actions/workflows/ci.yml)

Sorts bank customer messages into 77 intents, and will release new model versions gradually, rolling back bad ones automatically.

**Status:** Phases 1 (training), 2 (serving), 3 (quality gate), 4 (Kubernetes and traffic splitting) and 5 (live monitoring) complete. Automatic release and rollback are not built yet.

## Phase 1

```powershell
docker build -f Dockerfile.train -t ml-platform-train .
docker run --rm --memory=2g -v "${PWD}:/work" ml-platform-train python -m training.data
docker run --rm --memory=2g -v "${PWD}:/work" ml-platform-train python -m training.baseline
docker run --rm --memory=2g -v "${PWD}:/work" ml-platform-train python -m pytest
```

`training.data` downloads Banking77 the first time it runs and checks that it is the expected version.

### DistilBERT (Google Colab)

Open `notebooks/train_distilbert.ipynb` in Colab, choose a GPU runtime and run all cells. It downloads `distilbert-results.zip`.

The notebook is generated from `training/*.py`. After changing that code, run `python scripts/build_notebook.py`.

## Results

Measured once on the 3,080-message test set, after both models were locked:

| Model | Macro-F1 | Accuracy | Wrong |
|---|---:|---:|---:|
| TF-IDF + logistic regression | 0.882 | 88.2% | 363 |
| DistilBERT | 0.920 | 92.0% | 245 |
| DistilBERT, INT8 v3 (served) | **0.920** | **92.0%** | **245** |

DistilBERT's macro-F1 gain over the baseline is 0.038 (95% bootstrap interval 0.028 to 0.048). Full output: [`results/comparison_test.json`](results/comparison_test.json).

To check both models on the tuning set:

```powershell
docker build -f Dockerfile.distilbert -t ml-platform-distilbert .
docker run --rm --memory=3g -v "${PWD}:/work" ml-platform-distilbert python -m training.compare --split val
```

## Phase 2: serving

Convert the trained model, build the service and run it:

```powershell
docker run --rm --memory=3g -v "${PWD}:/work" ml-platform-distilbert python -m training.export_onnx
docker build -f Dockerfile.serve --build-arg MODEL_VERSION=v1 -t intent-service:v1 .
docker run --rm --memory=512m --cpus=2 -p 127.0.0.1:8010:8000 intent-service:v1
```

Open http://127.0.0.1:8010/docs to try it. `POST /predict` takes `{"text": "..."}` and returns the intent, confidence and model version. `GET /health` answers only once the model has loaded.

| Version | Size | p50 | p95 | Macro-F1 (tuning set) |
|---|---:|---:|---:|---:|
| TF-IDF baseline | 13 MB | 1.2 ms | 1.5 ms | 0.886 |
| DistilBERT, PyTorch | 268 MB | 22.7 ms | 38.3 ms | 0.907 |
| DistilBERT, ONNX | 269 MB | 14.8 ms | 28.1 ms | 0.907 |
| DistilBERT, ONNX INT8 v3 | **68 MB** | **5.9 ms** | **10.9 ms** | **0.904** |

Model time for one message at a time, using 2 threads on an Intel i5-12450HX laptop. Rerun with `python -m training.benchmark` in the `ml-platform-distilbert` image; full output is in [`results/serving_benchmark.json`](results/serving_benchmark.json).

Through the API, limited to 2 CPUs, with `scripts/load_test.py` on the same laptop (measured with v1):

| Clients | Predictions at once | Requests/s | p95 |
|---:|---:|---:|---:|
| 1 | 1 | 87 | 18 ms |
| 8 | up to 8 | 47 | 300 ms |
| 8 | 1 (default) | 90 | 126 ms |

Parallel predictions compete for the same CPUs, so the service runs one at a time. Change this with `MODEL_CONCURRENCY` and `MODEL_THREADS`.

## Phase 3: quality gate

Every push runs the tests, downloads the model named in [`model.json`](model.json), checks its SHA-256, and scores it on the tuning set. The model is blocked if it misses any limit in [`quality_gate.json`](quality_gate.json):

| Check | Limit | v3 | v2-bad |
|---|---:|---:|---:|
| Macro-F1 | at least 0.896 (baseline + 0.01) | 0.904 | **0.846** |
| p95 latency | at most 100 ms | 11 ms | 11 ms |
| Same answers on an older CPU | at least 38 of 40 | 40 | not reached |
| Verdict | | Passed | **Blocked** |

`v2-bad` is v1 with 5 intents mixed up. It loads and answers normally, so only the score gives it away.

### A bug the gate caught: right on one CPU, wrong on another

v1 passed the gate, then failed it later with nothing about the model changed. Emulating an older CPU with QEMU reproduced the problem:

| Model | Laptop CPU (has VNNI) | Older CPU (no VNNI) |
|---|---:|---:|
| v1, 8-bit weights | 38 of 40 correct | **0 of 40** |
| v3, 7-bit weights | 38 of 40 correct | 38 of 40 correct |

Without VNNI instructions, sums of full 8-bit weights overflow, and the model gives wrong answers without any error. v3 uses 7-bit weights, which have room to spare. On the test set it makes the same number of mistakes as the full PyTorch model (245 of 3,080). Every push now also runs [`release/cpu_check.py`](release/cpu_check.py) on an emulated older CPU, so a pass no longer depends on which machine GitHub assigns.

### Releasing a model

To release a new model, run `python -m release.package --version v4`, upload the zip from `dist/` to a GitHub Release tagged `model-v4`, then commit the updated `model.json`.

The [`model-v1` release](https://github.com/Amy-codes-stuff/self-healing-ml-platform/releases/tag/model-v1) also has `training-backup-v1.zip`, with the full PyTorch model, the baseline and the MLflow run history.

## Phase 4: two versions on Kubernetes

```mermaid
flowchart LR
    C[Client] --> R[Router]
    R -->|90%| S[Stable model, 2 pods]
    R -->|10%| N[Canary model, 1 pod]
    N -. if it fails, retry .-> S
```

The router sends a chosen share of messages to the new (canary) version. If the canary fails, the message is retried on the stable version. The split is kept in memory, so a restarted router sends everything to stable.

Run it on Docker Desktop's built-in Kubernetes, after building the images:

```powershell
python -m release.fetch
docker build -f Dockerfile.serve --build-arg MODEL_DIR=models/release --build-arg MODEL_VERSION=v3 -t intent-service:v3 .
docker build -f Dockerfile.serve --build-arg MODEL_DIR=models/release --build-arg MODEL_VERSION=v4 -t intent-service:v4 .
docker build -f Dockerfile.router -t model-router:v4 .
kubectl apply -f k8s/namespace.yaml
kubectl -n ml-platform create secret generic router-admin --from-literal=token=$([guid]::NewGuid())
kubectl apply -k k8s
python scripts/split_test.py
```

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

In this phase, both versions are the same model under different labels (now `v3` and `v4`), because the test is about moving traffic. To change the split by hand, send `PUT /split` with `{"canary_percent": 10}` and the `X-Admin-Token` header.

## Phase 5: live monitoring

![Grafana dashboard comparing the stable and canary versions](docs/dashboard.png)

*One `split_test.py` run of 3,347 requests. When the canary (orange) is stopped, its error rate reaches 100%, but no request fails for users because the router retries on stable.*

Prometheus collects metrics every 5 seconds, and Grafana shows them. After starting Phase 4:

```powershell
kubectl apply -k k8s/monitoring
kubectl -n ml-platform port-forward service/grafana 3030:3000
```

Open http://127.0.0.1:3030, then run `python scripts/split_test.py` in another terminal to send traffic.

| Metric | Source | What it shows |
|---|---|---|
| `router_requests_total` | Router | Answers sent to users, by HTTP code |
| `router_attempts_total` | Router | Calls to each version: ok, rejected or error |
| `router_attempt_seconds` | Router | Time taken by each version |
| `router_canary_percent` | Router | The current split |
| `model_confidence`, `model_info` | Model | Prediction confidence and running version |

- **Why the router measures errors:** a model that has crashed cannot report its own failures.
- **Accuracy check:** Prometheus's totals matched the test script's own counts exactly (3,372 requests in that run).
- **Confidence is not accuracy:** a wrong model can still be confident. Live accuracy needs labelled messages, which the release controller will replay.
- Grafana is view-only and has no admin account. The dashboard is defined in [`k8s/monitoring/dashboard.json`](k8s/monitoring/dashboard.json).

## Data splits

| Split | Used for |
|---|---|
| `train` | Fitting models |
| `val` | Choosing settings |
| `replay` | Labelled traffic for checking live releases later |
| `test` | Final score only |

Data: [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI, CC BY 4.0.
