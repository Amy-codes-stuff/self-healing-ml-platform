# Self-Healing ML Deployment Platform

[![CI](https://github.com/Amy-codes-stuff/self-healing-ml-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Amy-codes-stuff/self-healing-ml-platform/actions/workflows/ci.yml)

Sorts bank customer messages into 77 intents, and releases new model versions gradually, rolling back bad ones automatically.

**Status:** Phases 1 (training), 2 (serving), 3 (quality gate), 4 (Kubernetes and traffic splitting), 5 (live monitoring), 6 (automatic release and rollback) and 7 (failure tests) complete.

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
    C[Client] --> R[Router, 2 pods]
    R -->|90%| S[Stable model, 2 pods]
    R -->|10%| N[Canary model, 1 pod]
    N -. if it fails, retry .-> S
```

The router sends a chosen share of messages to the new (canary) version. If the canary fails, the message is retried on the stable version. Each of the two routers keeps the split in memory, so a restarted one sends everything to stable.

Run it on Docker Desktop's built-in Kubernetes, after building the images:

```powershell
python -m release.fetch
docker build -f Dockerfile.serve --build-arg MODEL_DIR=models/release --build-arg MODEL_VERSION=v3 -t intent-service:v3 .
docker build -f Dockerfile.serve --build-arg MODEL_DIR=models/release --build-arg MODEL_VERSION=v4 -t intent-service:v4 .
docker build -f Dockerfile.router -t model-router:v6 .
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
- **Confidence is not accuracy:** a wrong model can still be confident. Live accuracy needs labelled messages, which the [release controller](#phase-6-automatic-release-and-rollback) replays.
- Grafana is view-only and has no admin account. The dashboard is defined in [`k8s/monitoring/dashboard.json`](k8s/monitoring/dashboard.json).

## Phase 6: automatic release and rollback

```mermaid
flowchart LR
    A[Start new version, no user traffic] --> B{Accuracy on 1,000 labelled messages}
    B -->|good| C[10% of traffic] --> D[50%] --> E[100%] --> F[New version becomes stable]
    B -->|worse| R[Roll back]
    C & D & E -->|errors, slow, or no data| R
```

The [controller](controller/release.py) is a Python program that runs as a Kubernetes Job. The limits are in [`release_policy.json`](release_policy.json):

| Check | A version is rolled back if |
|---|---|
| Accuracy | It is more than 2 points below stable on the same labelled messages |
| Errors | Its error rate over the last 30 seconds is more than 1 point above stable's |
| Speed | Its p95 is over 1.5 times stable's, and at least 25 ms slower |
| Data | Prometheus can't be read 3 times in a row, or too few requests arrive to judge |

### Results

Four releases in a row on a laptop, with 4 clients sending messages throughout (`scripts/release_test.py`):

| Version | Fault | Result | Caught by | Answers users got from it | Failed requests |
|---|---|---|---|---:|---:|
| `v6-wrong` | 5 of 77 intents mixed up | Rolled back | Accuracy (86.6% against 92.7%) | 0 | 0 of 2,050 |
| `v6-slow` | 80 ms added to each answer | Rolled back at 10% | p95 (146 ms against 40 ms) | 125 | 0 of 3,773 |
| `v6-late` | 20% errors, starting after 100 seconds | Rolled back at 100% | Errors (2.2%) | 2,799 | 0 of 5,895 |
| `v5` | None | Released | | 4,610 | 0 of 7,628 |

![Dashboard while v6-late starts failing and is rolled back](docs/rollback.png)

*`v6-late` (orange) takes over all traffic, starts failing, and is rolled back. No request fails for users, because the router retries on stable.*

### When the controller itself fails

The traffic split expires after 30 seconds unless the controller renews it, so a dead controller cannot leave users on an unproven version.

| Test | Time until all traffic was on stable | Failed requests |
|---|---:|---:|
| Told to stop at 10% | 0.3 s | 0 |
| Killed (`kill -9`) at 50% | 26.7 s | 0 |

Both tests ran back to back, with 5,591 requests in total.

### Design choices

- **Accuracy comes first**, because a wrong model can be fast, error-free and confident. Users never see a version that fails it.
- **Any surprise is a rollback.** An unexpected error or missing data never counts as a pass.
- **Late faults:** the first version of the controller nearly released a model that started failing late. The 100% stage is now 60 seconds instead of 20, and errors are judged on recent traffic so a healthy start can't hide them. `v6-late` tests this: it is still healthy when the first version would have finished.
- **Few permissions:** the controller can only read and change the two model Deployments.

### Limits

- Nothing watches a version after it is released, so a fault that first appears later is not rolled back.
- The stages take minutes to suit a demo. A real release would run for hours.
- The labelled messages are fixed, so they can't show a change in what customers ask.

### Try it

After starting Phases 4 and 5:

```powershell
docker build -f Dockerfile.controller -t release-controller:v3 .
docker build -f Dockerfile.serve --build-arg MODEL_DIR=models/release --build-arg MODEL_VERSION=v5 -t intent-service:v5 .
foreach ($f in "wrong", "slow", "late") { docker build -f Dockerfile.faulty --build-arg FAULT=$f -t intent-service:v6-$f . }
python scripts/release_test.py v6-wrong=back v6-slow=back v6-late=back v5=released
python scripts/crash_test.py v4
```

After changing the controller or a model, build it under a new tag. The cluster keeps its copy of a tag it already has, so it would silently run the old one.

To release one version, run `python scripts/start_release.py v5` while traffic is flowing.

## Phase 7: failure tests

[`scripts/failure_test.py`](scripts/failure_test.py) breaks parts of the platform during real releases. "Crash" means killing the program with `kill -9`, so it can't finish its work. The messages come from inside the cluster, each on a new connection.

| What was broken | Result | Requests | Failed on first try | Failed after retries |
|---|---|---:|---:|---:|
| Both pods of the new version crash at 50% | Rolled back (18.5% errors) | 3,848 | 0 | 0 |
| Prometheus stops at 10% | Rolled back (can't judge) | 2,957 | 0 | 0 |
| The new version can't start | Rolled back after 120 s, no traffic sent | 7,087 | 0 | 0 |
| A router crashes at 10%, then a stable pod at 50% | Good version still released | 8,004 | 6 | 0 |

A failed message is retried up to 3 times, after 0.25, 0.5 and 1 second.

### What the tests changed

| Crash, with no retries by the client | Before | After |
|---|---|---|
| Router | 41 and 104 failed requests, over 5.6 and 16.6 s | 32 and 47, over about 1 s |
| Stable model pod, 5 crashes each | 3 failed requests | 0 |

- **There was only one router**, so a crash cut everyone off. There are now two, and the controller sets the split on both.
- **A retry could reach the same dead pod.** The router now tries up to 6 times while pods refuse to connect. A slow or failing model still gets only two tries.

### Limits

- A router crash still causes about a second of failed first tries, until Kubernetes stops sending traffic to it. Clients need to retry.
- Everything runs on one machine, so losing the whole machine is not tested.

## Data splits

| Split | Used for |
|---|---|
| `train` | Fitting models |
| `val` | Choosing settings |
| `replay` | Labelled messages for checking a new version before release |
| `test` | Final score only |

Data: [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI, CC BY 4.0.
