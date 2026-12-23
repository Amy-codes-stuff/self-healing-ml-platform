# Self-Healing ML Deployment Platform

[![CI](https://github.com/Amy-codes-stuff/self-healing-ml-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Amy-codes-stuff/self-healing-ml-platform/actions/workflows/ci.yml)

Sorts bank customer messages into 77 intents, and will release new model versions gradually, rolling back bad ones automatically.

**Status:** Phases 1 (training), 2 (serving) and 3 (quality gate) complete. Release and rollback are not built yet.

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
| DistilBERT, INT8 (served) | **0.921** | **92.1%** | **244** |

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
| TF-IDF baseline | 13 MB | 1.2 ms | 1.8 ms | 0.886 |
| DistilBERT, PyTorch | 268 MB | 25.1 ms | 42.9 ms | 0.907 |
| DistilBERT, ONNX | 269 MB | 15.9 ms | 30.3 ms | 0.907 |
| DistilBERT, ONNX INT8 | **68 MB** | **6.3 ms** | **12.3 ms** | **0.908** |

Model time for one message at a time, using 2 threads on an Intel i5-12450HX laptop. Rerun with `python -m training.benchmark` in the `ml-platform-distilbert` image; full output is in [`results/serving_benchmark.json`](results/serving_benchmark.json).

Through the API, limited to 2 CPUs, with `scripts/load_test.py` on the same laptop:

| Clients | Predictions at once | Requests/s | p95 |
|---:|---:|---:|---:|
| 1 | 1 | 87 | 18 ms |
| 8 | up to 8 | 47 | 300 ms |
| 8 | 1 (default) | 90 | 126 ms |

Parallel predictions compete for the same CPUs, so the service runs one at a time. Change this with `MODEL_CONCURRENCY` and `MODEL_THREADS`.

## Phase 3: quality gate

Every push runs the tests, downloads the model named in [`model.json`](model.json), checks its SHA-256, and scores it on the tuning set. The model is blocked if it misses any limit in [`quality_gate.json`](quality_gate.json):

| Check | Limit | v1 | v2-bad |
|---|---:|---:|---:|
| Macro-F1 | at least 0.896 (baseline + 0.01) | 0.908 | **0.846** |
| p95 latency | at most 100 ms | 11 ms | 11 ms |
| Verdict | | Passed | **Blocked** |

`v2-bad` is v1 with 5 intents mixed up. It loads and answers normally, so only the score gives it away.

To release a new model, run `python -m release.package --version v2`, upload the zip from `dist/` to a GitHub Release tagged `model-v2`, then commit the updated `model.json`.

The [`model-v1` release](https://github.com/Amy-codes-stuff/self-healing-ml-platform/releases/tag/model-v1) also has `training-backup-v1.zip`, with the full PyTorch model, the baseline and the MLflow run history.

## Data splits

| Split | Used for |
|---|---|
| `train` | Fitting models |
| `val` | Choosing settings |
| `replay` | Labelled traffic for checking live releases later |
| `test` | Final score only |

Data: [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI, CC BY 4.0.
