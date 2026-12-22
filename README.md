# Self-Healing ML Deployment Platform

Sorts bank customer messages into 77 intents, and will release new model versions gradually, rolling back bad ones automatically.

**Status:** Phases 1 (training) and 2 (serving) complete. Release and rollback are not built yet.

## Phase 1

```powershell
docker build -f Dockerfile.train -t ml-platform-train .
docker run --rm --memory=2g -v "${PWD}:/work" ml-platform-train python -m training.data
docker run --rm --memory=2g -v "${PWD}:/work" ml-platform-train python -m training.baseline
docker run --rm --memory=2g -v "${PWD}:/work" ml-platform-train python -m pytest
```

`training.data` expects Banking77's `train.csv` and `test.csv` in `data/raw/`.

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

## Data splits

| Split | Used for |
|---|---|
| `train` | Fitting models |
| `val` | Choosing settings |
| `replay` | Labelled traffic for checking live releases later |
| `test` | Final score only |

Data: [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI, CC BY 4.0.
