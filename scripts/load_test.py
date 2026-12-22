"""Send the tuning messages to a running service; report latency, errors and accuracy."""
import argparse
import http.client
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.data import OUT, read_rows  # noqa: E402


def percentile(values, p):
    return sorted(values)[min(len(values) - 1, int(len(values) * p / 100))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--clients", type=int, default=1)
    args = parser.parse_args()
    host = urlsplit(args.url).netloc
    rows = read_rows(OUT / "val.csv")
    times, errors, correct = [], [], []

    def client(part):
        connection = http.client.HTTPConnection(host, timeout=10)
        for text, label in part:
            started = time.perf_counter()
            try:
                connection.request("POST", "/predict", json.dumps({"text": text}),
                                   {"Content-Type": "application/json"})
                response = connection.getresponse()
                body = response.read()
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}")
                times.append((time.perf_counter() - started) * 1000)
                correct.append(json.loads(body)["intent"] == label)
            except Exception as error:
                errors.append(repr(error))
                connection.close()

    started = time.perf_counter()
    threads = [threading.Thread(target=client, args=(rows[i::args.clients],)) for i in range(args.clients)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    seconds = time.perf_counter() - started
    if not times:
        raise SystemExit(f"every request failed, for example: {errors[0]}")
    print(json.dumps({
        "clients": args.clients, "requests": len(rows), "errors": len(errors),
        "requests_per_second": round(len(times) / seconds, 1),
        "p50_ms": round(percentile(times, 50), 1), "p95_ms": round(percentile(times, 95), 1),
        "accuracy": round(sum(correct) / len(correct), 4)}))


if __name__ == "__main__":
    main()
