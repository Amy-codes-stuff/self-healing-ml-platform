"""Wait for the service, then check it answers correctly with the expected model version."""
import json
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8010"


def call(path, body=None):
    request = urllib.request.Request(URL + path, headers={"Content-Type": "application/json"},
                                     data=json.dumps(body).encode() if body else None)
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.load(response)


def main():
    for attempt in range(30):
        try:
            call("/health")
            break
        except OSError:
            if attempt == 29:
                raise
            time.sleep(1)
    answer = call("/predict", {"text": "I cannot find my card anywhere"})
    print(answer)
    assert answer["intent"] == "lost_or_stolen_card"
    assert answer["model_version"] == json.loads(Path("model.json").read_text(encoding="utf-8"))["version"]


if __name__ == "__main__":
    main()
