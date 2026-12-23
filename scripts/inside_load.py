"""Runs inside the cluster: send messages until told to stop, then print every result as JSON.

Each message uses a new connection, like a separate customer. A failed one is retried up to 3 times,
as most apps do, and both the first try and the final result are recorded.
"""
import http.client
import json
import sys
import threading
import time

CLIENTS = 4
RETRY_WAITS = (0.25, 0.5, 1)
stop, records = threading.Event(), []


def send(text):
    """Return None if the message was answered, or what went wrong."""
    try:
        connection = http.client.HTTPConnection("router", 80, timeout=15)
        connection.request("POST", "/predict", json.dumps({"text": text}), {"Content-Type": "application/json"})
        response = connection.getresponse()
        response.read()
        connection.close()
        return None if response.status == 200 else f"HTTP {response.status}"
    except Exception as error:
        return type(error).__name__


def client(number):
    i = number
    while not stop.is_set():
        started, text = time.time(), f"I lost my card, request {i}"
        first_error = error = send(text)
        for wait in RETRY_WAITS:
            if not error:
                break
            time.sleep(wait)
            error = send(text)
        records.append({"ok": not error, "first_error": first_error, "at": started,
                        "ms": (time.time() - started) * 1000})
        i += CLIENTS
        time.sleep(0.05)


threads = [threading.Thread(target=client, args=(i,)) for i in range(CLIENTS)]
for thread in threads:
    thread.start()
print("started", flush=True)
sys.stdin.readline()
stop.set()
for thread in threads:
    thread.join()
print(json.dumps(records))
