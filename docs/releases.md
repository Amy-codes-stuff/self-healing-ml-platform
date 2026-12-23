# Releases: automatic rollback and failure tests

[Back to the README](../README.md)

## How a release works

```mermaid
flowchart LR
    A[Start new version, no user traffic] --> B{Accuracy on 1,000 labelled messages}
    B -->|good| C[10% of traffic] --> D[50%] --> E[100%] --> F[New version becomes stable]
    B -->|worse| R[Roll back]
    C & D & E -->|errors, slow, or no data| R
```

The [controller](../controller/release.py) is a Python program that runs as a Kubernetes Job. The limits are in [`release_policy.json`](../release_policy.json):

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

![The controller rolls back v6-late](rollback.gif)

*A separate run of `v6-late`. It takes over all traffic, starts failing, and is rolled back. No request fails for users, because the router retries on stable.*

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

After `python scripts/setup.py`:

```powershell
python scripts/release_test.py v6-wrong=back v6-slow=back v6-late=back v5=released
python scripts/crash_test.py v4
kubectl apply -k k8s
python scripts/failure_test.py
```

`kubectl apply -k k8s` puts `v3` back as the stable version, which `failure_test.py` expects.

After changing the controller or a model, build it under a new tag. The cluster keeps its copy of a tag it already has, so it would silently run the old one.

To release one version, run `python scripts/start_release.py v5` while traffic is flowing.

## Failure tests

[`scripts/failure_test.py`](../scripts/failure_test.py) breaks parts of the platform during real releases. "Crash" means killing the program with `kill -9`, so it can't finish its work. The messages come from inside the cluster, each on a new connection.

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
