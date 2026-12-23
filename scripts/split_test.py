"""Change the traffic split under steady load, stop the canary, restart stable, and count failures.

Uses the local docker-desktop cluster. Ends with all traffic on stable.
"""
import time
from collections import Counter

from cluster import Traffic, kubectl, set_split

# Name, canary percent, seconds, and an optional kubectl command to run mid-traffic.
STAGES = [
    ("0%", 0, 8, None),
    ("10%", 10, 8, None),
    ("50%", 50, 8, None),
    ("100%", 100, 8, None),
    ("50%, canary stopped", 50, 12, ("scale", "deploy/intent-canary", "--replicas=0")),
    ("0%, stable restarted", 0, 25, ("rollout", "restart", "deploy/intent-stable")),
]


def main():
    with Traffic() as traffic:
        try:
            for i, (_, percent, seconds, command) in enumerate(STAGES):
                set_split(percent)
                traffic.stage = i
                if command:
                    kubectl(*command)
                time.sleep(seconds)
        finally:
            traffic.pause()
            set_split(0)
            kubectl("scale", "deploy/intent-canary", "--replicas=1")

    print(f"{'split':22}{'requests':>9}{'failed':>8}{'sent to canary':>16}{'fell back':>11}{'p95 ms':>8}{'max ms':>8}  versions")
    for i, (name, *_) in enumerate(STAGES):
        rows = [r for r in traffic.records if r["stage"] == i]
        times = sorted(r["ms"] for r in rows)
        sent = sum(r["sent_to"] == "canary" for r in rows)
        fell_back = sum(r["sent_to"] == "canary" and r["served_by"] == "stable" for r in rows)
        failed = sum(not r["ok"] for r in rows)
        print(f"{name:22}{len(rows):>9}{failed:>8}{sent / len(rows):>15.1%} {fell_back:>11}"
              f"{times[int(len(times) * .95)]:>8.0f}{times[-1]:>8.0f}  {dict(Counter(r['version'] for r in rows))}")
    failures = [r for r in traffic.records if not r["ok"]]
    print(f"total: {len(traffic.records)} requests, {len(failures)} failed")
    if failures:
        print("first failure:", failures[0])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
