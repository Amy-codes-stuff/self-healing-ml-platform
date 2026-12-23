"""Release versions one after another under live traffic, and count what users saw.

python scripts/release_test.py v6-wrong=back v6-slow=back v6-late=back v5=released
"""
import sys
import time
from collections import Counter

import start_release
from cluster import Traffic, kubectl


def main():
    plan = [arg.split("=") for arg in sys.argv[1:]]
    if not plan or any(len(p) != 2 or p[1] not in ("back", "released") for p in plan):
        raise SystemExit(__doc__)
    rows, all_right = [], True
    with Traffic() as traffic:
        for version, expected in plan:
            # Let the last release's numbers leave the monitoring window.
            time.sleep(5)
            traffic.stage, started = version, time.time()
            print(f"\n=== {version}", flush=True)
            start_release.start(version)
            result = "released" if start_release.follow() else "back"
            seconds = time.time() - started
            stable = kubectl("get", "deploy", "intent-stable",
                             "-o", "jsonpath={.spec.template.spec.containers[0].image}")
            right = result == expected and (stable == f"intent-service:{version}") == (result == "released")
            all_right &= right
            rows.append((version, result, seconds, stable, right))
        time.sleep(5)
    print(f"\n{'version':12}{'result':>10}{'seconds':>9}{'requests':>10}{'failed':>8}{'max ms':>8}  answered by")
    for version, result, seconds, stable, right in rows:
        seen = [r for r in traffic.records if r["stage"] == version]
        failed = sum(not r["ok"] for r in seen)
        all_right &= failed == 0
        print(f"{version:12}{result:>10}{seconds:>9.0f}{len(seen):>10}{failed:>8}{max(r['ms'] for r in seen):>8.0f}"
              f"  {dict(Counter(r['version'] for r in seen))}, stable is now {stable}{'' if right else '  UNEXPECTED'}")
    raise SystemExit(0 if all_right else 1)


if __name__ == "__main__":
    main()
