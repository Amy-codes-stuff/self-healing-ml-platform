"""Stop the controller halfway through a release, first politely and then by crashing it.

python scripts/crash_test.py v4
"""
import subprocess
import sys
import threading
import time

import start_release
from cluster import Traffic, get_split, kubectl

NODE = "desktop-control-plane"


def wait_for_split(percent, timeout):
    started = time.time()
    while get_split() != percent:
        if time.time() - started > timeout:
            raise SystemExit(f"the split did not reach {percent}% within {timeout}s")
        time.sleep(0.25)
    return time.time() - started


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    image = ("get", "deploy", "intent-stable", "-o", "jsonpath={.spec.template.spec.containers[0].image}")
    before = kubectl(*image)
    with Traffic() as traffic:
        for name, percent, stop in (
                ("told to stop", 10, lambda: kubectl("delete", "job", "release", "--wait=false")),
                ("crashed", 50, lambda: subprocess.run(
                    ["docker", "exec", NODE, "pkill", "-9", "-f", "controller.release"], check=True))):
            print(f"\n=== {name} at {percent}%", flush=True)
            traffic.stage = name
            start_release.start(sys.argv[1])
            log = threading.Thread(target=start_release.follow)
            log.start()
            wait_for_split(percent, 150)
            time.sleep(3)
            stop()
            seconds = wait_for_split(0, 60)
            log.join()
            time.sleep(3)
            print(f"all traffic was back on stable after {seconds:.1f}s")
    failed = [r for r in traffic.records if not r["ok"]]
    after = kubectl(*image)
    print(f"\n{len(traffic.records)} requests, {len(failed)} failed; stable was {before} and is {after}")
    raise SystemExit(1 if failed or before != after else 0)


if __name__ == "__main__":
    main()
