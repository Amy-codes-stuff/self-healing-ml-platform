"""The rules for blocking a release. Each check returns a reason, or None if all is well."""
from dataclasses import dataclass


@dataclass
class Stats:
    requests: float
    errors: float
    p95_ms: float | None

    @property
    def error_rate(self):
        return self.errors / self.requests if self.requests else 0.0


def accuracy(expected, stable, canary):
    """Share of labelled messages each version got right. A failed call (None) counts as wrong."""
    def right(answers):
        return sum(a == e for a, e in zip(answers, expected, strict=True)) / len(expected)
    return right(stable), right(canary)


def check_accuracy(stable, canary, policy):
    # The tiny margin stops rounding from failing a drop of exactly the limit.
    if not stable - canary <= policy["max_accuracy_drop"] + 1e-9:
        return (f"accuracy fell from {stable:.1%} to {canary:.1%}, "
                f"more than the allowed {policy['max_accuracy_drop']:.0%}")


def check_errors(stable, canary, policy):
    # A few errors can be bad luck, so one alone never stops a release.
    limit = stable.error_rate + policy["max_error_rate_increase"]
    if canary.errors >= policy["min_errors"] and canary.error_rate > limit:
        return f"error rate is {canary.error_rate:.1%}, above the {limit:.1%} limit"


def check_latency(stable_p95, canary_p95, policy):
    if stable_p95 is None or canary_p95 is None:
        return "there is no response time to compare"
    # Both must be true: 3 ms against 1 ms is three times slower, but nobody would notice.
    if (canary_p95 > stable_p95 * policy["max_latency_ratio"]
            and canary_p95 - stable_p95 > policy["min_latency_gap_ms"]):
        return f"p95 is {canary_p95:.0f} ms, against {stable_p95:.0f} ms for stable"
