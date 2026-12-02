"""Reference baseline: pair running mean (Beta-binomial), no item information.

Prior Beta(1.13, 1.73) = moment fit to the accuracies of eligible public pairs.
Evidence = labels whose benchmark_id and full subject metadata equal the target's.
"""
A, B = 1.13, 1.73
_K = ("normalized_name", "provider", "release_date", "access_date", "harness",
      "reasoning_effort", "harness_version", "subject_features_extra")


def predict(input, labeled=None):
    s, it = input
    b = it.get("benchmark_id", "")
    k = n = 0
    for (hs, hi), y in labeled or ():
        if hi.get("benchmark_id", "") == b and all(hs.get(x, "") == s.get(x, "") for x in _K):
            k += int(y)
            n += 1
    return (A + k) / (A + B + n)
