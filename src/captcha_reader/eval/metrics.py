"""Scores over (label, read) pairs."""

from collections import Counter

import numpy as np

THRESHOLDS = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
NOTHING = ""  # the missing side of an inserted or dropped character


def align(truth: str, read: str) -> list[tuple[str, str]]:
    """Pair characters along a shortest edit path, so wrong-length reads still line up."""
    cost = np.zeros((len(truth) + 1, len(read) + 1), np.int64)
    cost[:, 0] = np.arange(len(truth) + 1)
    cost[0, :] = np.arange(len(read) + 1)
    for i, a in enumerate(truth, 1):
        for j, b in enumerate(read, 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (a != b), cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    pairs, i, j = [], len(truth), len(read)
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (truth[i - 1] != read[j - 1]):
            pairs.append((truth[i - 1], read[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            pairs.append((truth[i - 1], NOTHING))
            i -= 1
        else:
            pairs.append((NOTHING, read[j - 1]))
            j -= 1
    return pairs[::-1]


def edit_distance(truth: str, read: str) -> int:
    return sum(a != b for a, b in align(truth, read))


def bootstrap_interval(correct: np.ndarray, rounds: int = 2000, seed: int = 0) -> list[float]:
    """95% interval on the mean of a boolean array."""
    rng = np.random.default_rng(seed)
    means = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(rounds)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def score(labels: list[str], reads: list[str], confidences: list[float]) -> dict:
    correct = np.array([a == b for a, b in zip(labels, reads, strict=True)])
    confidence = np.array(confidences)
    confusion: dict[str, Counter] = {}
    errors = 0
    for truth, read in zip(labels, reads, strict=True):
        for a, b in align(truth, read):
            confusion.setdefault(a, Counter())[b] += 1
            errors += a != b
    by_length = {}
    for length in sorted({len(label) for label in labels}):
        of_length = correct[[len(label) == length for label in labels]]
        by_length[str(length)] = {"n": len(of_length), "exact": float(of_length.mean())}
    coverage = []
    for threshold in THRESHOLDS:
        kept = confidence >= threshold
        coverage.append(
            {
                "threshold": threshold,
                "coverage": float(kept.mean()),
                "accuracy": float(correct[kept].mean()) if kept.any() else None,
                "kept": int(kept.sum()),
            }
        )
    return {
        "n": len(labels),
        "exact": float(correct.mean()),
        "exact_ci95": bootstrap_interval(correct),
        "character_error_rate": errors / sum(map(len, labels)),
        "by_length": by_length,
        "confusion": {a: dict(sorted(row.items())) for a, row in sorted(confusion.items())},
        "coverage": coverage,
    }
