"""CTC label encoding and greedy decoding. Class 0 is the blank. NumPy only."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Read:
    text: str
    confidence: float  # probability of the best path
    min_char_confidence: float


def encode(label: str, alphabet: str) -> list[int]:
    return [alphabet.index(c) + 1 for c in label]


def decode(logits: np.ndarray, alphabet: str) -> list[Read]:
    """Greedy decoding of NxTxC logits."""
    shifted = logits.astype(np.float64)
    shifted = shifted - shifted.max(-1, keepdims=True)
    best_probability = 1.0 / np.exp(shifted).sum(-1)
    best = shifted.argmax(-1)
    reads = []
    for classes, probabilities in zip(best, best_probability, strict=True):
        text, lowest, previous = [], 1.0, 0
        for k, p in zip(classes, probabilities, strict=True):
            if k != 0 and k != previous:
                text.append(alphabet[k - 1])
                lowest = min(lowest, float(p))
            previous = k
        path = float(np.exp(np.log(np.maximum(probabilities, 1e-9)).sum()))
        reads.append(Read("".join(text), path, lowest if text else 0.0))
    return reads
