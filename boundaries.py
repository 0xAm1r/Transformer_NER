"""Estimate entity boundary evidence and find the best legal BIO sequence."""
from collections import Counter

import numpy as np


def shape(token):
    if token.isdigit():
        return "number"
    if token.isalpha():
        return "upper" if token[0].isupper() else "lower"
    return token if token in ",;-.:/()|•@" else "symbol"


def features(text, offsets):
    """Describe each gap without retaining names or other document text."""
    parts = ["edge", *(shape(text[s:e]) for s, e in offsets), "edge"]
    for i, (left, right) in enumerate(zip(parts, parts[1:])):
        whitespace = text[offsets[i-1, 1]:offsets[i, 0]] if 0 < i < len(offsets) else "\n"
        gap = "line" if "\n" in whitespace else "space" if whitespace else "join"
        yield gap, f"{gap}_left_{left}", f"{gap}_right_{right}", f"{left}_{right}"


def fit_boundaries(examples, labels):
    """Learn smoothed log likelihood ratios for starts and ends of each type."""
    kinds = [name[2:] for name in labels[1::2]]
    expected = ["O"] + [p + k for k in kinds for p in ("B-", "I-")]
    if labels != expected:
        raise ValueError("Expected O followed by paired B- and I- labels")
    background = Counter()
    counts = [Counter() for _ in range(2 * len(kinds))]
    for text, offsets, entities in examples:
        gaps = list(features(text, offsets))
        for gap in gaps:
            background.update(gap)
        for start, end, kind in entities:
            first = offsets[:, 1].searchsorted(start, side="right")
            last = offsets[:, 0].searchsorted(end)
            index = 2 * kinds.index(kind)
            counts[index].update(gaps[first])
            counts[index + 1].update(gaps[last])

    # Four features per gap. Bound rare-feature influence on small datasets.
    weights = {}
    totals = np.array([c.total() / 4 for c in counts])
    for key, n in background.items():
        prior = (n + 1) / (background.total() / 4 + 1)
        observed = np.array([c[key] for c in counts])
        weights[key] = np.log((observed + 0.5) / (totals * prior + 0.5)).clip(-3, 3).tolist()
    return weights


def best_path(text, offsets, logits, weights, scale, penalty):
    """Viterbi over O and one state per active entity type, in linear time."""
    n, width = logits.shape
    gaps = np.zeros((n + 1, width - 1))
    for row, keys in zip(gaps, features(text, offsets), strict=True):
        for key in keys:
            if key in weights:
                row += weights[key]
    gaps *= scale
    starts = logits[:, 1::2] + gaps[:-1, ::2] - penalty
    ends = np.column_stack((np.zeros(n + 1), gaps[:, 1::2]))
    scores = np.full(ends.shape[1], -np.inf)
    scores[0] = 0
    history = []
    for i, token in enumerate(logits):
        # A new entity or O can follow any closed state. I-X requires X.
        closed = scores + ends[i]
        previous = closed.argmax()
        begin = closed[previous] + starts[i]
        extend = scores[1:] + token[2::2]
        history.append((previous, begin >= extend))
        scores[0] = closed[previous] + token[0]
        scores[1:] = np.maximum(begin, extend)

    state = (scores + ends[n]).argmax()
    path = np.empty(n, dtype=int)
    for i in reversed(range(n)):
        previous, begin = history[i]
        if state and not begin[state - 1]:
            path[i] = 2 * state
        else:
            path[i] = 2 * state - 1 if state else 0
            state = previous
    return path
