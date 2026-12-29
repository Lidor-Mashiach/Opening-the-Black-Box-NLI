"""Random pairs of hypotheses: the control for Layer Distance.

A paraphrase that flips gets another predicted label than its hypothesis, and a
fine-tuned model separates the labels in some of its layers anyway. So the
crossing layer alone could mean only "here the label becomes visible". The
control measures exactly that. It takes pairs of hypotheses that have nothing to
do with each other, half of them with different predicted labels and half with
the same one, and looks for the layer at which the two groups separate, with the
same threshold rule.
"""
import numpy as np

PAIRS = 10_000                    # of each kind
SEED = 0
ENUMERATE_UP_TO = 2_000           # with fewer hypotheses, every possible pair is listed


def _allowed(first, second, labels, premises, different):
    return (premises[first] != premises[second]) & ((labels[first] != labels[second]) == different)


def draw_pairs(labels, premises, different, rng):
    """[pair, 2] row numbers of hypotheses. No pair twice, and never two of the same premise."""
    n = len(labels)
    if n <= ENUMERATE_UP_TO:
        first, second = np.triu_indices(n, k=1)
        keep = np.flatnonzero(_allowed(first, second, labels, premises, different))
        keep = np.sort(rng.choice(keep, size=min(PAIRS, len(keep)), replace=False))
        return np.stack([first[keep], second[keep]], axis=1)
    found = np.empty(0, dtype=np.int64)              # a pair as one number, so that repeats are easy to find
    for _ in range(1_000):
        pair = np.sort(rng.integers(0, n, size=(4 * PAIRS, 2)), axis=1)
        pair = pair[pair[:, 0] < pair[:, 1]]
        pair = pair[_allowed(pair[:, 0], pair[:, 1], labels, premises, different)]
        joined = np.concatenate([found, pair[:, 0] * n + pair[:, 1]])
        found = joined[np.sort(np.unique(joined, return_index=True)[1])]
        if len(found) >= PAIRS:
            break
    found = found[:PAIRS]
    return np.stack([found // n, found % n], axis=1)


def draw(labels, premises):
    """Pairs with different labels first, then pairs with the same label, and which is which."""
    labels = np.asarray(labels)
    premises = np.unique(np.asarray(premises, dtype=str), return_inverse=True)[1]
    rng = np.random.default_rng(SEED)
    different = draw_pairs(labels, premises, True, rng)
    same = draw_pairs(labels, premises, False, rng)
    return np.concatenate([different, same]), np.arange(len(different) + len(same)) < len(different)
