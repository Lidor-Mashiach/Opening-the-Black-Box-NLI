"""Pattern Accuracy (PA), faithful to the source definition.

Source: Zgreaban, Deoskar and Abzianidze (2025), MERGE (arXiv:2510.24295),
who adopt the metric from Abzianidze, Zwarts and Winter (2023), SpaceNLI.

MERGE's own wording: "a problem <P, H> is correct only if at least an x
threshold amount of its variants <Pik, Hik> are as well (i.e. the Accuracy
threshold)". Correctness is measured against the GOLD label of the seed
problem, not against the model's prediction on the seed.

WHICH THRESHOLD. MERGE reports PA across a continuous sweep of thresholds
and designates 90 percent as its headline "quality threshold" (QT): "models
being expected to get at least 90% of variants correctly (i.e. the quality
threshold, QT)". MERGE builds 20 variants per seed problem, where 90 percent
means 18 of 20.

This study builds AT MOST FIVE paraphrases per hypothesis, and at that bucket
size the 90 percent threshold and the 100 percent threshold are the SAME
test: clearing 90 percent of a bucket of n requires ceil(0.9 * n) correct,
which equals n for every n from 1 to 9. So PA at threshold 1.0 - what this
study reports - IS PA at MERGE's headline QT, not a stricter variant of it.
The two only diverge once a bucket holds 10 or more variants.

`pattern_accuracy` therefore defaults to 1.0, and `pattern_accuracy_family`
reports the looser thresholds alongside it for the sweep MERGE also shows.
"""
from collections import defaultdict

import numpy as np

# 0.9 is MERGE's headline quality threshold, identical to 1.0 at this study's
# bucket sizes (see the module docstring). The looser two show the sweep.
DEFAULT_THRESHOLDS = (0.5, 0.75, 0.9, 1.0)


def _bucket_accuracies(pair_ids, paraphrase_preds, gold_labels):
    """Per-hypothesis share of paraphrases predicted correctly."""
    ids = np.asarray(pair_ids)
    p = np.asarray(paraphrase_preds)
    y = np.asarray(gold_labels)
    if not (ids.shape == p.shape == y.shape):
        raise ValueError("pair_ids, paraphrase_preds, gold_labels must align")
    if ids.size == 0:
        return np.array([])
    correct = (p == y)
    buckets = defaultdict(list)
    for gid, c in zip(ids, correct):
        buckets[gid].append(c)
    return np.array([np.mean(v) for v in buckets.values()])


def pattern_accuracy(pair_ids, paraphrase_preds, gold_labels, threshold=1.0):
    """Share of hypotheses whose paraphrase accuracy meets `threshold`.

    Parameters
    ----------
    pair_ids : array-like of str
        Identifier of the source hypothesis, one entry per paraphrase row.
    paraphrase_preds : array-like of int
        Model prediction for each (premise, paraphrase) pair.
    gold_labels : array-like of int
        TRUE label of the underlying problem, one entry per row.
    threshold : float in (0, 1]
        Default 1.0, which equals MERGE's QT of 0.9 at this study's bucket
        sizes of at most five - see the module docstring.

    Returns
    -------
    float in [0, 1]. Higher is better.
    """
    accs = _bucket_accuracies(pair_ids, paraphrase_preds, gold_labels)
    if accs.size == 0:
        return 1.0
    return float(np.mean(accs >= threshold - 1e-9))


def pattern_accuracy_family(pair_ids, paraphrase_preds, gold_labels,
                            thresholds=DEFAULT_THRESHOLDS):
    """PA at every threshold in `thresholds`, as a {threshold: value} dict."""
    accs = _bucket_accuracies(pair_ids, paraphrase_preds, gold_labels)
    if accs.size == 0:
        return {th: 1.0 for th in thresholds}
    return {th: float(np.mean(accs >= th - 1e-9)) for th in thresholds}
