"""Paraphrastic Consistency (PC), faithful to the source definition.

Source: Srikanth, Carpuat and Rudinger (2024), "How Often Are Errors in
Natural Language Reasoning Due to Paraphrastic Variability?", Equation 2.

    P_C = E[theta_bucket^2] + E[(1 - theta_bucket)^2]

A BUCKET is the set of paraphrases of one hypothesis. theta_bucket is that
bucket's own ACCURACY - the share of its paraphrases whose prediction equals
the GOLD label, not the share that agree with the hypothesis's prediction.
P_C is the probability that two paraphrases drawn from the same bucket get
the same verdict (both correct or both incorrect) - a measure of how
reliably a model's correctness survives rewording, not of agreement with the
original hypothesis.
"""
from collections import defaultdict

import numpy as np


def paraphrastic_consistency(pair_ids, paraphrase_preds, gold_labels):
    """P_C over hypothesis buckets.

    Parameters
    ----------
    pair_ids : array-like of str
        Identifier of the source hypothesis, one entry per paraphrase row.
    paraphrase_preds : array-like of int
        Model prediction for each (premise, paraphrase) pair.
    gold_labels : array-like of int
        The TRUE label of the underlying problem, one entry per row (the
        same value repeats for every paraphrase of a given hypothesis).

    Returns
    -------
    float in [0, 1].
    """
    ids = np.asarray(pair_ids)
    p = np.asarray(paraphrase_preds)
    y = np.asarray(gold_labels)
    if not (ids.shape == p.shape == y.shape):
        raise ValueError("pair_ids, paraphrase_preds, gold_labels must align")
    if ids.size == 0:
        return 1.0
    correct = (p == y)
    buckets = defaultdict(list)
    for gid, c in zip(ids, correct):
        buckets[gid].append(c)
    thetas = np.array([np.mean(v) for v in buckets.values()])
    return float(np.mean(thetas ** 2) + np.mean((1.0 - thetas) ** 2))
