"""Strict Fooling Rate (SFR), faithful to the source definition.

Source: Arakelyan, Liu and Augenstein (2024), EACL, Equation 4.

    rs = SUM_i 1[ EXISTS j in [1,k] : strict change ] / n'

Same per-original-sample structure as the relaxed rate, with the equality
operator replaced by a strict one that matches "only if the predictions are
direct opposites, i.e. entailment <-> contradiction".

THE NEUTRAL RULE. The paper states: "It must be noted that the neutral class
does not have a direct opposite, thus, the metric for this label remains
unchanged." Its own Table 3 confirms this - for y = N the strict and relaxed
columns are identical in every row (14.33/14.33, 19.42/19.42, and so on).
So for originals whose gold label is neutral, ANY label change counts, and
rs equals rr on that subset. Dropping neutral originals from the numerator
instead - as a naive entailment-contradiction-only rule does - understates
the metric and breaks the guarantee rs <= rr that the paper states holds.
"""
import numpy as np

ENTAILMENT = 0
NEUTRAL = 1
CONTRADICTION = 2


def strict_fooling_rate(pair_ids, hypothesis_preds, paraphrase_preds, labels,
                        entailment_label=ENTAILMENT, neutral_label=NEUTRAL,
                        contradiction_label=CONTRADICTION):
    """Share of ORIGINAL samples with at least one strict label change.

    Parameters
    ----------
    pair_ids : array-like of str
        Identifier of the source hypothesis, one entry per paraphrase row.
    hypothesis_preds, paraphrase_preds : array-like of int
        Predictions for the original pair and for each paraphrase.
    labels : array-like of int
        GOLD label of the original pair, repeated per paraphrase row. Needed
        because the neutral rule keys off the gold class, not the prediction.

    Returns
    -------
    float in [0, 1], and always <= the relaxed rate on the same data.
    """
    ids = np.asarray(pair_ids)
    h = np.asarray(hypothesis_preds)
    p = np.asarray(paraphrase_preds)
    y = np.asarray(labels)
    if not (ids.shape == h.shape == p.shape == y.shape):
        raise ValueError("all four inputs must align")
    if ids.size == 0:
        return 0.0

    opposite = (((h == entailment_label) & (p == contradiction_label)) |
                ((h == contradiction_label) & (p == entailment_label)))
    # neutral originals: no opposite exists, so any change counts
    strict = np.where(y == neutral_label, h != p, opposite)

    fooled = {}
    for gid, st in zip(ids, strict):
        fooled[gid] = fooled.get(gid, False) or bool(st)
    return float(np.mean(list(fooled.values())))


def strict_fooling_rate_per_row(hypothesis_preds, paraphrase_preds, labels,
                                entailment_label=ENTAILMENT,
                                neutral_label=NEUTRAL,
                                contradiction_label=CONTRADICTION):
    """The same strict rule counted per paraphrase row rather than per original."""
    h = np.asarray(hypothesis_preds)
    p = np.asarray(paraphrase_preds)
    y = np.asarray(labels)
    if h.size == 0:
        return 0.0
    opposite = (((h == entailment_label) & (p == contradiction_label)) |
                ((h == contradiction_label) & (p == entailment_label)))
    return float(np.mean(np.where(y == neutral_label, h != p, opposite)))
