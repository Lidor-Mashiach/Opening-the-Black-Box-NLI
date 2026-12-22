"""Relaxed Fooling Rate (RFR), faithful to the source definition.

Source: Arakelyan, Liu and Augenstein (2024), EACL, Equation 3.

    rr = SUM_i 1[ EXISTS j in [1,k] : label changed ] / n'

The unit is the ORIGINAL SAMPLE, not the paraphrase row. For each of the n'
correctly-answered originals, the model is asked whether AT LEAST ONE of its
k surface-form variations flips the prediction. The paper's own wording:
"we test if at least one of the candidates would be able to cause a label
change compared to the original prediction".

(Equation 3 as typeset carries a sign inconsistency between R's definition
in Equation 2 and the `!= 1` in the indicator. The prose above is
unambiguous and is what is implemented here.)

A per-ROW rate - the share of all (hypothesis, paraphrase) pairs that
differ - is a DIFFERENT quantity and is provided separately as
`relaxed_fooling_rate_per_row` so both can be reported.
"""
import numpy as np


def relaxed_fooling_rate(pair_ids, hypothesis_preds, paraphrase_preds):
    """Share of ORIGINAL samples with at least one label-changing variation.

    Parameters
    ----------
    pair_ids : array-like of str
        Identifier of the source hypothesis, one entry per paraphrase row.
    hypothesis_preds : array-like of int
        Prediction for the original (premise, hypothesis) pair, repeated
        once per paraphrase row of that hypothesis.
    paraphrase_preds : array-like of int
        Prediction for each (premise, paraphrase) pair.

    Returns
    -------
    float in [0, 1]. Higher = more fooling = less consistent.
    """
    ids = np.asarray(pair_ids)
    h = np.asarray(hypothesis_preds)
    p = np.asarray(paraphrase_preds)
    if not (ids.shape == h.shape == p.shape):
        raise ValueError("pair_ids, hypothesis_preds, paraphrase_preds must align")
    if ids.size == 0:
        return 0.0
    changed = h != p
    fooled = {}
    for gid, ch in zip(ids, changed):
        fooled[gid] = fooled.get(gid, False) or bool(ch)
    return float(np.mean(list(fooled.values())))


def relaxed_fooling_rate_per_row(hypothesis_preds, paraphrase_preds):
    """Share of PARAPHRASE ROWS whose prediction differs.

    Not the source definition - reported alongside it because it answers a
    different and also useful question: how often does an individual
    reworded input change the answer, rather than how often is a hypothesis
    breakable by at least one of its rewordings.
    """
    h = np.asarray(hypothesis_preds)
    p = np.asarray(paraphrase_preds)
    if h.shape != p.shape:
        raise ValueError(f"shape mismatch: {h.shape} vs {p.shape}")
    if h.size == 0:
        return 0.0
    return float(np.mean(h != p))
