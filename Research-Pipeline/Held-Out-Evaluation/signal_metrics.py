"""How well one number for each hypothesis finds the hypotheses whose prediction flips.

A signal is any number that a hypothesis has before a paraphrase is seen, such
as the confidence of the model. A LOW signal is expected to mean a flip. The
same definitions serve the confidence of the model and Credibility, so all the
signals are compared in the same way.

    auroc          the chance that a hypothesis with a flipping paraphrase has a lower
                   signal than one without. A tie counts as half. 0.5 is chance
    flip ratio     the share of flipping paraphrases among the hypotheses with a low
                   signal, divided by the same share among all the others
    low signal     below the mean minus one standard deviation, as in Phase A, or the
                   lowest 10% or 20% of the hypotheses, so that signals can be compared
                   on groups of the same size
"""
import numpy as np

TIE_SEED = 0                      # breaks ties only inside the lowest 10% and 20%
SHARES = (0.10, 0.20)


def confidence_and_margin(probabilities):
    """The largest probability, and the largest minus the second, as float32."""
    ordered = np.sort(np.asarray(probabilities, dtype=np.float32), axis=1).astype(np.float64)
    return ordered[:, -1].astype(np.float32), (ordered[:, -1] - ordered[:, -2]).astype(np.float32)


def auroc_from_counts(with_flip, without_flip):
    """AUROC from how many hypotheses have each value of the signal, lowest value first."""
    with_flip = np.asarray(with_flip, dtype=np.float64)
    without_flip = np.asarray(without_flip, dtype=np.float64)
    pairs = with_flip.sum() * without_flip.sum()
    if pairs == 0:
        return None
    higher = without_flip.sum() - np.cumsum(without_flip)
    return float((with_flip * (higher + 0.5 * without_flip)).sum() / pairs)


def auroc(signal, has_flip):
    """The same for one value of the signal for each hypothesis. None when all of them flip, or none."""
    has_flip = np.asarray(has_flip, dtype=bool)
    values, place = np.unique(np.asarray(signal), return_inverse=True)
    return auroc_from_counts(np.bincount(place[has_flip], minlength=len(values)),
                             np.bincount(place[~has_flip], minlength=len(values)))


def ratio(low, flips, paraphrases):
    """The share of flipping paraphrases of the low group over the share of all the others."""
    if not low.any() or low.all() or flips[~low].sum() == 0:
        return None
    return float((flips[low].sum() / paraphrases[low].sum()) / (flips[~low].sum() / paraphrases[~low].sum()))


def below_one_std(signal):
    """Phase A's rule for a low signal: below the mean minus one standard deviation."""
    signal = np.asarray(signal, dtype=np.float64)
    return signal < signal.mean() - signal.std(ddof=1)


def lowest_share(signal, share):
    """The hypotheses with the lowest signal, exactly this share of them.

    Ties at the edge are broken in a random order that is the same for every
    signal, so no signal gains from the order in which the hypotheses are stored.
    """
    signal = np.asarray(signal)
    random_order = np.random.default_rng(TIE_SEED).permutation(len(signal))
    low = np.zeros(len(signal), dtype=bool)
    low[np.lexsort((random_order, signal))[:round(share * len(signal))]] = True
    return low


def evaluate(signal, flips, paraphrases):
    """Every measure of one signal.

    signal        one value for each hypothesis
    flips         how many of its paraphrases flip
    paraphrases   how many paraphrases it has
    """
    flips, paraphrases = np.asarray(flips), np.asarray(paraphrases)
    if len(flips) < 2:
        return {}
    low = below_one_std(signal)
    result = {"auroc": auroc(signal, flips > 0),
              "flip_ratio": ratio(low, flips, paraphrases),
              "low_group_hypotheses": int(low.sum()),
              "low_group_share": float(low.mean())}
    for share in SHARES:
        result[f"flip_ratio_lowest_{share:.0%}".rstrip("%")] = ratio(lowest_share(signal, share), flips, paraphrases)
    return result
