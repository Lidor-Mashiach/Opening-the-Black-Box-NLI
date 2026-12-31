"""Is Credibility better than the confidence of the model, and does it add anything to it?

    auroc_difference   the AUROC of one signal minus the AUROC of another, with a 95%
                       bootstrap interval. Both signals see the same resampled hypotheses
    logistic_auroc     the AUROC of a logistic regression on the ranks of one or more signals,
                       in 5-fold cross-validation. The mean over the folds, so that scores
                       of different fits are never compared with each other

The AUROC itself is the one of signal_metrics.py in Held-Out-Evaluation.
"""
import signal_paths                                  # first, it sets the import path
import numpy as np
from signal_metrics import auroc, auroc_from_counts

RESAMPLES = 1_000
FOLDS = 5
SEED = 0


def auroc_difference(first, second, has_flip):
    """AUROC(first) - AUROC(second), and its interval. A low signal is expected to mean a flip."""
    has_flip = np.asarray(has_flip, dtype=bool)
    if not has_flip.any() or has_flip.all():
        return {"difference": None, "ci95_low": None, "ci95_high": None}
    places = []
    for signal in (first, second):
        values, place = np.unique(np.asarray(signal), return_inverse=True)
        places.append((place[has_flip], place[~has_flip], len(values)))

    def difference(weight):
        with_flip, without_flip = weight[has_flip], weight[~has_flip]
        one, two = (auroc_from_counts(np.bincount(yes, with_flip, size), np.bincount(no, without_flip, size))
                    for yes, no, size in places)
        return None if one is None or two is None else one - two

    generator, n, draws = np.random.default_rng(SEED), len(has_flip), []
    for _ in range(RESAMPLES):                       # how many times each hypothesis was drawn
        draws.append(difference(np.bincount(generator.integers(0, n, size=n), minlength=n).astype(np.float64)))
    draws = [x for x in draws if x is not None]      # a resample without any flip has no AUROC
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"difference": difference(np.ones(n)), "ci95_low": float(low), "ci95_high": float(high)}


def fit_logistic(features, outcome):
    """Maximum likelihood by Newton's method. Returns the intercept and one weight for each feature."""
    x = np.column_stack([np.ones(len(features)), features])
    y = np.asarray(outcome, dtype=np.float64)
    keep_solvable = 1e-9 * len(x) * np.eye(x.shape[1])

    def loss(weights):
        score = x @ weights
        return float(np.logaddexp(0.0, score).sum() - y @ score)

    weights = np.zeros(x.shape[1])
    now = loss(weights)
    for _ in range(100):
        probability = 1.0 / (1.0 + np.exp(-np.clip(x @ weights, -500, 500)))
        hessian = (x * (probability * (1.0 - probability))[:, None]).T @ x + keep_solvable
        step = np.linalg.solve(hessian, x.T @ (y - probability))
        size = 1.0
        while (then := loss(weights + size * step)) > now and size > 1e-6:
            size /= 2                                # a full step can go too far when a signal is very skewed
        if then >= now:
            break
        weights, before, now = weights + size * step, now, then
        if before - now < 1e-10 * len(x):
            break
    return weights


def rank_among(fitted, values):
    """The share of `fitted` below each value. A tie counts as half, as in the AUROC."""
    ordered = np.sort(fitted)
    return (np.searchsorted(ordered, values, "left") + np.searchsorted(ordered, values, "right")) / (2 * len(ordered))


def logistic_auroc(signals, has_flip):
    """Mean AUROC over the held-out folds. `signals` is a list, one array for each feature.

    A signal enters as its rank among the fitted hypotheses. The confidence is very
    skewed, and a fit on the values themselves follows mostly its few low ones. The
    AUROC reads the order alone, so ranks lose nothing.
    """
    has_flip = np.asarray(has_flip, dtype=bool)
    features = np.column_stack([np.asarray(signal, dtype=np.float64) for signal in signals])
    fold = np.random.default_rng(SEED).permutation(len(has_flip)) % FOLDS
    values = []
    for i in range(FOLDS):
        held_out, fitted = fold == i, fold != i
        ranks = np.column_stack([rank_among(column[fitted], column) for column in features.T])
        mean, std = ranks[fitted].mean(axis=0), ranks[fitted].std(axis=0)
        standardized = (ranks - mean) / np.where(std > 0, std, 1.0)         # from the fitted folds only
        if has_flip[fitted].any() and not has_flip[fitted].all():
            weights = fit_logistic(standardized[fitted], has_flip[fitted])
            score = weights[0] + standardized[held_out] @ weights[1:]
            values.append(auroc(-score, has_flip[held_out]))                # a high score means a flip
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None
