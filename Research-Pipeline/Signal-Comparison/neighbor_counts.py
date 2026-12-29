"""From the labels of the 75 neighbors of a hypothesis to every signal that Credibility gives.

Everything is saved as an exact integer count. A share is a count divided by the
number of neighbors behind it, so nothing is lost by rounding.

    agreement   how many of the 75 neighbors at one layer have the predicted label
    thirds      the layers of the lower, the middle and the upper third, as layer_region() divides them
    probe       the most common label among the 75 neighbors. In a tie, the label of
                the nearest neighbor among the tied ones
"""
import signal_paths                                  # first, it sets the import path
import held_out                                      # and this one sets the paths of the project
import numpy as np
from signal_paths import K

from eval_metrics import credibility_from_neighbor_labels, layer_region

LABELS = 3
REGIONS = {"lower_third": "representation", "middle_third": "reasoning", "upper_third": "classifier"}
CHUNK = 4096                                         # hypotheses at a time, keeps the memory small


def thirds(n_layers):
    """Which layers belong to each third, as {name: [layer] bool}."""
    regions = np.array([layer_region(layer, n_layers) for layer in range(1, n_layers + 1)])
    return {name: regions == region for name, region in REGIONS.items()}


def per_layer(neighbor_labels):
    """[hypothesis, layer, label] counts, and the [hypothesis, layer] label of the probe."""
    labels = np.asarray(neighbor_labels)
    counts = np.stack([(labels == label).sum(axis=2) for label in range(LABELS)], axis=2).astype(np.uint8)
    if (counts.sum(axis=2, dtype=np.int64) != labels.shape[2]).any():
        raise ValueError("a neighbor has a label that is not 0, 1 or 2")
    tied = counts == counts.max(axis=2, keepdims=True)
    nearest_tied = np.take_along_axis(tied, labels.astype(np.int64), axis=2).argmax(axis=2)
    probe = np.take_along_axis(labels, nearest_tied[:, :, None], axis=2)[:, :, 0].astype(np.uint8)
    return counts, probe


def count(neighbor_labels, predictions):
    """Every count of a group of hypotheses.

    neighbor_labels   int8 [hypothesis, layer, K], nearest first
    predictions       the label that the model predicted for each hypothesis
    """
    n, n_layers, k = neighbor_labels.shape
    if k != K:
        raise ValueError(f"{k} neighbors, expected {K}")
    predictions = np.asarray(predictions, dtype=np.int64)
    region = thirds(n_layers)
    result = {"agreement": np.empty((n, n_layers), np.uint8), "probe": np.empty((n, n_layers), np.uint8),
              "label_counts": np.empty((n, LABELS), np.uint16),
              "label_counts_last_layer": np.empty((n, LABELS), np.uint8)}
    for start in range(0, n, CHUNK):
        rows = slice(start, start + CHUNK)
        labels, predicted = np.asarray(neighbor_labels[rows]), predictions[rows]
        counts, result["probe"][rows] = per_layer(labels)
        result["agreement"][rows] = np.take_along_axis(counts, predicted[:, None, None], axis=2)[:, :, 0]
        result["label_counts"][rows] = counts.sum(axis=1, dtype=np.uint16)
        result["label_counts_last_layer"][rows] = counts[:, -1]
        # the count must be the Credibility of the project, and not only look like it
        credibility = result["agreement"][rows].sum(axis=1, dtype=np.int64) / float(n_layers * K)
        if not np.array_equal(credibility, credibility_from_neighbor_labels(labels, predicted, k=K)):
            raise ValueError("the counts do not give the Credibility of the project")
    result["credibility_count"] = result["agreement"].sum(axis=1, dtype=np.uint16)
    for name, layers in region.items():
        result[f"{name}_count"] = result["agreement"][:, layers].sum(axis=1, dtype=np.uint16)
    result["last_layer_count"] = result["agreement"][:, -1].copy()
    return result


def agreement_table(agreement, has_flip):
    """[layer, agreement 0 to 75, without a flip or with one]: how many hypotheses."""
    has_flip = np.asarray(has_flip, dtype=np.int64)
    n_layers = agreement.shape[1]
    table = np.empty((n_layers, K + 1, 2), dtype=np.int32)
    for layer in range(n_layers):
        cells = agreement[:, layer].astype(np.int64) * 2 + has_flip
        table[layer] = np.bincount(cells, minlength=2 * (K + 1)).reshape(K + 1, 2)
    return table
