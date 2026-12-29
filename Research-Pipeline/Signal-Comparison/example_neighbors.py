"""The five nearest training examples of a few hypotheses and paraphrases, at two layers.

The hypotheses are the six of Flip-Analysis/results/examples.csv, with two
paraphrases for each. The search is the one of the project, for one layer at a
time, because it also returns which rows the neighbors are.
"""
import signal_paths                                  # first, it sets the import path
import held_out                                      # and this one sets the paths of the project
import numpy as np
import pandas as pd
import torch

from common import dknn_engine, rep_stream

EXAMPLES = held_out.PHASE_A_EXPORT.parent / "results" / "examples.csv"
LABEL_NAMES = ["entailment", "neutral", "contradiction"]
NEIGHBORS = 5


def texts(dataset):
    """One row for each text of this corpus: every hypothesis, then its paraphrases."""
    table = pd.read_csv(EXAMPLES, keep_default_na=False)
    table = table[table["corpus"] == dataset]
    rows = []
    for pair_id, group in table.groupby("pair_id", sort=False):
        first = group.iloc[0]
        shared = {"pair_id": pair_id, "premise": first["premise"], "gold_label": first["gold_label"]}
        rows.append({**shared, "kind": "hypothesis", "para_idx": "", "text": first["hypothesis"]})
        rows += [{**shared, "kind": "paraphrase", "para_idx": row["para_idx"], "text": row["paraphrase"]}
                 for _, row in group.iterrows()]
    return pd.DataFrame(rows)


def nearest_rows(bank_layer, bank_labels, queries, fetch):
    """Bank rows of the nearest neighbors at one layer, with the same choice of engine as neighbor_labels_pass."""
    if dknn_engine.engine_backend() == "cuda":
        device = torch.device("cuda")
        labels = torch.from_numpy(np.asarray(bank_labels).astype(np.int64)).to(device)
        return dknn_engine._topk_labels_layer_torch(bank_layer, labels, queries, fetch, len(queries), device)[1]
    return dknn_engine._topk_labels_layer_np(bank_layer, bank_labels, queries, fetch, len(queries))[1]


def find(model, tokenizer, device, cfg, bank_reps, bank_labels, bank_ids, bank_text):
    """One row for each text, layer and neighbor.

    bank_text   premise and hypothesis of every row of the bank, in its order
    A hypothesis is left out of its own neighbors. The own hypothesis of a
    paraphrase may be one of them, as in Phase A, and it is marked.
    """
    queries = texts(cfg["dataset_key"])
    vectors, predictions = [], []
    for _, _, batch_predictions, batch in rep_stream.iter_predictions_and_reps(
            model, tokenizer, device, queries["premise"].tolist(), queries["text"].tolist(), cfg, desc="examples"):
        vectors.append(batch)
        predictions.append(batch_predictions)
    vectors, predictions = np.concatenate(vectors), np.concatenate(predictions)

    n_layers, found = bank_reps.shape[0], []
    for place, layer in (("middle", n_layers // 2), ("last", n_layers)):
        bank_layer = np.asarray(bank_reps[layer - 1])
        rows = nearest_rows(bank_layer, bank_labels, np.ascontiguousarray(vectors[:, layer - 1]), NEIGHBORS + 1)
        for i, query in queries.iterrows():
            own = bank_ids[rows[i]] == query["pair_id"]
            keep = rows[i][~own] if query["kind"] == "hypothesis" else rows[i]
            keep = keep[:NEIGHBORS]
            similarity = 1.0 - dknn_engine.layer_cosine_distances(
                np.repeat(vectors[i:i + 1, layer - 1:layer], len(keep), axis=0), bank_layer[keep][:, None, :])[:, 0]
            for rank, j in enumerate(np.argsort(-similarity, kind="stable"), start=1):
                row = keep[j]
                found.append({
                    "model": cfg["model_key"], "dataset": cfg["dataset_key"], "pair_id": query["pair_id"],
                    "kind": query["kind"], "para_idx": query["para_idx"], "premise": query["premise"],
                    "text": query["text"], "gold_label": query["gold_label"],
                    "predicted_label": LABEL_NAMES[predictions[i]],
                    "layer_place": place, "layer": layer, "rank": rank, "cosine_similarity": float(similarity[j]),
                    "neighbor_pair_id": bank_ids[row], "neighbor_label": LABEL_NAMES[int(bank_labels[row])],
                    "neighbor_premise": bank_text["premise"].iloc[row],
                    "neighbor_hypothesis": bank_text["hypothesis"].iloc[row],
                    "neighbor_is_own_hypothesis": int(bank_ids[row] == query["pair_id"])})
    return pd.DataFrame(found)
