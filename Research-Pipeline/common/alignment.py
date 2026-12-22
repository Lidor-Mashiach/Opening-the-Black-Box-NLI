"""Shared loading + alignment for Step-3 - used by every Step-3 script so the
(identical) plumbing is written exactly once.

Step-2's fused pass already ran the heavy k-NN once, so what loads here is
SMALL: neighbour-label tables (int8), per-layer distances (fp16) and the
prediction CSV. All of Step-3 - K selection, credibility at any k <= k_max,
thresholds, scenarios, distance profiles - derives from these on CPU in
seconds, which is what keeps `--steps 3,4` a cheap, GPU-free re-analysis.

Returned dict:
    bank_labels   [n_bank]          gold label per bank row
    bank_ids      [n_bank]          pair_id per bank row
    hypo_votes    [n_hypo, L, k]    int8 neighbour labels, self-excluded
    hypo_vote_rows[n_hypo]          bank row of every hypo_votes row
    para_votes    [n_rows, L, k]    int8 neighbour labels per paraphrase
    distances     [n_rows, L]       float32 cosine distance hypo vs paraphrase
    para_preds    [n_rows]          model prediction per paraphrase
    pair_ids      [n_rows]          source hypothesis of every paraphrase row
    para_idx      [n_rows]
    hypo_rows     [n_rows]          bank row index of each row's hypothesis
    hypo_pos      [n_rows]          row in hypo_votes of each row's hypothesis
    inconsistent  [n_rows] {0,1}    did the prediction change?
    strict_flip   [n_rows] {0,1}
    val_mask      [n_rows] bool     deterministic split for K selection
"""
import zlib

import numpy as np
import pandas as pd

from .config_loader import bank_dir, encoded_dir, step_results_dir

STEP2_DIRNAME = "Step-2_Paraphrase-Inference"


def _val_mask(pair_ids, val_fraction):
    """Deterministic, id-based validation split (stable across runs/machines).

    All paraphrases of the same hypothesis land on the same side by design.
    """
    limit = int(val_fraction * 1000)
    return np.array([zlib.crc32(str(p).encode()) % 1000 < limit for p in pair_ids])


def load_aligned(cfg):
    enc = bank_dir(cfg)
    needed = {
        "bank labels": enc / "hypotheses_labels.npy",
        "bank pair ids": enc / "hypotheses_pair_ids.npy",
        "paraphrase votes": enc / "para_neighbor_labels.npy",
        "paraphrase distances": enc / "para_layer_distances.npy",
        "paraphrase pair ids": enc / "para_pair_ids.npy",
        "paraphrase para idx": enc / "para_para_idx.npy",
        "paraphrase preds": enc / "para_preds.npy",
        "paraphrase hypo rows": enc / "para_hypo_rows.npy",
        "hypothesis votes": enc / "hypo_neighbor_labels.npy",
        "hypothesis vote rows": enc / "hypo_vote_rows.npy",
        "predictions": step_results_dir(STEP2_DIRNAME, cfg) / "paraphrase_predictions.csv",
    }
    for name, path in needed.items():
        if not path.exists():
            legacy = (enc / "paraphrases.npz").exists() or (enc / "hypotheses.npz").exists()
            hint = (" (legacy .npz artifacts found - re-run Steps 1c and 2 to "
                    "produce the streaming-format tables)" if legacy else "")
            raise FileNotFoundError(f"missing {name}: {path}{hint} - run the "
                                    f"previous steps first")

    preds_df = pd.read_csv(needed["predictions"])

    pair_ids = np.load(needed["paraphrase pair ids"], allow_pickle=False).astype(str)
    if len(preds_df) != len(pair_ids) or not (
            preds_df["pair_id"].astype(str).to_numpy() == pair_ids).all():
        raise ValueError("para_index.npz and paraphrase_predictions.csv are "
                         "out of sync - re-run Step-2")

    hypo_rows = np.load(needed["paraphrase hypo rows"])
    hypo_vote_rows = np.load(needed["hypothesis vote rows"])
    pos_of = {int(row): i for i, row in enumerate(hypo_vote_rows)}
    hypo_pos = np.array([pos_of[int(r)] for r in hypo_rows])

    return {
        "bank_labels": np.load(needed["bank labels"], allow_pickle=False),
        "bank_ids": np.load(needed["bank pair ids"], allow_pickle=False).astype(str),
        "hypo_votes": np.load(needed["hypothesis votes"], mmap_mode="r"),
        "hypo_vote_rows": hypo_vote_rows,
        "para_votes": np.load(needed["paraphrase votes"], mmap_mode="r"),
        "distances": np.load(needed["paraphrase distances"],
                             mmap_mode="r").astype(np.float32),
        "para_preds": np.load(needed["paraphrase preds"]),
        "pair_ids": pair_ids,
        "para_idx": np.load(needed["paraphrase para idx"]),
        "hypo_rows": hypo_rows,
        "hypo_pos": hypo_pos,
        "inconsistent": 1 - preds_df["consistent"].to_numpy(),
        "strict_flip": preds_df["strict_flip"].to_numpy(),
        "val_mask": _val_mask(pair_ids, cfg["dknn"]["val_fraction"]),
    }
