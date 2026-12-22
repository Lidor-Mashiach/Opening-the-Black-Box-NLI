"""Step-1c: the labeled, layer-wise DkNN representation bank.

For every hypothesis in the filtered ('correct only') set we store its pooled
representation at EVERY layer, together with its label - this is the labeled
bank Deep k-NN searches at credibility time.

FULL-SCALE DESIGN
    The bank is written STRAIGHT TO DISK, one forward batch at a time, into
    a float16 memmap of shape [n_layers, n_rows, dim] - layer-major, because
    every consumer (the k-NN vote pass, the distance pass) walks the data by
    layer, and this layout turns a layer into one contiguous sequential read.
    Peak RAM is one forward batch, never the whole bank, so the FULL
    correct-only train set fits regardless of dataset size.
    sampling.max_bank_examples still exists as an optional cap for smoke
    tests (null = keep everything, the research default).

Outputs (Runtime-Data/<MODEL>/<DATASET>/):
    hypotheses_reps.npy      float16 [n_layers, n_rows, dim] (memmap-readable)
    hypotheses_labels.npy    gold label per bank row
    hypotheses_pair_ids.npy  pair_id per bank row
    hypotheses_meta.json     sizes, dtype, cap flag
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import model_utils, rep_stream
from .config_loader import (bank_dir, encoded_dir, filtered_dir, load_config,
                            paraphrase_bank_csv, resolve_checkpoint)
from .dknn_engine import open_layer_major_memmap
from .sampling import deterministic_bank_subset
from .logging_utils import log

REPS_FILE = "hypotheses_reps.npy"
LABELS_FILE = "hypotheses_labels.npy"
IDS_FILE = "hypotheses_pair_ids.npy"
META_FILE = "hypotheses_meta.json"
SSD_CLAIM = ".ssd_claim"      # written by the sbatch, see _release_ssd_claim


def _release_ssd_claim(model_key, dataset_key):
    """Free the space this job reserved on the node's SSD when it started.

    --tmp only picks a node whose disk is big enough on paper; it reserves
    nothing, so while a job trains for hours other users' jobs can fill the
    SSD, and the job fails only when it finally writes its bank. The sbatch
    therefore fallocates the job's share as $SLURM_SCRATCH_DIR/.ssd_claim
    the moment the job starts. It is released HERE - immediately before the
    first byte of the bank is written - so the bank goes into the space the
    claim held. No claim (a run outside SLURM, or the sbatch could not make
    one) is a no-op: the job behaves exactly as before.
    """
    root = os.environ.get("SLURM_SCRATCH_DIR")
    if not root:
        return
    claim = Path(root) / SSD_CLAIM
    if claim.exists():
        size_gb = claim.stat().st_size / 1024 ** 3
        claim.unlink()
        log("ENCODE", f"SSD claim released ({size_gb:.0f} GB) - the bank is written "
            f"into the space it held", model_key, dataset_key)


def load_bank(cfg):
    """(reps memmap [L, n, dim], labels [n], pair_ids [n]) - read-only."""
    enc = bank_dir(cfg)
    reps_path = enc / REPS_FILE
    if not reps_path.exists():
        legacy = enc / "hypotheses.npz"
        hint = (" (a legacy hypotheses.npz exists - re-run Step-1c to build "
                "the streaming-format bank)" if legacy.exists() else "")
        raise FileNotFoundError(f"missing {reps_path}{hint} - run "
                                f"encode_hypotheses.py first")
    reps = open_layer_major_memmap(reps_path, None, None, None, mode="r")
    labels = np.load(enc / LABELS_FILE, allow_pickle=False)
    pair_ids = np.load(enc / IDS_FILE, allow_pickle=False).astype(str)
    return reps, labels, pair_ids


def encode_hypothesis_bank(model_key, dataset_key):
    cfg = load_config(model_key, dataset_key)
    ckpt = resolve_checkpoint(cfg)
    csv_path = filtered_dir(cfg) / "train_correct.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"missing {csv_path} - run build_filtered_dataset.py first")

    # keep_default_na=False is REQUIRED: pandas otherwise turns the strings
    # "None", "NA", "N/A", "null", "nan" and "" into float NaN, and a
    # hypothesis that genuinely IS one of those words would reach the
    # tokenizer as a float. Filling them in afterwards would silently
    # rewrite the text - this keeps every row exactly as it was written.
    df = pd.read_csv(csv_path, keep_default_na=False)
    for column in ("premise", "hypothesis"):
        df[column] = df[column].astype(str)
    must_include = None
    bank_csv = paraphrase_bank_csv(cfg)
    if bank_csv.exists():
        must_include = set(pd.read_csv(bank_csv, usecols=["pair_id"],
                                       keep_default_na=False)["pair_id"]
                           .astype(str).unique())
    df, capped, n_forced = deterministic_bank_subset(df, cfg, must_include_ids=must_include)
    if must_include is not None:
        print(f"[encode] paraphrase-pool hypotheses forced into the bank: {n_forced}")
    else:
        print("[encode] note: no paraphrase_bank.csv yet - bank is a plain seeded "
              "subsample (generate the bank first for guaranteed alignment)")
    if capped:
        print(f"[encode] bank capped to {len(df)} rows (seeded, deterministic)")

    log("ENCODE", f"building the layer-wise hypothesis bank: {len(df)} rows",
        model_key, dataset_key)
    model, tokenizer, device = model_utils.load_model_and_tokenizer(cfg, checkpoint=ckpt)

    out_dir = bank_dir(cfg)
    _release_ssd_claim(model_key, dataset_key)    # just before the first write
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hypotheses.npz").unlink(missing_ok=True)   # legacy format

    premises = df["premise"].tolist()
    hypotheses = df["hypothesis"].tolist()
    reps_mm = None
    for start, end, _preds, pooled in rep_stream.iter_predictions_and_reps(
            model, tokenizer, device, premises, hypotheses, cfg, desc="bank"):
        if reps_mm is None:
            n_layers, dim = pooled.shape[1], pooled.shape[2]
            reps_mm = open_layer_major_memmap(out_dir / REPS_FILE,
                                              n_layers, len(df), dim)
        # [b, L, dim] -> layer-major slots [L, b, dim]
        reps_mm[:, start:end, :] = pooled.transpose(1, 0, 2)
    reps_mm.flush()

    np.save(out_dir / LABELS_FILE, df["label"].to_numpy())
    np.save(out_dir / IDS_FILE, df["pair_id"].to_numpy(dtype=str))

    meta = {
        "model": model_key,
        "dataset": dataset_key,
        "n_examples": int(reps_mm.shape[1]),
        "n_layers": int(reps_mm.shape[0]),
        "dim": int(reps_mm.shape[2]),
        "dtype": "float16",
        "layout": "layer_major",
        "bank_capped": bool(capped),
    }
    with open(out_dir / META_FILE, "w") as f:
        json.dump(meta, f, indent=2)
    log("ENCODE", f"bank saved: {meta['n_examples']} x {meta['n_layers']} layers "
        f"x dim {meta['dim']} (layer-major float16 memmap)", model_key, dataset_key)
    return meta